#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from medsam_mica.sparse_autoencoder import TopKSparseAutoencoder


def load_target_shards(input_dir: Path, target: str) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    shard_paths = sorted(input_dir.rglob(f"{target}_shard*.pt"))
    if not shard_paths:
        raise FileNotFoundError(f"No shards found for target '{target}' under {input_dir}")
    activations: list[torch.Tensor] = []
    metadata: list[dict[str, Any]] = []
    for path in shard_paths:
        shard = torch.load(path, map_location="cpu")
        activations.append(shard["activations"])
        metadata.extend(shard.get("metadata", []))
    return torch.cat(activations, dim=0).float(), metadata


def evaluate_reconstruction(
    sae: TopKSparseAutoencoder,
    activations: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    sae.eval()
    total_mse = 0.0
    total_l1 = 0.0
    total_active = 0.0
    total_count = 0
    with torch.inference_mode():
        for start in range(0, activations.shape[0], batch_size):
            batch = activations[start : start + batch_size].to(device)
            reconstruction, latent = sae(batch)
            total_mse += torch.sum((reconstruction - batch) ** 2).item()
            total_l1 += torch.sum(torch.abs(latent)).item()
            total_active += torch.count_nonzero(latent).item()
            total_count += batch.numel()
    latent_count = activations.shape[0] * sae.dictionary_size
    return {
        "mse": total_mse / max(total_count, 1),
        "latent_l1_mean": total_l1 / max(latent_count, 1),
        "active_fraction": total_active / max(latent_count, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Top-K SAE from cached prompt-routing activation shards.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dictionary-size", type=int, default=4096)
    parser.add_argument("--topk", type=int, default=32)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--l1-weight", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    activations, metadata = load_target_shards(input_dir, args.target)
    input_dim = activations.shape[-1]
    sae = TopKSparseAutoencoder(input_dim=input_dim, dictionary_size=args.dictionary_size, topk=args.topk).to(device)
    optimizer = torch.optim.AdamW(sae.parameters(), lr=args.lr)

    metrics: list[dict[str, float | int]] = []
    n = activations.shape[0]
    for step in range(1, args.steps + 1):
        indices = torch.randint(0, n, (args.batch_size,))
        batch = activations[indices].to(device)
        sae.train()
        losses = sae.fit_batch(batch, optimizer, l1_weight=args.l1_weight)
        if step == 1 or step % 100 == 0 or step == args.steps:
            row = {
                "step": step,
                "loss_total": float(losses.total.detach().cpu()),
                "loss_reconstruction": float(losses.reconstruction.detach().cpu()),
                "loss_sparsity": float(losses.sparsity.detach().cpu()),
            }
            metrics.append(row)
            print(f"[sae] {row}", flush=True)

    eval_metrics = evaluate_reconstruction(sae, activations[: min(n, 200000)], batch_size=args.batch_size, device=device)
    manifest = {
        "target": args.target,
        "input_dir": str(input_dir),
        "n_vectors": int(n),
        "n_metadata_rows": len(metadata),
        "input_dim": int(input_dim),
        "dictionary_size": args.dictionary_size,
        "topk": args.topk,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "l1_weight": args.l1_weight,
        "eval": eval_metrics,
        "training_metrics": metrics,
    }

    torch.save(
        {
            "model_state_dict": sae.state_dict(),
            "manifest": manifest,
        },
        output_dir / f"{args.target}_sae.pt",
    )
    with (output_dir / f"{args.target}_sae_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(f"Wrote SAE checkpoint and manifest to {output_dir}")


if __name__ == "__main__":
    main()
