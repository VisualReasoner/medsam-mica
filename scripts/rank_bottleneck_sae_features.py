#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import torch

from medsam_mica.sparse_autoencoder import TopKSparseAutoencoder
from scripts.train_sae_from_activation_shards import load_target_shards


def load_sae(path: Path, device: torch.device) -> tuple[TopKSparseAutoencoder, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device)
    manifest = checkpoint["manifest"]
    sae = TopKSparseAutoencoder(
        input_dim=manifest["input_dim"],
        dictionary_size=manifest["dictionary_size"],
        topk=manifest["topk"],
    ).to(device)
    sae.load_state_dict(checkpoint["model_state_dict"])
    sae.eval()
    return sae, manifest


def expand_metadata(metadata: list[dict[str, Any]]) -> list[dict[str, Any]]:
    expanded: list[dict[str, Any]] = []
    for row in metadata:
        expanded.extend([row] * int(row["n_vectors"]))
    return expanded


def encode_batches(sae: TopKSparseAutoencoder, activations: torch.Tensor, *, batch_size: int, device: torch.device) -> torch.Tensor:
    chunks = []
    with torch.inference_mode():
        for start in range(0, activations.shape[0], batch_size):
            batch = activations[start : start + batch_size].to(device)
            chunks.append(sae.encode(batch).cpu())
    return torch.cat(chunks, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rank SAE features by box-vs-point divergence at the causal bottleneck.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--sae", required=True)
    parser.add_argument("--target", default="layer0_image_to_token_attn_out")
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    activations, metadata = load_target_shards(Path(args.input_dir), args.target)
    expanded = expand_metadata(metadata)
    if len(expanded) != activations.shape[0]:
        raise RuntimeError(f"metadata/vector mismatch: {len(expanded)} vs {activations.shape[0]}")
    sae, manifest = load_sae(Path(args.sae), device)
    latents = encode_batches(sae, activations.float(), batch_size=args.batch_size, device=device)

    box_mask = torch.tensor([row["prompt_type"] == "box" for row in expanded], dtype=torch.bool)
    point_mask = torch.tensor([row["prompt_type"] == "point" for row in expanded], dtype=torch.bool)
    box_mean = latents[box_mask].mean(dim=0)
    point_mean = latents[point_mask].mean(dim=0)
    delta = box_mean - point_mean
    abs_delta = delta.abs()

    rows = []
    for feature_index in torch.argsort(abs_delta, descending=True).tolist():
        rows.append(
            {
                "feature_index": feature_index,
                "box_mean": float(box_mean[feature_index]),
                "point_mean": float(point_mean[feature_index]),
                "delta_box_minus_point": float(delta[feature_index]),
                "abs_delta": float(abs_delta[feature_index]),
                "target": args.target,
                "n_box_vectors": int(box_mask.sum()),
                "n_point_vectors": int(point_mask.sum()),
                "sae_dictionary_size": manifest["dictionary_size"],
                "sae_topk": manifest["topk"],
            }
        )

    output_csv = Path(args.output_csv)
    output_json = Path(args.output_json)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with output_json.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)
    print(f"Wrote {len(rows)} ranked features to {output_csv} and {output_json}")


if __name__ == "__main__":
    main()
