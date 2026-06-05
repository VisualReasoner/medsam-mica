#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from medsam_mica.sparse_autoencoder import TopKSparseAutoencoder
from scripts.rank_bottleneck_sae_features import load_sae


def _safe_group_value(row: dict[str, Any], key: str) -> str:
    value = row.get(key, "")
    if value is None:
        return ""
    return str(value)


def _row_id(row: dict[str, Any]) -> str:
    return "|".join(
        [
            _safe_group_value(row, "dataset"),
            _safe_group_value(row, "sample_id"),
            _safe_group_value(row, "label_id"),
            _safe_group_value(row, "prompt_type"),
        ]
    )


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _iter_shards(input_dir: Path, target: str, max_shards: int | None = None) -> list[Path]:
    shard_paths = sorted(input_dir.rglob(f"{target}_shard*.pt"))
    if max_shards is not None:
        shard_paths = shard_paths[:max_shards]
    if not shard_paths:
        raise FileNotFoundError(f"No shards matching {target}_shard*.pt under {input_dir}")
    return shard_paths


def _encode(sae: TopKSparseAutoencoder, activations: torch.Tensor, *, batch_size: int, device: torch.device) -> torch.Tensor:
    chunks: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, activations.shape[0], batch_size):
            batch = activations[start : start + batch_size].float().to(device)
            chunks.append(sae.encode(batch).cpu())
    return torch.cat(chunks, dim=0)


def _weighted_group_means(
    row_means: np.ndarray,
    rows: list[dict[str, Any]],
    groups: list[str],
) -> dict[str, dict[str, np.ndarray]]:
    output: dict[str, dict[str, np.ndarray]] = {}
    weights = np.asarray([float(row["n_vectors"]) for row in rows], dtype=np.float64)
    for group_key in groups:
        sums: dict[str, np.ndarray] = {}
        counts: dict[str, float] = defaultdict(float)
        for row_index, row in enumerate(rows):
            if group_key == "modality_dataset":
                value = f"{_safe_group_value(row, 'modality')}::{_safe_group_value(row, 'dataset')}"
            else:
                value = _safe_group_value(row, group_key)
            if value == "":
                continue
            weight = weights[row_index]
            if value not in sums:
                sums[value] = np.zeros(row_means.shape[1], dtype=np.float64)
            sums[value] += row_means[row_index].astype(np.float64) * weight
            counts[value] += weight
        output[group_key] = {
            value: sums[value] / max(counts[value], 1.0)
            for value in sums
            if counts[value] > 0
        }
    return output


def _top_selective_group(
    feature_index: int,
    means_by_group: dict[str, np.ndarray],
    global_mean: np.ndarray,
    global_std: np.ndarray,
) -> tuple[str, float, float]:
    if not means_by_group:
        return "", 0.0, 0.0
    best_group = ""
    best_delta = -float("inf")
    for group, means in means_by_group.items():
        delta = float(means[feature_index] - global_mean[feature_index])
        if delta > best_delta:
            best_delta = delta
            best_group = group
    z = best_delta / max(float(global_std[feature_index]), 1e-8)
    return best_group, best_delta, z


def _top_examples(
    feature_index: int,
    row_means: np.ndarray,
    rows: list[dict[str, Any]],
    *,
    k: int,
    prompt_type: str | None = None,
) -> list[dict[str, Any]]:
    indices = np.argsort(row_means[:, feature_index])[::-1]
    examples: list[dict[str, Any]] = []
    for index in indices:
        row = rows[int(index)]
        if prompt_type is not None and row.get("prompt_type") != prompt_type:
            continue
        examples.append(
            {
                "activation": float(row_means[int(index), feature_index]),
                "dataset": row.get("dataset", ""),
                "modality": row.get("modality", ""),
                "sample_id": row.get("sample_id", ""),
                "anatomy": row.get("anatomy", ""),
                "label_id": row.get("label_id", ""),
                "prompt_type": row.get("prompt_type", ""),
                "box_dice": row.get("box_dice", None),
                "point_dice": row.get("point_dice", None),
                "prompt_routing_gap": row.get("prompt_routing_gap", None),
            }
        )
        if len(examples) >= k:
            break
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a semantic/selectivity atlas for SAE features at the causal MedSAM bottleneck."
    )
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--sae", required=True)
    parser.add_argument("--feature-ranking", default=None)
    parser.add_argument("--target", default="layer0_image_to_token_attn_out")
    parser.add_argument("--output-dir", default="runs/prompt_routing_feature_atlas")
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--max-shards", type=int, default=None)
    parser.add_argument("--top-features", type=int, default=200)
    parser.add_argument("--top-examples", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sae, manifest = load_sae(Path(args.sae), device)
    shard_paths = _iter_shards(input_dir, args.target, args.max_shards)

    row_means: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    for shard_index, shard_path in enumerate(shard_paths, start=1):
        shard = torch.load(shard_path, map_location="cpu")
        activations = shard["activations"].float()
        metadata = shard.get("metadata", [])
        latents = _encode(sae, activations, batch_size=args.batch_size, device=device).numpy()
        offset = 0
        for row in metadata:
            n_vectors = int(row["n_vectors"])
            row_latents = latents[offset : offset + n_vectors]
            offset += n_vectors
            row_means.append(row_latents.mean(axis=0).astype(np.float32))
            rows.append(dict(row, row_id=_row_id(row)))
        if offset != latents.shape[0]:
            raise RuntimeError(f"Shard metadata/vector mismatch in {shard_path}: {offset} vs {latents.shape[0]}")
        print(f"[atlas] encoded shard {shard_index}/{len(shard_paths)}: {shard_path}", flush=True)

    row_mean_matrix = np.stack(row_means, axis=0)
    weights = np.asarray([float(row["n_vectors"]) for row in rows], dtype=np.float64)
    total_weight = float(weights.sum())
    global_mean = (row_mean_matrix.astype(np.float64) * weights[:, None]).sum(axis=0) / max(total_weight, 1.0)
    global_var = (
        ((row_mean_matrix.astype(np.float64) - global_mean[None, :]) ** 2) * weights[:, None]
    ).sum(axis=0) / max(total_weight, 1.0)
    global_std = np.sqrt(np.maximum(global_var, 1e-12))

    group_keys = ["prompt_type", "modality", "dataset", "modality_dataset", "anatomy", "label_id"]
    group_means = _weighted_group_means(row_mean_matrix, rows, group_keys)

    ranking_rows: list[dict[str, Any]] = []
    if args.feature_ranking is not None:
        ranking_rows = _load_json(Path(args.feature_ranking))
        ranked_features = [int(row["feature_index"]) for row in ranking_rows]
    else:
        box_mean = group_means["prompt_type"].get("box", np.zeros_like(global_mean))
        point_mean = group_means["prompt_type"].get("point", np.zeros_like(global_mean))
        ranked_features = np.argsort(np.abs(box_mean - point_mean))[::-1].astype(int).tolist()

    box_mean = group_means["prompt_type"].get("box", np.zeros_like(global_mean))
    point_mean = group_means["prompt_type"].get("point", np.zeros_like(global_mean))
    atlas_rows: list[dict[str, Any]] = []
    top_examples_by_feature: dict[str, Any] = {}

    for rank, feature_index in enumerate(ranked_features[: args.top_features], start=1):
        modality, modality_delta, modality_z = _top_selective_group(
            feature_index, group_means["modality"], global_mean, global_std
        )
        dataset, dataset_delta, dataset_z = _top_selective_group(
            feature_index, group_means["dataset"], global_mean, global_std
        )
        anatomy, anatomy_delta, anatomy_z = _top_selective_group(
            feature_index, group_means["anatomy"], global_mean, global_std
        )
        label_id, label_delta, label_z = _top_selective_group(
            feature_index, group_means["label_id"], global_mean, global_std
        )
        row = {
            "rank": rank,
            "feature_index": feature_index,
            "global_mean": float(global_mean[feature_index]),
            "global_std": float(global_std[feature_index]),
            "box_mean": float(box_mean[feature_index]),
            "point_mean": float(point_mean[feature_index]),
            "delta_box_minus_point": float(box_mean[feature_index] - point_mean[feature_index]),
            "abs_delta_box_point": float(abs(box_mean[feature_index] - point_mean[feature_index])),
            "top_modality": modality,
            "top_modality_delta": modality_delta,
            "top_modality_z": modality_z,
            "top_dataset": dataset,
            "top_dataset_delta": dataset_delta,
            "top_dataset_z": dataset_z,
            "top_anatomy": anatomy,
            "top_anatomy_delta": anatomy_delta,
            "top_anatomy_z": anatomy_z,
            "top_label_id": label_id,
            "top_label_delta": label_delta,
            "top_label_z": label_z,
            "n_rows": len(rows),
            "n_vectors": int(total_weight),
            "sae_dictionary_size": manifest["dictionary_size"],
            "sae_topk": manifest["topk"],
        }
        atlas_rows.append(row)
        top_examples_by_feature[str(feature_index)] = {
            "feature": row,
            "top_box_examples": _top_examples(feature_index, row_mean_matrix, rows, k=args.top_examples, prompt_type="box"),
            "top_point_examples": _top_examples(feature_index, row_mean_matrix, rows, k=args.top_examples, prompt_type="point"),
            "top_any_examples": _top_examples(feature_index, row_mean_matrix, rows, k=args.top_examples, prompt_type=None),
        }

    csv_path = output_dir / f"{args.target}_feature_atlas.csv"
    json_path = output_dir / f"{args.target}_feature_atlas.json"
    examples_path = output_dir / f"{args.target}_top_examples.json"
    summary_path = output_dir / f"{args.target}_feature_atlas_summary.json"

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(atlas_rows[0].keys()))
        writer.writeheader()
        writer.writerows(atlas_rows)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(atlas_rows, handle, indent=2)
    with examples_path.open("w", encoding="utf-8") as handle:
        json.dump(top_examples_by_feature, handle, indent=2)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "target": args.target,
                "input_dir": str(input_dir),
                "sae": args.sae,
                "feature_ranking": args.feature_ranking,
                "n_shards": len(shard_paths),
                "n_rows": len(rows),
                "n_vectors": int(total_weight),
                "top_features": args.top_features,
                "group_keys": group_keys,
                "outputs": {
                    "csv": str(csv_path),
                    "json": str(json_path),
                    "top_examples": str(examples_path),
                },
            },
            handle,
            indent=2,
        )
    print(f"[atlas] wrote {csv_path}")
    print(f"[atlas] wrote {examples_path}")


if __name__ == "__main__":
    main()
