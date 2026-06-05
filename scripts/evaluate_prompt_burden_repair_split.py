#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import torch
from PIL import Image

from medsam_mica.medsam import PromptInputs, forward_medsam, load_medsam, scale_box_to_1024, scale_points_to_1024
from medsam_mica.metrics import dice_score
from medsam_mica.sparse_autoencoder import TopKSparseAutoencoder
from scripts.run_stage1_medsam_eval import load_binary_mask, load_rgb_image
from scripts.train_prompt_routing_adapter import load_rows, split_rows


BOTTLENECK_MODULE = "mask_decoder.transformer.layers.0.cross_attn_image_to_token"


def load_mask_np(path: str | Path) -> np.ndarray:
    mask = np.array(Image.open(path).convert("L"))
    return (mask > 0).astype(np.uint8)


def foreground_points(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        raise ValueError("empty mask")
    return np.stack([xs, ys], axis=1)


def background_points(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.where(mask == 0)
    if len(xs) == 0:
        raise ValueError("empty background")
    return np.stack([xs, ys], axis=1)


def centroid_point(mask: np.ndarray) -> list[float]:
    pts = foreground_points(mask)
    center = np.array([pts[:, 0].mean(), pts[:, 1].mean()])
    distances = ((pts - center[None, :]) ** 2).sum(axis=1)
    x, y = pts[int(np.argmin(distances))]
    return [float(x), float(y)]


def random_foreground_point(mask: np.ndarray, rng: random.Random) -> list[float]:
    pts = foreground_points(mask)
    x, y = pts[rng.randrange(len(pts))]
    return [float(x), float(y)]


def bbox_boundary_near_point(mask: np.ndarray) -> list[float]:
    pts = foreground_points(mask)
    x0, y0 = pts[:, 0].min(), pts[:, 1].min()
    x1, y1 = pts[:, 0].max(), pts[:, 1].max()
    dist = np.minimum.reduce([pts[:, 0] - x0, x1 - pts[:, 0], pts[:, 1] - y0, y1 - pts[:, 1]])
    x, y = pts[int(np.argmin(dist))]
    return [float(x), float(y)]


def farthest_foreground_points(mask: np.ndarray, k: int, rng: random.Random) -> list[list[float]]:
    pts = foreground_points(mask).astype(np.float32)
    selected = [np.array(centroid_point(mask), dtype=np.float32)]
    while len(selected) < k:
        distances = np.stack([((pts - point[None, :]) ** 2).sum(axis=1) for point in selected], axis=0)
        min_dist = distances.min(axis=0)
        max_dist = min_dist.max()
        candidates = np.flatnonzero(np.isclose(min_dist, max_dist))
        idx = int(candidates[rng.randrange(len(candidates))])
        selected.append(pts[idx])
    return [[float(point[0]), float(point[1])] for point in selected[:k]]


def negative_points(mask: np.ndarray, n: int, rng: random.Random, fallback: list[float] | None = None) -> list[list[float]]:
    h, w = mask.shape
    fg = foreground_points(mask)
    x0, y0 = int(fg[:, 0].min()), int(fg[:, 1].min())
    x1, y1 = int(fg[:, 0].max()), int(fg[:, 1].max())
    pad = max(5, int(0.10 * max(x1 - x0 + 1, y1 - y0 + 1)))
    xa, xb = max(0, x0 - pad), min(w - 1, x1 + pad)
    ya, yb = max(0, y0 - pad), min(h - 1, y1 + pad)
    band = np.zeros_like(mask, dtype=bool)
    band[ya : yb + 1, xa : xb + 1] = True
    candidates_y, candidates_x = np.where((mask == 0) & band)
    candidates = list(zip(candidates_x.tolist(), candidates_y.tolist()))
    if not candidates:
        bg = background_points(mask)
        candidates = [(int(x), int(y)) for x, y in bg]
    points: list[list[float]] = []
    if fallback is not None:
        points.append([float(fallback[0]), float(fallback[1])])
    while len(points) < n:
        x, y = candidates[rng.randrange(len(candidates))]
        points.append([float(x), float(y)])
    return points[:n]


def clip_box(box: list[float], hw: tuple[int, int]) -> list[float]:
    h, w = hw
    x0, y0, x1, y1 = box
    return [
        float(max(0, min(w - 1, x0))),
        float(max(0, min(h - 1, y0))),
        float(max(0, min(w - 1, x1))),
        float(max(0, min(h - 1, y1))),
    ]


def expand_box(box: list[float], hw: tuple[int, int], fraction: float) -> list[float]:
    x0, y0, x1, y1 = map(float, box)
    pad_x = max(2.0, (x1 - x0 + 1.0) * fraction)
    pad_y = max(2.0, (y1 - y0 + 1.0) * fraction)
    return clip_box([x0 - pad_x, y0 - pad_y, x1 + pad_x, y1 + pad_y], hw)


def point_prompt(points: list[list[float]], labels: list[int], original_hw: tuple[int, int]) -> PromptInputs:
    return PromptInputs(
        point_coords=scale_points_to_1024(points, original_hw),
        point_labels=torch.tensor([labels], dtype=torch.int64),
    )


def make_prompt(record: dict[str, Any], variant: str, original_hw: tuple[int, int], rng: random.Random) -> PromptInputs:
    mask = load_mask_np(record["mask_path"])
    if variant == "tight_box":
        return PromptInputs(boxes=scale_box_to_1024(record["box_xyxy"], original_hw))
    if variant == "loose_box_10pct":
        return PromptInputs(boxes=scale_box_to_1024(expand_box(record["box_xyxy"], original_hw, 0.10), original_hw))
    if variant == "box_plus_centroid_point":
        return PromptInputs(
            boxes=scale_box_to_1024(record["box_xyxy"], original_hw),
            point_coords=scale_points_to_1024([centroid_point(mask)], original_hw),
            point_labels=torch.tensor([[1]], dtype=torch.int64),
        )
    if variant == "centroid_pos":
        return point_prompt([centroid_point(mask)], [1], original_hw)
    if variant == "random_pos":
        return point_prompt([random_foreground_point(mask, rng)], [1], original_hw)
    if variant == "boundary_near_pos":
        return point_prompt([bbox_boundary_near_point(mask)], [1], original_hw)
    if variant == "default_pos_neg":
        return point_prompt([record["point_xy"], record["negative_point_xy"]], [1, 0], original_hw)
    if variant == "three_pos":
        return point_prompt(farthest_foreground_points(mask, 3, rng), [1, 1, 1], original_hw)
    if variant == "three_pos_one_neg":
        points = farthest_foreground_points(mask, 3, rng) + negative_points(mask, 1, rng, fallback=record.get("negative_point_xy"))
        return point_prompt(points, [1, 1, 1, 0], original_hw)
    if variant == "five_mixed_points":
        points = farthest_foreground_points(mask, 3, rng) + negative_points(mask, 2, rng, fallback=record.get("negative_point_xy"))
        return point_prompt(points, [1, 1, 1, 0, 0], original_hw)
    raise ValueError(f"Unsupported variant: {variant}")


def forward_logits(model: torch.nn.Module, image_tensor: torch.Tensor, prompt: PromptInputs, original_hw: tuple[int, int], input_mode: str) -> torch.Tensor:
    return forward_medsam(model, image_tensor, prompt, output_size=original_hw, input_mode=input_mode).logits


def capture_module(model: torch.nn.Module, module_name: str, run_fn) -> torch.Tensor:
    cache: dict[str, torch.Tensor] = {}
    module = dict(model.named_modules())[module_name]

    def hook(_module, _inputs, output):
        cache["activation"] = output.detach()

    handle = module.register_forward_hook(hook)
    try:
        run_fn()
    finally:
        handle.remove()
    return cache["activation"]


def forward_with_replacement(model: torch.nn.Module, module_name: str, replacement: torch.Tensor, run_fn) -> torch.Tensor:
    module = dict(model.named_modules())[module_name]

    def hook(_module, _inputs, _output):
        return replacement

    handle = module.register_forward_hook(hook)
    try:
        return run_fn()
    finally:
        handle.remove()


def load_sae(path: Path, device: str) -> TopKSparseAutoencoder:
    checkpoint = torch.load(path, map_location=device)
    manifest = checkpoint["manifest"]
    sae = TopKSparseAutoencoder(
        input_dim=manifest["input_dim"],
        dictionary_size=manifest["dictionary_size"],
        topk=manifest["topk"],
    ).to(device)
    sae.load_state_dict(checkpoint["model_state_dict"])
    sae.eval()
    return sae


def load_feature_indices(path: Path, k: int) -> list[int]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [int(row["feature_index"]) for row in rows[:k]]


@torch.inference_mode()
def evaluate_row(model: torch.nn.Module, row: dict[str, Any], variant: str, device: str, input_mode: str, rng: random.Random) -> dict[str, Any]:
    image_np, image_tensor = load_rgb_image(row["image_path"])
    image_tensor = image_tensor.to(device)
    target = load_binary_mask(row["mask_path"]).to(device)
    original_hw = image_np.shape[:2]
    prompt = make_prompt(row, variant, original_hw, rng)
    logits = forward_logits(model, image_tensor, prompt, original_hw, input_mode)
    return {
        "dataset": row["dataset"],
        "modality": row.get("modality", ""),
        "sample_id": row["sample_id"],
        "variant": variant,
        "dice": dice_score(logits, target, from_logits=True),
    }


@torch.inference_mode()
def evaluate_oracle_patch(model: torch.nn.Module, row: dict[str, Any], device: str, input_mode: str) -> dict[str, Any]:
    image_np, image_tensor = load_rgb_image(row["image_path"])
    image_tensor = image_tensor.to(device)
    target = load_binary_mask(row["mask_path"]).to(device)
    original_hw = image_np.shape[:2]
    box_prompt = make_prompt(row, "tight_box", original_hw, random.Random(0))
    point_prompt = make_prompt(row, "default_pos_neg", original_hw, random.Random(0))
    teacher = capture_module(
        model,
        BOTTLENECK_MODULE,
        lambda: forward_logits(model, image_tensor, box_prompt, original_hw, input_mode),
    )
    logits = forward_with_replacement(
        model,
        BOTTLENECK_MODULE,
        teacher,
        lambda: forward_logits(model, image_tensor, point_prompt, original_hw, input_mode),
    )
    return {
        "dataset": row["dataset"],
        "modality": row.get("modality", ""),
        "sample_id": row["sample_id"],
        "variant": "oracle_box_to_point_bottleneck_patch",
        "dice": dice_score(logits, target, from_logits=True),
    }


@torch.inference_mode()
def evaluate_sae_feature_patch(
    model: torch.nn.Module,
    sae: TopKSparseAutoencoder,
    feature_indices: list[int],
    row: dict[str, Any],
    device: str,
    input_mode: str,
) -> dict[str, Any]:
    image_np, image_tensor = load_rgb_image(row["image_path"])
    image_tensor = image_tensor.to(device)
    target = load_binary_mask(row["mask_path"]).to(device)
    original_hw = image_np.shape[:2]
    box_prompt = make_prompt(row, "tight_box", original_hw, random.Random(0))
    point_prompt = make_prompt(row, "default_pos_neg", original_hw, random.Random(0))
    teacher = capture_module(
        model,
        BOTTLENECK_MODULE,
        lambda: forward_logits(model, image_tensor, box_prompt, original_hw, input_mode),
    )
    module = dict(model.named_modules())[BOTTLENECK_MODULE]
    feature_index_tensor = torch.tensor(feature_indices, dtype=torch.long, device=image_tensor.device)

    def hook(_module, _inputs, output):
        base = output
        with torch.no_grad():
            z_base = sae.encode(base)
            z_teacher = sae.encode(teacher.to(base.device, base.dtype))
            z_mixed = z_base.clone()
            z_mixed[..., feature_index_tensor] = z_teacher[..., feature_index_tensor]
            delta = sae.decode(z_mixed) - sae.decode(z_base)
        return base + delta.to(base.device, base.dtype)

    handle = module.register_forward_hook(hook)
    try:
        logits = forward_logits(model, image_tensor, point_prompt, original_hw, input_mode)
    finally:
        handle.remove()
    return {
        "dataset": row["dataset"],
        "modality": row.get("modality", ""),
        "sample_id": row["sample_id"],
        "variant": f"sae_feature_mediation_top{len(feature_indices)}",
        "dice": dice_score(logits, target, from_logits=True),
    }


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        groups.setdefault((row["split_seed"], row["variant"]), []).append(float(row["dice"]))
    by_seed_variant = [
        {
            "split_seed": seed,
            "variant": variant,
            "n": len(values),
            "mean_dice": mean(values),
            "median_dice": float(np.median(values)),
            "success_70": sum(v >= 0.70 for v in values) / len(values),
            "failure_20": sum(v <= 0.20 for v in values) / len(values),
        }
        for (seed, variant), values in sorted(groups.items())
    ]
    pooled: dict[str, list[float]] = {}
    for row in rows:
        pooled.setdefault(row["variant"], []).append(float(row["dice"]))
    all_rows = [
        {
            "split_seed": "ALL",
            "variant": variant,
            "n": len(values),
            "mean_dice": mean(values),
            "median_dice": float(np.median(values)),
            "success_70": sum(v >= 0.70 for v in values) / len(values),
            "failure_20": sum(v <= 0.20 for v in values) / len(values),
        }
        for variant, values in sorted(pooled.items())
    ]
    return by_seed_variant + all_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate prompt-burden variants on the exact adapter repair test splits.")
    parser.add_argument("--checkpoint", default="work_dir/MedSAM/medsam_vit_b.pth")
    parser.add_argument("--counterfactuals", default="runs/prompt_routing_counterfactuals/high_gap_70_20.jsonl")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--train-fraction", type=float, default=0.7)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 41])
    parser.add_argument("--variants", nargs="+", default=[
        "centroid_pos",
        "random_pos",
        "boundary_near_pos",
        "default_pos_neg",
        "three_pos",
        "three_pos_one_neg",
        "five_mixed_points",
        "tight_box",
        "loose_box_10pct",
        "box_plus_centroid_point",
        "oracle_box_to_point_bottleneck_patch",
        "sae_feature_mediation_top50",
    ])
    parser.add_argument("--sae", default="runs/prompt_routing_saes/bottleneck_exact_rtx6000_9620552/layer0_image_to_token_attn_out_sae.pt")
    parser.add_argument("--feature-ranking", default="runs/prompt_routing_saes/bottleneck_exact_rtx6000_9620552/layer0_image_to_token_attn_out_feature_ranking.csv")
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-type", default="vit_b")
    parser.add_argument("--input-mode", choices=["medsam", "sam"], default="medsam")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = load_medsam(args.checkpoint, model_type=args.model_type, device=args.device)
    sae = None
    feature_indices: list[int] = []
    if any(variant.startswith("sae_feature_mediation") for variant in args.variants):
        sae = load_sae(Path(args.sae), args.device)
        feature_indices = load_feature_indices(Path(args.feature_ranking), args.top_k)
    all_rows: list[dict[str, Any]] = []
    metrics_path = output_dir / "prompt_burden_repair_split_metrics.jsonl"
    with metrics_path.open("w", encoding="utf-8") as handle:
        for seed in args.seeds:
            rows = load_rows(Path(args.counterfactuals), limit=args.limit, seed=seed)
            _train, _val, test_rows = split_rows(rows, args.train_fraction, args.val_fraction)
            print(f"[prompt-burden] seed={seed} test_n={len(test_rows)} variants={len(args.variants)}", flush=True)
            for idx, row in enumerate(test_rows, start=1):
                rng = random.Random(seed * 1_000_003 + idx)
                for variant in args.variants:
                    if variant == "oracle_box_to_point_bottleneck_patch":
                        out = evaluate_oracle_patch(model, row, args.device, args.input_mode)
                    elif variant.startswith("sae_feature_mediation"):
                        if sae is None:
                            raise RuntimeError("SAE feature mediation requested but SAE was not loaded.")
                        out = evaluate_sae_feature_patch(model, sae, feature_indices, row, args.device, args.input_mode)
                    else:
                        out = evaluate_row(model, row, variant, args.device, args.input_mode, rng)
                    out["split_seed"] = seed
                    all_rows.append(out)
                    handle.write(json.dumps(out) + "\n")
                if idx % 25 == 0 or idx == len(test_rows):
                    handle.flush()
                    print(f"[prompt-burden] seed={seed} completed={idx}/{len(test_rows)}", flush=True)

    summaries = summarize(all_rows)
    summary_path = output_dir / "prompt_burden_repair_split_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)
    (output_dir / "prompt_burden_repair_split_summary.json").write_text(json.dumps({"summaries": summaries}, indent=2) + "\n")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
