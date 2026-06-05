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
from medsam_mica.metrics import boundary_f1_score, dice_score, false_negative_rate, false_positive_rate, iou_score
from scripts.run_stage1_medsam_eval import load_metadata, load_rgb_image


def load_mask_np(path: str | Path) -> np.ndarray:
    mask = np.array(Image.open(path).convert("L"))
    return (mask > 0).astype(np.uint8)


def load_binary_mask_tensor(path: str | Path) -> torch.Tensor:
    mask = load_mask_np(path).astype(np.float32)
    return torch.from_numpy(mask).unsqueeze(0).unsqueeze(0)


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


def foreground_points(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        raise ValueError("empty mask")
    return np.stack([xs, ys], axis=1)


def centroid_point(mask: np.ndarray) -> list[float]:
    pts = foreground_points(mask)
    return [float(np.round(pts[:, 0].mean())), float(np.round(pts[:, 1].mean()))]


def random_foreground_point(mask: np.ndarray, rng: random.Random) -> list[float]:
    pts = foreground_points(mask)
    x, y = pts[rng.randrange(len(pts))]
    return [float(x), float(y)]


def boundary_near_point(mask: np.ndarray) -> list[float]:
    pts = foreground_points(mask)
    x0, y0 = pts[:, 0].min(), pts[:, 1].min()
    x1, y1 = pts[:, 0].max(), pts[:, 1].max()
    dist = np.minimum.reduce([pts[:, 0] - x0, x1 - pts[:, 0], pts[:, 1] - y0, y1 - pts[:, 1]])
    x, y = pts[int(np.argmin(dist))]
    return [float(x), float(y)]


def make_variant_prompt(record: dict[str, Any], variant: str, original_hw: tuple[int, int], rng: random.Random) -> PromptInputs:
    mask = load_mask_np(record["mask_path"])
    if variant == "tight_box":
        return PromptInputs(boxes=scale_box_to_1024(record["box_xyxy"], original_hw))
    if variant == "loose_box_10pct":
        return PromptInputs(boxes=scale_box_to_1024(expand_box(record["box_xyxy"], original_hw, 0.10), original_hw))
    if variant == "centroid_pos":
        coords = scale_points_to_1024([centroid_point(mask)], original_hw)
        labels = torch.tensor([[1]], dtype=torch.int64)
        return PromptInputs(point_coords=coords, point_labels=labels)
    if variant == "default_pos_neg":
        pos = scale_points_to_1024([record["point_xy"]], original_hw)
        neg = scale_points_to_1024([record["negative_point_xy"]], original_hw)
        labels = torch.tensor([[1, 0]], dtype=torch.int64)
        return PromptInputs(point_coords=torch.cat([pos, neg], dim=1), point_labels=labels)
    if variant == "random_pos":
        coords = scale_points_to_1024([random_foreground_point(mask, rng)], original_hw)
        labels = torch.tensor([[1]], dtype=torch.int64)
        return PromptInputs(point_coords=coords, point_labels=labels)
    if variant == "boundary_near_pos":
        coords = scale_points_to_1024([boundary_near_point(mask)], original_hw)
        labels = torch.tensor([[1]], dtype=torch.int64)
        return PromptInputs(point_coords=coords, point_labels=labels)
    if variant == "three_pos":
        pts = [centroid_point(mask), random_foreground_point(mask, rng), random_foreground_point(mask, rng)]
        coords = scale_points_to_1024(pts, original_hw)
        labels = torch.tensor([[1, 1, 1]], dtype=torch.int64)
        return PromptInputs(point_coords=coords, point_labels=labels)
    if variant == "three_pos_one_neg":
        pts = [centroid_point(mask), random_foreground_point(mask, rng), random_foreground_point(mask, rng), record["negative_point_xy"]]
        coords = scale_points_to_1024(pts, original_hw)
        labels = torch.tensor([[1, 1, 1, 0]], dtype=torch.int64)
        return PromptInputs(point_coords=coords, point_labels=labels)
    raise ValueError(f"Unsupported variant: {variant}")


@torch.inference_mode()
def evaluate_record(model: torch.nn.Module, record: dict[str, Any], variant: str, device: str, input_mode: str, rng: random.Random) -> dict[str, Any]:
    image_np, image_tensor = load_rgb_image(record["image_path"])
    target_mask = load_binary_mask_tensor(record["mask_path"]).to(device)
    prompt = make_variant_prompt(record, variant, image_np.shape[:2], rng)
    output = forward_medsam(model, image_tensor.to(device), prompt, output_size=image_np.shape[:2], input_mode=input_mode)
    logits = output.logits
    return {
        **record,
        "prompt_variant": variant,
        "dice": dice_score(logits, target_mask, from_logits=True),
        "iou": iou_score(logits, target_mask, from_logits=True),
        "boundary_f1": boundary_f1_score(logits, target_mask, from_logits=True),
        "false_negative_rate": false_negative_rate(logits, target_mask, from_logits=True),
        "false_positive_rate": false_positive_rate(logits, target_mask, from_logits=True),
    }


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["dataset"], row["prompt_variant"]), []).append(row)
    summaries = []
    for (dataset, variant), group in sorted(groups.items()):
        dice = [float(row["dice"]) for row in group]
        summaries.append(
            {
                "dataset": dataset,
                "prompt_variant": variant,
                "n": len(group),
                "mean_dice": mean(dice) if dice else 0.0,
                "median_dice": float(np.median(dice)) if dice else 0.0,
                "success_70": sum(value >= 0.70 for value in dice) / max(len(dice), 1),
                "failure_20": sum(value <= 0.20 for value in dice) / max(len(dice), 1),
            }
        )
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate prompt construction variants for MedSAM/SAM.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--processed-root", default="data/processed")
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--variants", nargs="+", default=[
        "tight_box",
        "loose_box_10pct",
        "centroid_pos",
        "default_pos_neg",
        "random_pos",
        "boundary_near_pos",
        "three_pos",
        "three_pos_one_neg",
    ])
    parser.add_argument("--max-samples-per-dataset", type=int, default=500)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-type", default="vit_b")
    parser.add_argument("--input-mode", choices=["medsam", "sam"], default="medsam")
    parser.add_argument("--output-dir", default="runs/prompt_variant_eval")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    model = load_medsam(args.checkpoint, model_type=args.model_type, device=args.device)
    processed_root = Path(args.processed_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, Any]] = []
    metrics_path = output_dir / "metrics.jsonl"
    with metrics_path.open("w", encoding="utf-8") as handle:
        for dataset in args.datasets:
            metadata_path = processed_root / dataset / "metadata.jsonl"
            records = load_metadata(metadata_path)
            if args.max_samples_per_dataset is not None:
                records = records[: args.max_samples_per_dataset]
            print(f"[prompt-variants] dataset={dataset} records={len(records)} variants={len(args.variants)}", flush=True)
            for record_index, record in enumerate(records, start=1):
                for variant in args.variants:
                    row = evaluate_record(model, record, variant, args.device, args.input_mode, rng)
                    all_rows.append(row)
                    handle.write(json.dumps(row) + "\n")
                if record_index % 50 == 0 or record_index == len(records):
                    handle.flush()
                    print(f"[prompt-variants] dataset={dataset} completed={record_index}/{len(records)}", flush=True)

    summaries = summarize(all_rows)
    with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0].keys()) if summaries else [])
        if summaries:
            writer.writeheader()
            writer.writerows(summaries)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump({"summaries": summaries}, handle, indent=2)
    print(f"Wrote prompt variant metrics to {metrics_path}")


if __name__ == "__main__":
    main()
