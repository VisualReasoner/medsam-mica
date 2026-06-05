#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List


def load_metrics(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def prompt_pair_key(row: dict) -> tuple[str, str, str, str]:
    return (
        row["dataset"],
        row["sample_id"],
        str(row.get("label_id", "")),
        row.get("anatomy", ""),
    )


def summarize_dataset(dataset: str, pairs: List[dict], eps: float) -> dict:
    box_dice = [row["box_dice"] for row in pairs]
    point_dice = [row["point_dice"] for row in pairs]
    gaps = [row["prompt_routing_gap"] for row in pairs]
    mean_box = mean(box_dice) if box_dice else 0.0
    mean_point = mean(point_dice) if point_dice else 0.0
    high_70_20 = [row for row in pairs if row["box_dice"] >= 0.70 and row["point_dice"] <= 0.20]
    high_80_10 = [row for row in pairs if row["box_dice"] >= 0.80 and row["point_dice"] <= 0.10]
    return {
        "dataset": dataset,
        "n_pairs": len(pairs),
        "mean_box_dice": mean_box,
        "mean_point_dice": mean_point,
        "mean_prompt_routing_gap": mean(gaps) if gaps else 0.0,
        "normalized_prompt_routing_gap": 1.0 - (mean_point / max(mean_box, eps)) if box_dice else 0.0,
        "point_over_box": (mean_point / max(mean_box, eps)) if box_dice else 0.0,
        "high_gap_70_20": len(high_70_20),
        "high_gap_70_20_rate": len(high_70_20) / max(len(pairs), 1),
        "high_gap_80_10": len(high_80_10),
        "high_gap_80_10_rate": len(high_80_10) / max(len(pairs), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build same-image box-vs-point counterfactual banks.")
    parser.add_argument("--runs-root", default="runs")
    parser.add_argument("--eval-dirs", nargs="+", default=None)
    parser.add_argument("--datasets", nargs="+", default=[
        "flare22_ct",
        "msd_prostate_mri",
        "msd_hippocampus_mri",
        "camus_us",
        "kvasir_seg_endoscopy",
    ])
    parser.add_argument("--output-dir", default="runs/prompt_routing_counterfactuals")
    parser.add_argument("--eps", type=float, default=1e-6)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_pairs: List[dict] = []
    summaries: List[dict] = []
    rows_by_dataset: Dict[str, List[dict]] = defaultdict(list)
    if args.eval_dirs:
        for eval_dir in args.eval_dirs:
            metrics_path = Path(eval_dir) / "metrics.jsonl"
            if not metrics_path.exists():
                raise FileNotFoundError(metrics_path)
            for row in load_metrics(metrics_path):
                rows_by_dataset[row["dataset"]].append(row)
    else:
        for dataset in args.datasets:
            metrics_path = Path(args.runs_root) / f"stage1_eval_{dataset}" / "metrics.jsonl"
            if not metrics_path.exists():
                raise FileNotFoundError(metrics_path)
            for row in load_metrics(metrics_path):
                rows_by_dataset[row["dataset"]].append(row)

    for dataset in args.datasets:
        rows = rows_by_dataset.get(dataset, [])
        if not rows:
            continue
        by_key: Dict[tuple[str, str, str, str], dict] = defaultdict(dict)
        for row in rows:
            by_key[prompt_pair_key(row)][row["prompt_type"]] = row

        dataset_pairs: List[dict] = []
        for key, prompt_rows in by_key.items():
            if "box" not in prompt_rows or "point" not in prompt_rows:
                continue
            box = prompt_rows["box"]
            point = prompt_rows["point"]
            box_dice = float(box["dice"])
            point_dice = float(point["dice"])
            gap = box_dice - point_dice
            normalized_gap = 1.0 - (point_dice / max(box_dice, args.eps))
            pair = {
                "dataset": box["dataset"],
                "sample_id": box["sample_id"],
                "case_id": box.get("case_id", ""),
                "modality": box.get("modality", ""),
                "anatomy": box.get("anatomy", ""),
                "label_id": box.get("label_id", ""),
                "image_path": box["image_path"],
                "mask_path": box["mask_path"],
                "box_xyxy": box["box_xyxy"],
                "point_xy": box["point_xy"],
                "negative_point_xy": box["negative_point_xy"],
                "box_dice": box_dice,
                "point_dice": point_dice,
                "prompt_routing_gap": gap,
                "normalized_prompt_routing_gap": normalized_gap,
                "box_iou": float(box["iou"]),
                "point_iou": float(point["iou"]),
                "box_boundary_f1": float(box["boundary_f1"]),
                "point_boundary_f1": float(point["boundary_f1"]),
                "high_gap_70_20": box_dice >= 0.70 and point_dice <= 0.20,
                "high_gap_80_10": box_dice >= 0.80 and point_dice <= 0.10,
            }
            dataset_pairs.append(pair)

        dataset_pairs.sort(key=lambda row: row["prompt_routing_gap"], reverse=True)
        all_pairs.extend(dataset_pairs)
        summaries.append(summarize_dataset(dataset, dataset_pairs, args.eps))

        with (output_dir / f"{dataset}_pairs.jsonl").open("w", encoding="utf-8") as handle:
            for pair in dataset_pairs:
                handle.write(json.dumps(pair) + "\n")

    all_pairs.sort(key=lambda row: row["prompt_routing_gap"], reverse=True)
    summaries.append(summarize_dataset("ALL", all_pairs, args.eps))

    with (output_dir / "all_pairs.jsonl").open("w", encoding="utf-8") as handle:
        for pair in all_pairs:
            handle.write(json.dumps(pair) + "\n")

    with (output_dir / "high_gap_70_20.jsonl").open("w", encoding="utf-8") as handle:
        for pair in all_pairs:
            if pair["high_gap_70_20"]:
                handle.write(json.dumps(pair) + "\n")

    with (output_dir / "high_gap_80_10.jsonl").open("w", encoding="utf-8") as handle:
        for pair in all_pairs:
            if pair["high_gap_80_10"]:
                handle.write(json.dumps(pair) + "\n")

    fieldnames = list(summaries[0].keys())
    with (output_dir / "prompt_routing_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summaries)

    with (output_dir / "prompt_routing_summary.json").open("w", encoding="utf-8") as handle:
        json.dump({"summaries": summaries}, handle, indent=2)

    print(f"Wrote counterfactual bank to {output_dir}")


if __name__ == "__main__":
    main()
