#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def longest_true_run(values: list[bool]) -> int:
    best = 0
    current = 0
    for value in values:
        if value:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best


def get_slice_index(row: dict[str, Any]) -> int | None:
    if "slice_index" in row and row["slice_index"] is not None:
        return int(row["slice_index"])
    sample_id = str(row.get("sample_id", ""))
    match = re.search(r"_slice(\d+)", sample_id)
    if match:
        return int(match.group(1))
    match = re.search(r"_frame(\d+)", sample_id)
    if match:
        return int(match.group(1))
    return None


def summarize_group(rows: list[dict[str, Any]], *, box_threshold: float, point_threshold: float) -> dict[str, Any]:
    sorted_rows = sorted(rows, key=lambda row: int(row.get("slice_index", 0)))
    box = [float(row["box_dice"]) for row in sorted_rows]
    point = [float(row["point_dice"]) for row in sorted_rows]
    gap = [float(row.get("prompt_routing_gap", b - p)) for row, b, p in zip(sorted_rows, box, point)]
    failure = [b >= box_threshold and p <= point_threshold for b, p in zip(box, point)]
    slice_indices = [int(get_slice_index(row) or 0) for row in sorted_rows]
    return {
        "dataset": sorted_rows[0].get("dataset", ""),
        "modality": sorted_rows[0].get("modality", ""),
        "case_id": sorted_rows[0].get("case_id", ""),
        "anatomy": sorted_rows[0].get("anatomy", ""),
        "label_id": sorted_rows[0].get("label_id", ""),
        "n_slices": len(sorted_rows),
        "slice_min": min(slice_indices),
        "slice_max": max(slice_indices),
        "mean_box_dice": mean(box),
        "mean_point_dice": mean(point),
        "mean_prompt_routing_gap": mean(gap),
        "max_prompt_routing_gap": max(gap),
        "failure_slice_fraction": sum(failure) / max(len(failure), 1),
        "n_failure_slices": sum(failure),
        "longest_failure_cluster": longest_true_run(failure),
        "box_threshold": box_threshold,
        "point_threshold": point_threshold,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize slice-wise prompt-routing failures as volume-level 3D clusters.")
    parser.add_argument("--counterfactuals", default="runs/prompt_routing_counterfactuals/all_pairs.jsonl")
    parser.add_argument("--output-dir", default="runs/volume_prompt_routing")
    parser.add_argument("--box-threshold", type=float, default=0.7)
    parser.add_argument("--point-threshold", type=float, default=0.2)
    parser.add_argument("--min-slices", type=int, default=2)
    args = parser.parse_args()

    rows = load_jsonl(Path(args.counterfactuals))
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if "case_id" not in row or get_slice_index(row) is None:
            continue
        key = (
            str(row.get("dataset", "")),
            str(row.get("case_id", "")),
            str(row.get("anatomy", "")),
            str(row.get("label_id", "")),
        )
        groups[key].append(row)

    summaries = [
        summarize_group(group_rows, box_threshold=args.box_threshold, point_threshold=args.point_threshold)
        for group_rows in groups.values()
        if len(group_rows) >= args.min_slices
    ]
    summaries.sort(key=lambda row: (row["longest_failure_cluster"], row["mean_prompt_routing_gap"]), reverse=True)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "volume_prompt_routing_summary.csv"
    json_path = output_dir / "volume_prompt_routing_summary.json"
    aggregate_path = output_dir / "volume_prompt_routing_aggregate.json"

    if summaries:
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summaries[0].keys()))
            writer.writeheader()
            writer.writerows(summaries)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(summaries, handle, indent=2)

    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in summaries:
        by_dataset[row["dataset"]].append(row)
    aggregate = {
        "counterfactuals": args.counterfactuals,
        "n_volume_targets": len(summaries),
        "box_threshold": args.box_threshold,
        "point_threshold": args.point_threshold,
        "mean_longest_failure_cluster": mean([row["longest_failure_cluster"] for row in summaries]) if summaries else 0.0,
        "mean_failure_slice_fraction": mean([row["failure_slice_fraction"] for row in summaries]) if summaries else 0.0,
        "by_dataset": {
            dataset: {
                "n_volume_targets": len(dataset_rows),
                "mean_longest_failure_cluster": mean([row["longest_failure_cluster"] for row in dataset_rows]),
                "mean_failure_slice_fraction": mean([row["failure_slice_fraction"] for row in dataset_rows]),
                "mean_prompt_routing_gap": mean([row["mean_prompt_routing_gap"] for row in dataset_rows]),
            }
            for dataset, dataset_rows in sorted(by_dataset.items())
        },
        "outputs": {
            "csv": str(csv_path),
            "json": str(json_path),
        },
    }
    with aggregate_path.open("w", encoding="utf-8") as handle:
        json.dump(aggregate, handle, indent=2)
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
