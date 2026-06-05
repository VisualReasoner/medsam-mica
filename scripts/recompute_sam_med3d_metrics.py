#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SAM_MED3D_ROOT = REPO_ROOT / "external" / "SAM-Med3D"
if str(SAM_MED3D_ROOT) not in sys.path:
    sys.path.insert(0, str(SAM_MED3D_ROOT))

import numpy as np
import SimpleITK as sitk

from utils.metric_utils import compute_metrics


def metric_to_dice(metrics: Any) -> float:
    if isinstance(metrics, dict):
        if "dice" in metrics:
            value = metrics["dice"]
            if isinstance(value, dict):
                vals = [float(v) for v in value.values()]
                return mean(vals) if vals else 0.0
            if isinstance(value, (list, tuple)):
                vals = [float(v) for v in value]
                return mean(vals) if vals else 0.0
            return float(value)
        vals = []
        for value in metrics.values():
            if isinstance(value, dict):
                for metric_name in ("dsc", "dice"):
                    if metric_name in value:
                        vals.append(float(value[metric_name]))
                        break
            else:
                try:
                    vals.append(float(value))
                except Exception:
                    pass
        return mean(vals) if vals else 0.0
    if isinstance(metrics, (list, tuple)):
        vals = [float(v) for v in metrics]
        return mean(vals) if vals else 0.0
    return float(metrics)


def binary_foreground_dice(gt_path: str, pred_path: str) -> float:
    gt = sitk.GetArrayFromImage(sitk.ReadImage(gt_path)) > 0
    pred = sitk.GetArrayFromImage(sitk.ReadImage(pred_path)) > 0
    denom = int(gt.sum() + pred.sum())
    if denom == 0:
        return 1.0
    return float(2 * np.logical_and(gt, pred).sum() / denom)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_key: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    by_clicks: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        clicks = int(row["num_clicks"])
        by_key[(row["dataset"], clicks)].append(row)
        by_clicks[clicks].append(row)
    return {
        "n_rows": len(rows),
        "by_dataset_clicks": {
            f"{dataset}::clicks{clicks}": {
                "n": len(group),
                "mean_class_dice": mean(float(row["dice"]) for row in group),
                "mean_foreground_dice": mean(float(row["foreground_dice"]) for row in group),
            }
            for (dataset, clicks), group in sorted(by_key.items())
        },
        "by_clicks": {
            str(clicks): {
                "n": len(group),
                "mean_class_dice": mean(float(row["dice"]) for row in group),
                "mean_foreground_dice": mean(float(row["foreground_dice"]) for row in group),
            }
            for clicks, group in sorted(by_clicks.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute Dice metrics for an existing SAM-Med3D prediction directory.")
    parser.add_argument("--metrics-jsonl", required=True)
    parser.add_argument("--output-jsonl", default=None)
    args = parser.parse_args()

    input_path = Path(args.metrics_jsonl)
    output_path = Path(args.output_jsonl) if args.output_jsonl else input_path.with_name("metrics_recomputed.jsonl")
    rows = [json.loads(line) for line in input_path.read_text().splitlines() if line.strip()]

    updated = []
    for row in rows:
        if row.get("status") != "ok" or not Path(row["prediction_path"]).exists():
            updated.append(row)
            continue
        metrics = compute_metrics(
            gt_path=row["label_path"],
            pred_path=row["prediction_path"],
            metrics=["dice"],
            classes=None,
        )
        updated.append(
            {
                **row,
                "dice": metric_to_dice(metrics),
                "foreground_dice": binary_foreground_dice(row["label_path"], row["prediction_path"]),
                "raw_metrics": metrics,
                "metric_version": "nested_dsc_mean_and_binary_foreground",
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in updated:
            handle.write(json.dumps(row) + "\n")

    ok_rows = [row for row in updated if row.get("status") == "ok" and "foreground_dice" in row]
    summary = summarize(ok_rows)
    summary["source_metrics_path"] = str(input_path)
    summary["output_metrics_path"] = str(output_path)
    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
