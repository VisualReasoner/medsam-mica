#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SAM_MED3D_ROOT = REPO_ROOT / "external" / "SAM-Med3D"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SAM_MED3D_ROOT) not in sys.path:
    sys.path.insert(0, str(SAM_MED3D_ROOT))

import medim
import numpy as np
import SimpleITK as sitk

from utils.infer_utils import validate_paired_img_gt
from utils.metric_utils import compute_metrics


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_key: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in rows:
        by_key.setdefault((row["dataset"], int(row["num_clicks"])), []).append(row)
    return {
        "n_rows": len(rows),
        "by_dataset_clicks": {
            f"{dataset}::clicks{clicks}": {
                "n": len(group),
                "mean_class_dice": mean(float(row["dice"]) for row in group),
                "mean_foreground_dice": mean(float(row.get("foreground_dice", row["dice"])) for row in group),
            }
            for (dataset, clicks), group in sorted(by_key.items())
        },
        "by_clicks": {
            str(clicks): {
                "n": len([row for row in rows if int(row["num_clicks"]) == clicks]),
                "mean_class_dice": mean(float(row["dice"]) for row in rows if int(row["num_clicks"]) == clicks),
                "mean_foreground_dice": mean(
                    float(row.get("foreground_dice", row["dice"])) for row in rows if int(row["num_clicks"]) == clicks
                ),
            }
            for clicks in sorted({int(row["num_clicks"]) for row in rows})
        },
    }


def metric_to_dice(metrics: Any) -> float:
    # SAM-Med3D's metric utility returns different shapes across versions; handle common cases.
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SAM-Med3D volume prompt curve on our raw NIfTI manifest.")
    parser.add_argument("--manifest", default="runs/three_d/volume_manifest.jsonl")
    parser.add_argument("--output-dir", default="runs/three_d/sam_med3d_eval")
    parser.add_argument("--checkpoint-url", default="https://huggingface.co/blueyo0/SAM-Med3D/blob/main/sam_med3d_turbo.pth")
    parser.add_argument("--num-clicks", nargs="+", type=int, default=[1, 3, 5])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--crop-size", type=int, default=128)
    parser.add_argument("--target-spacing", nargs=3, type=float, default=[1.5, 1.5, 1.5])
    parser.add_argument("--seed", type=int, default=233)
    args = parser.parse_args()

    rows = load_jsonl(Path(args.manifest))
    if args.limit is not None:
        rows = rows[: args.limit]

    output_dir = Path(args.output_dir)
    pred_dir = output_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    print(f"[sam-med3d] loading model checkpoint={args.checkpoint_url}", flush=True)
    model = medim.create_model("SAM-Med3D", pretrained=True, checkpoint_path=args.checkpoint_url)

    metrics_path = output_dir / "metrics.jsonl"
    results: list[dict[str, Any]] = []
    with metrics_path.open("w", encoding="utf-8") as handle:
        for row_index, row in enumerate(rows, start=1):
            for num_clicks in args.num_clicks:
                out_path = pred_dir / f"{row['dataset']}__{row['case_id']}__clicks{num_clicks}.nii.gz"
                print(
                    f"[sam-med3d] {row_index}/{len(rows)} dataset={row['dataset']} case={row['case_id']} clicks={num_clicks}",
                    flush=True,
                )
                try:
                    validate_paired_img_gt(
                        model,
                        row["image_path"],
                        row["label_path"],
                        str(out_path),
                        num_clicks=num_clicks,
                        crop_size=args.crop_size,
                        target_spacing=tuple(args.target_spacing),
                        seed=args.seed,
                    )
                    metrics = compute_metrics(
                        gt_path=row["label_path"],
                        pred_path=str(out_path),
                        metrics=["dice"],
                        classes=None,
                    )
                    dice = metric_to_dice(metrics)
                    foreground_dice = binary_foreground_dice(row["label_path"], str(out_path))
                    result = {
                        **row,
                        "model": "SAM-Med3D",
                        "num_clicks": num_clicks,
                        "dice": dice,
                        "foreground_dice": foreground_dice,
                        "raw_metrics": metrics,
                        "prediction_path": str(out_path),
                        "status": "ok",
                    }
                except Exception as exc:
                    result = {
                        **row,
                        "model": "SAM-Med3D",
                        "num_clicks": num_clicks,
                        "dice": 0.0,
                        "prediction_path": str(out_path),
                        "status": "error",
                        "error": repr(exc),
                    }
                    print(f"[sam-med3d] ERROR {result['error']}", flush=True)
                results.append(result)
                handle.write(json.dumps(result) + "\n")
                handle.flush()

    summary = summarize([row for row in results if row["status"] == "ok"])
    summary["n_errors"] = sum(row["status"] != "ok" for row in results)
    summary["metrics_path"] = str(metrics_path)
    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
