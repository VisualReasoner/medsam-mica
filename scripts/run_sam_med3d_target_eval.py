#!/usr/bin/env python3

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import defaultdict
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
import torch

from utils.infer_utils import (
    data_postprocess,
    data_preprocess,
    get_subject_and_meta_info,
    read_arr_from_nifti,
    sam_model_infer,
    save_numpy_to_nifti,
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def binary_dice_arrays(gt: np.ndarray, pred: np.ndarray) -> float:
    gt = gt > 0
    pred = pred > 0
    denom = int(gt.sum() + pred.sum())
    if denom == 0:
        return 1.0
    return float(2 * np.logical_and(gt, pred).sum() / denom)


def run_single_target(
    model: Any,
    image_path: str,
    label_path: str,
    label_index: int,
    output_path: Path,
    num_clicks: int,
    crop_size: int,
    target_spacing: tuple[float, float, float],
    seed: int,
) -> float:
    torch.manual_seed(seed)
    np.random.seed(seed)

    subject, meta_info = get_subject_and_meta_info(image_path, label_path)
    _, gt_meta_for_saving = read_arr_from_nifti(label_path, get_meta_info=True)
    target_subject = copy.deepcopy(subject)
    target_meta = copy.deepcopy(meta_info)
    roi_image, roi_label, target_meta = data_preprocess(
        target_subject,
        target_meta,
        category_index=label_index,
        target_spacing=target_spacing,
        crop_size=crop_size,
    )
    roi_pred_numpy, _ = sam_model_infer(
        model,
        roi_image,
        roi_gt=roi_label,
        num_clicks=num_clicks,
        prev_low_res_mask=None,
    )
    pred_original = data_postprocess(roi_pred_numpy, target_meta)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_numpy_to_nifti(pred_original.astype(np.uint8), str(output_path), gt_meta_for_saving)

    label_arr = sitk.GetArrayFromImage(sitk.ReadImage(label_path))
    target_arr = (label_arr == label_index).astype(np.uint8)
    return binary_dice_arrays(target_arr, pred_original)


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
                "mean_dice": mean(float(row["dice"]) for row in group),
            }
            for (dataset, clicks), group in sorted(by_key.items())
        },
        "by_clicks": {
            str(clicks): {
                "n": len(group),
                "mean_dice": mean(float(row["dice"]) for row in group),
            }
            for clicks, group in sorted(by_clicks.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run target-specific binary SAM-Med3D evaluation on 3D volume targets.")
    parser.add_argument("--manifest", default="runs/three_d/target_manifest.jsonl")
    parser.add_argument("--output-dir", default="runs/three_d/sam_med3d_target_eval")
    parser.add_argument("--checkpoint-url", default="https://huggingface.co/blueyo0/SAM-Med3D/blob/main/sam_med3d_turbo.pth")
    parser.add_argument("--num-clicks", nargs="+", type=int, default=[1, 3, 5])
    parser.add_argument("--crop-size", type=int, default=128)
    parser.add_argument("--target-spacing", nargs=3, type=float, default=[1.5, 1.5, 1.5])
    parser.add_argument("--seed", type=int, default=233)
    args = parser.parse_args()

    rows = load_jsonl(Path(args.manifest))
    output_dir = Path(args.output_dir)
    pred_dir = output_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    print(f"[sam-med3d-target] loading model checkpoint={args.checkpoint_url}", flush=True)
    model = medim.create_model("SAM-Med3D", pretrained=True, checkpoint_path=args.checkpoint_url)

    results = []
    metrics_path = output_dir / "metrics.jsonl"
    with metrics_path.open("w", encoding="utf-8") as handle:
        for row_index, row in enumerate(rows, start=1):
            for num_clicks in args.num_clicks:
                out_path = pred_dir / (
                    f"{row['dataset']}__{row['case_id']}__label{int(row['label_index'])}__clicks{num_clicks}.nii.gz"
                )
                print(
                    f"[sam-med3d-target] {row_index}/{len(rows)} dataset={row['dataset']} "
                    f"case={row['case_id']} label={row['label_index']} clicks={num_clicks}",
                    flush=True,
                )
                try:
                    dice = run_single_target(
                        model=model,
                        image_path=row["image_path"],
                        label_path=row["label_path"],
                        label_index=int(row["label_index"]),
                        output_path=out_path,
                        num_clicks=num_clicks,
                        crop_size=args.crop_size,
                        target_spacing=tuple(args.target_spacing),
                        seed=args.seed,
                    )
                    result = {
                        **row,
                        "model": "SAM-Med3D",
                        "num_clicks": num_clicks,
                        "dice": dice,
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
                    print(f"[sam-med3d-target] ERROR {result['error']}", flush=True)
                results.append(result)
                handle.write(json.dumps(result) + "\n")
                handle.flush()

    ok_rows = [row for row in results if row["status"] == "ok"]
    summary = summarize(ok_rows)
    summary["n_errors"] = sum(row["status"] != "ok" for row in results)
    summary["metrics_path"] = str(metrics_path)
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
