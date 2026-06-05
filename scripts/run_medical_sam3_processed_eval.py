#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
MEDICAL_SAM3_INF = REPO_ROOT / "external" / "Medical-SAM3" / "inference"
sys.path.insert(0, str(MEDICAL_SAM3_INF))

from metrics import compute_all_metrics  # noqa: E402
from sam3_inference import SAM3Model, resize_mask  # noqa: E402


TEXT_PROMPT_OVERRIDES = {
    "aorta": "aorta",
    "inferior_vena_cava": "inferior vena cava",
    "kidney": "kidney",
    "liver": "liver",
    "prostate": "prostate",
    "hippocampus": "hippocampus",
    "heart": "heart chamber",
    "left_atrium": "left atrium",
    "polyp": "polyp",
}


def load_metadata(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def load_rgb(path: str | Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def load_mask(path: str | Path) -> np.ndarray:
    return (np.array(Image.open(path).convert("L")) > 0).astype(np.uint8)


def text_prompt(record: dict) -> str:
    anatomy = str(record.get("anatomy", "target")).lower()
    return TEXT_PROMPT_OVERRIDES.get(anatomy, anatomy.replace("_", " "))


def summarize(rows: list[dict]) -> dict:
    groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["prompt_type"])].append(float(row["dice"]))
    by_dataset = []
    for (dataset, prompt_type), values in sorted(groups.items()):
        by_dataset.append(
            {
                "dataset": dataset,
                "prompt_type": prompt_type,
                "n": len(values),
                "mean_dice": float(np.mean(values)),
                "median_dice": float(np.median(values)),
            }
        )
    prompt_groups: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        prompt_groups[row["prompt_type"]].append(float(row["dice"]))
    overall = {
        prompt_type: {
            "n": len(values),
            "mean_dice": float(np.mean(values)),
            "median_dice": float(np.median(values)),
        }
        for prompt_type, values in sorted(prompt_groups.items())
    }
    return {"overall": overall, "by_dataset": by_dataset}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Medical-SAM3 on our processed 2D paper datasets.")
    parser.add_argument("--checkpoint", default="external/Medical-SAM3/checkpoints/checkpoint.pt")
    parser.add_argument("--processed-root", default="data/processed")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=[
            "flare22_ct",
            "msd_prostate_mri",
            "msd_hippocampus_mri",
            "camus_us",
            "kvasir_seg_endoscopy",
        ],
    )
    parser.add_argument("--max-samples-per-dataset", type=int, default=50)
    parser.add_argument("--confidence-threshold", type=float, default=0.1)
    parser.add_argument("--output-dir", default="runs/medical_sam3_eval")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = SAM3Model(
        confidence_threshold=args.confidence_threshold,
        device="cuda",
        checkpoint_path=args.checkpoint,
    )

    rows: list[dict] = []
    for dataset in args.datasets:
        metadata_path = Path(args.processed_root) / dataset / "metadata.jsonl"
        if not metadata_path.exists():
            print(f"[medical-sam3] missing metadata for {dataset}: {metadata_path}", flush=True)
            continue
        records = load_metadata(metadata_path)
        if args.max_samples_per_dataset is not None:
            records = records[: args.max_samples_per_dataset]
        print(f"[medical-sam3] dataset={dataset} records={len(records)}", flush=True)
        for index, record in enumerate(records, start=1):
            image = load_rgb(record["image_path"])
            mask = load_mask(record["mask_path"])
            state = model.encode_image(image)
            box_pred = model.predict_box(state, tuple(record["box_xyxy"]), mask.shape)
            if box_pred is None:
                box_pred = np.zeros_like(mask, dtype=np.uint8)
            elif box_pred.shape != mask.shape:
                box_pred = resize_mask(box_pred, mask.shape)
            prompt = text_prompt(record)
            text_pred = model.predict_text(state, prompt)
            if text_pred is None:
                text_pred = np.zeros_like(mask, dtype=np.uint8)
            elif text_pred.shape != mask.shape:
                text_pred = resize_mask(text_pred, mask.shape)
            for prompt_type, pred in (("box", box_pred), ("text", text_pred)):
                metrics = compute_all_metrics(pred, mask)
                rows.append(
                    {
                        "dataset": dataset,
                        "sample_id": record["sample_id"],
                        "modality": record.get("modality", ""),
                        "anatomy": record.get("anatomy", ""),
                        "prompt_type": prompt_type,
                        "text_prompt": prompt if prompt_type == "text" else "",
                        "dice": metrics.dice,
                        "iou": metrics.iou,
                        "precision": metrics.precision,
                        "recall": metrics.recall,
                    }
                )
            if index % 10 == 0 or index == len(records):
                print(f"[medical-sam3] {dataset} completed={index}/{len(records)}", flush=True)

    metrics_path = output_dir / "metrics.csv"
    with metrics_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "dataset",
                "sample_id",
                "modality",
                "anatomy",
                "prompt_type",
                "text_prompt",
                "dice",
                "iou",
                "precision",
                "recall",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"[medical-sam3] metrics={metrics_path}", flush=True)
    print(f"[medical-sam3] summary={summary_path}", flush=True)


if __name__ == "__main__":
    main()
