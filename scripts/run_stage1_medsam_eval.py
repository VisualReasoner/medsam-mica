#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medsam_mica.config import FailureBankConfig, SegmentationCase
from medsam_mica.failure_bank import build_failure_bank
from medsam_mica.medsam import PromptInputs, forward_medsam, load_medsam, scale_box_to_1024, scale_points_to_1024
from medsam_mica.metrics import boundary_f1_score, dice_score, false_negative_rate, false_positive_rate, hausdorff95, iou_score


def load_metadata(metadata_path: str | Path) -> List[dict]:
    records = []
    with Path(metadata_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def load_rgb_image(path: str | Path) -> tuple[np.ndarray, torch.Tensor]:
    image = np.array(Image.open(path).convert("RGB"))
    pil = Image.fromarray(image)
    resized = pil.resize((1024, 1024), resample=Image.BILINEAR)
    tensor = torch.from_numpy(np.array(resized).astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    return image, tensor


def load_binary_mask(path: str | Path) -> torch.Tensor:
    mask = np.array(Image.open(path).convert("L"))
    mask = (mask > 0).astype(np.float32)
    return torch.from_numpy(mask).unsqueeze(0).unsqueeze(0)


def make_prompts(record: dict, prompt_type: str, original_hw: tuple[int, int]) -> PromptInputs:
    if prompt_type == "box":
        box = scale_box_to_1024(record["box_xyxy"], original_hw)
        return PromptInputs(boxes=box)
    if prompt_type == "point":
        pos = scale_points_to_1024([record["point_xy"]], original_hw)
        neg = scale_points_to_1024([record["negative_point_xy"]], original_hw)
        point_coords = torch.cat([pos, neg], dim=1)
        point_labels = torch.tensor([[1, 0]], dtype=torch.int64)
        return PromptInputs(point_coords=point_coords, point_labels=point_labels)
    raise ValueError(f"Unsupported prompt_type: {prompt_type}")


def record_to_case(record: dict, dice: float, prompt_type: str) -> SegmentationCase:
    return SegmentationCase(
        case_id=f"{record['sample_id']}::{prompt_type}",
        dice=dice,
        prompt_type=prompt_type,
        modality=record.get("modality"),
        anatomy=record.get("anatomy"),
        metadata={
            "dataset": record.get("dataset", ""),
            "split": record.get("split", ""),
            "sample_id": record.get("sample_id", ""),
        },
    )


@torch.inference_mode()
def evaluate_record(model: torch.nn.Module, record: dict, prompt_type: str, device: str) -> dict:
    image_np, image_tensor = load_rgb_image(record["image_path"])
    target_mask = load_binary_mask(record["mask_path"]).to(device)
    prompts = make_prompts(record, prompt_type, image_np.shape[:2])
    output = forward_medsam(
        model,
        image_tensor.to(device),
        prompts,
        output_size=image_np.shape[:2],
        input_mode=evaluate_record.input_mode,
    )
    logits = output.logits
    metrics = {
        "dice": dice_score(logits, target_mask, from_logits=True),
        "iou": iou_score(logits, target_mask, from_logits=True),
        "boundary_f1": boundary_f1_score(logits, target_mask, from_logits=True),
        "false_negative_rate": false_negative_rate(logits, target_mask, from_logits=True),
        "false_positive_rate": false_positive_rate(logits, target_mask, from_logits=True),
        "hd95": hausdorff95(logits, target_mask, from_logits=True),
    }
    return {
        **record,
        "prompt_type": prompt_type,
        **metrics,
    }


evaluate_record.input_mode = "medsam"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MedSAM stage-1 paper evaluation and build a failure bank.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--processed-root", default="data/processed")
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--prompt-types", nargs="+", default=["box", "point"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-type", default="vit_b")
    parser.add_argument("--input-mode", choices=["medsam", "sam"], default="medsam")
    parser.add_argument("--max-samples-per-dataset", type=int, default=None)
    parser.add_argument("--output-dir", default="runs/stage1_eval")
    parser.add_argument("--success-threshold", type=float, default=0.8)
    parser.add_argument("--failure-threshold", type=float, default=0.2)
    args = parser.parse_args()

    model = load_medsam(args.checkpoint, model_type=args.model_type, device=args.device)
    evaluate_record.input_mode = args.input_mode
    processed_root = Path(args.processed_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_names = args.datasets or [path.name for path in processed_root.iterdir() if path.is_dir()]

    cases: List[SegmentationCase] = []
    total_records = 0
    for dataset_name in dataset_names:
        metadata_path = processed_root / dataset_name / "metadata.jsonl"
        if not metadata_path.exists():
            continue
        total_records += len(load_metadata(metadata_path))
    if args.max_samples_per_dataset is not None:
        total_records = min(total_records, args.max_samples_per_dataset * len(dataset_names))
    total_evals = total_records * len(args.prompt_types)
    completed_evals = 0

    metrics_path = output_dir / "metrics.jsonl"
    metrics_handle = metrics_path.open("w", encoding="utf-8")
    for dataset_name in dataset_names:
        metadata_path = processed_root / dataset_name / "metadata.jsonl"
        if not metadata_path.exists():
            continue
        records = load_metadata(metadata_path)
        if args.max_samples_per_dataset is not None:
            records = records[: args.max_samples_per_dataset]
        print(f"[eval] dataset={dataset_name} records={len(records)} prompts={args.prompt_types}", flush=True)
        for record in records:
            for prompt_type in args.prompt_types:
                result = evaluate_record(model, record, prompt_type, args.device)
                metrics_handle.write(json.dumps(result) + "\n")
                cases.append(record_to_case(record, result["dice"], prompt_type))
                completed_evals += 1
                if completed_evals % 100 == 0 or completed_evals == total_evals:
                    metrics_handle.flush()
                    print(f"[eval] completed={completed_evals}/{total_evals}", flush=True)
    metrics_handle.close()

    bank = build_failure_bank(
        cases,
        FailureBankConfig(
            success_threshold=args.success_threshold,
            failure_threshold=args.failure_threshold,
            match_on=("anatomy",),
            contrast_on=("modality", "prompt_type"),
            max_pairs_per_failure=5,
        ),
    )
    failure_bank_path = output_dir / "failure_bank.json"
    with failure_bank_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "summary": bank.summary(),
                "pairs": [
                    {
                        "clean_case": case.clean_case.case_id,
                        "corrupt_case": case.corrupt_case.case_id,
                        "contrast_axes": case.contrast_axes,
                    }
                    for case in bank.matched_pairs()
                ],
            },
            handle,
            indent=2,
        )
    print(f"Wrote metrics to {metrics_path}")
    print(f"Wrote failure bank to {failure_bank_path}")


if __name__ == "__main__":
    main()
