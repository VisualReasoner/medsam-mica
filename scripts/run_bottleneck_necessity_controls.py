#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from medsam_mica.config import PatchSpec
from medsam_mica.medsam import PromptInputs, forward_medsam, load_medsam, scale_box_to_1024, scale_points_to_1024
from medsam_mica.metrics import dice_score
from medsam_mica.patching import SegmentationPatcher
from scripts.run_stage1_medsam_eval import load_binary_mask, load_rgb_image


BOTTLENECK_SPEC = PatchSpec("mask_decoder.transformer.layers.0.cross_attn_image_to_token")


def load_counterfactuals(path: Path, datasets: set[str] | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if datasets is not None and row["dataset"] not in datasets:
                continue
            rows.append(row)
    return rows


def make_box_prompt(row: dict[str, Any], original_hw: tuple[int, int]) -> PromptInputs:
    return PromptInputs(boxes=scale_box_to_1024(row["box_xyxy"], original_hw))


def make_point_prompt(row: dict[str, Any], original_hw: tuple[int, int]) -> PromptInputs:
    pos = scale_points_to_1024([row["point_xy"]], original_hw)
    neg = scale_points_to_1024([row["negative_point_xy"]], original_hw)
    return PromptInputs(
        point_coords=torch.cat([pos, neg], dim=1),
        point_labels=torch.tensor([[1, 0]], dtype=torch.int64),
    )


def load_case(row: dict[str, Any]):
    image_np, image_tensor = load_rgb_image(row["image_path"])
    mask = load_binary_mask(row["mask_path"])
    original_hw = image_np.shape[:2]
    return image_tensor, mask, original_hw, make_box_prompt(row, original_hw), make_point_prompt(row, original_hw)


def select_row(
    rows: list[dict[str, Any]],
    current: dict[str, Any],
    *,
    same_modality: bool | None = None,
    same_anatomy: bool | None = None,
) -> dict[str, Any]:
    candidates = []
    for row in rows:
        if row["sample_id"] == current["sample_id"]:
            continue
        if same_modality is True and row.get("modality") != current.get("modality"):
            continue
        if same_modality is False and row.get("modality") == current.get("modality"):
            continue
        if same_anatomy is True and row.get("anatomy") != current.get("anatomy"):
            continue
        if same_anatomy is False and row.get("anatomy") == current.get("anatomy"):
            continue
        candidates.append(row)
    return random.choice(candidates) if candidates else current


def output_row(control_name: str, row: dict[str, Any], clean_row: dict[str, Any], measurement) -> dict[str, Any]:
    gap = float(row["prompt_routing_gap"])
    return {
        "control_name": control_name,
        "dataset": row["dataset"],
        "modality": row.get("modality", ""),
        "sample_id": row["sample_id"],
        "clean_dataset": clean_row["dataset"],
        "clean_modality": clean_row.get("modality", ""),
        "clean_sample_id": clean_row["sample_id"],
        "anatomy": row.get("anatomy", ""),
        "clean_anatomy": clean_row.get("anatomy", ""),
        "box_dice": row["box_dice"],
        "point_dice": row["point_dice"],
        "prompt_routing_gap": row["prompt_routing_gap"],
        **asdict(measurement.patch_spec),
        "baseline_dice": measurement.baseline_dice,
        "patched_dice": measurement.patched_dice,
        "delta_dice": measurement.delta_dice,
        "rescue_fraction": measurement.delta_dice / gap if gap > 1e-8 else None,
        "destructive_fraction": -measurement.delta_dice / max(float(row["box_dice"]) - float(row["point_dice"]), 1e-8)
        if "point_to_box" in control_name
        else None,
        "baseline_boundary_f1": measurement.baseline_boundary_f1,
        "patched_boundary_f1": measurement.patched_boundary_f1,
        "delta_boundary_f1": measurement.delta_boundary_f1,
        "baseline_fn": measurement.baseline_fn,
        "patched_fn": measurement.patched_fn,
        "baseline_fp": measurement.baseline_fp,
        "patched_fp": measurement.patched_fp,
        "baseline_hd95": measurement.baseline_hd95,
        "patched_hd95": measurement.patched_hd95,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run necessity/specificity controls at the earliest causal bottleneck.")
    parser.add_argument("--checkpoint", default="work_dir/MedSAM/medsam_vit_b.pth")
    parser.add_argument("--counterfactuals", default="runs/prompt_routing_counterfactuals/high_gap_80_10.jsonl")
    parser.add_argument("--output", default="runs/prompt_routing_patching/bottleneck_necessity.jsonl")
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-type", default="vit_b")
    parser.add_argument("--input-mode", choices=["medsam", "sam"], default="medsam")
    args = parser.parse_args()

    random.seed(args.seed)
    datasets = set(args.datasets) if args.datasets else None
    all_rows = load_counterfactuals(Path(args.counterfactuals))
    rows = [row for row in all_rows if datasets is None or row["dataset"] in datasets][: args.limit]
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model = load_medsam(args.checkpoint, model_type=args.model_type, device=args.device)

    def forward_fn(image_tensor: torch.Tensor, prompts: PromptInputs, output_size: tuple[int, int]):
        return forward_medsam(model, image_tensor, prompts, output_size=output_size, input_mode=args.input_mode).logits

    patcher = SegmentationPatcher(model, forward_fn=forward_fn)
    cache: dict[str, tuple[torch.Tensor, torch.Tensor, tuple[int, int], PromptInputs, PromptInputs]] = {}

    def get_case(row: dict[str, Any]):
        key = row["sample_id"]
        if key not in cache:
            image_tensor, mask, original_hw, box_prompt, point_prompt = load_case(row)
            cache[key] = (image_tensor, mask.to(args.device), original_hw, box_prompt, point_prompt)
        return cache[key]

    with output_path.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(rows, start=1):
            image_tensor, target_mask, original_hw, box_prompt, point_prompt = get_case(row)
            same_modality = select_row(all_rows, row, same_modality=True)
            mismatched_modality = select_row(all_rows, row, same_modality=False)
            mismatched_anatomy = select_row(all_rows, row, same_anatomy=False)

            experiments = [
                ("same_image_box_to_point_bottleneck_sufficiency", row, (image_tensor, box_prompt, original_hw), (image_tensor, point_prompt, original_hw)),
                ("same_image_point_to_box_bottleneck_necessity", row, (image_tensor, point_prompt, original_hw), (image_tensor, box_prompt, original_hw)),
            ]
            for control_name, clean_row, clean_args, corrupt_args in experiments:
                measurement = patcher.measure(
                    [BOTTLENECK_SPEC],
                    clean_args=clean_args,
                    corrupt_args=corrupt_args,
                    target_mask=target_mask,
                )[0]
                handle.write(json.dumps(output_row(control_name, row, clean_row, measurement)) + "\n")

            for control_name, clean_row in [
                ("random_same_modality_box_to_point_bottleneck", same_modality),
                ("random_mismatched_modality_box_to_point_bottleneck", mismatched_modality),
                ("random_mismatched_anatomy_box_to_point_bottleneck", mismatched_anatomy),
            ]:
                clean_image, _clean_mask, clean_hw, clean_box_prompt, _clean_point_prompt = get_case(clean_row)
                measurement = patcher.measure(
                    [BOTTLENECK_SPEC],
                    clean_args=(clean_image, clean_box_prompt, clean_hw),
                    corrupt_args=(image_tensor, point_prompt, original_hw),
                    target_mask=target_mask,
                )[0]
                handle.write(json.dumps(output_row(control_name, row, clean_row, measurement)) + "\n")

            handle.flush()
            if index % 10 == 0 or index == len(rows):
                print(f"[bottleneck] completed_cases={index}/{len(rows)}", flush=True)

    print(f"Wrote bottleneck necessity results to {output_path}")


if __name__ == "__main__":
    main()
