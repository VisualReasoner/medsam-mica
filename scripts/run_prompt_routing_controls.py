#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from medsam_mica.config import PatchSpec
from medsam_mica.medsam import PromptInputs, forward_medsam, load_medsam, scale_box_to_1024, scale_points_to_1024
from medsam_mica.patching import SegmentationPatcher
from scripts.run_stage1_medsam_eval import load_binary_mask, load_rgb_image


CONTROL_SPECS = {
    "image_encoder_noop": PatchSpec(module_name="image_encoder"),
    "decoder_layer1_image_stream": PatchSpec(module_name="mask_decoder.transformer.layers.1", output_index=1),
    "decoder_final_image_stream": PatchSpec(module_name="mask_decoder.transformer", output_index=1),
}


def load_counterfactuals(path: Path, limit: int | None = None, datasets: set[str] | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if datasets is not None and row["dataset"] not in datasets:
                continue
            rows.append(row)
            if limit is not None and len(rows) >= limit:
                break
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


def control_row(control_name: str, corrupt_row: dict[str, Any], clean_row: dict[str, Any], measurement) -> dict[str, Any]:
    spec = asdict(measurement.patch_spec)
    gap = float(corrupt_row["prompt_routing_gap"])
    rescue_fraction = measurement.delta_dice / gap if gap > 1e-8 else None
    return {
        "control_name": control_name,
        "dataset": corrupt_row["dataset"],
        "modality": corrupt_row.get("modality", ""),
        "sample_id": corrupt_row["sample_id"],
        "clean_sample_id": clean_row["sample_id"],
        "anatomy": corrupt_row.get("anatomy", ""),
        "label_id": corrupt_row.get("label_id", ""),
        "box_dice": corrupt_row["box_dice"],
        "point_dice": corrupt_row["point_dice"],
        "prompt_routing_gap": corrupt_row["prompt_routing_gap"],
        **spec,
        "baseline_dice": measurement.baseline_dice,
        "patched_dice": measurement.patched_dice,
        "delta_dice": measurement.delta_dice,
        "rescue_fraction": rescue_fraction,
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
    parser = argparse.ArgumentParser(description="Run prompt-routing causal controls.")
    parser.add_argument("--checkpoint", default="work_dir/MedSAM/medsam_vit_b.pth")
    parser.add_argument("--counterfactuals", default="runs/prompt_routing_counterfactuals/high_gap_80_10.jsonl")
    parser.add_argument("--output", default="runs/prompt_routing_patching/control_results.jsonl")
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-type", default="vit_b")
    args = parser.parse_args()

    datasets = set(args.datasets) if args.datasets else None
    rows = load_counterfactuals(Path(args.counterfactuals), limit=args.limit, datasets=datasets)
    if len(rows) < 2:
        raise ValueError("At least two rows are needed for random-image controls.")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model = load_medsam(args.checkpoint, model_type=args.model_type, device=args.device)

    def forward_fn(image_tensor: torch.Tensor, prompts: PromptInputs, output_size: tuple[int, int]):
        return forward_medsam(model, image_tensor, prompts, output_size=output_size).logits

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
            random_clean_row = rows[index % len(rows)]
            random_image, _random_mask, random_hw, random_box_prompt, _random_point_prompt = get_case(random_clean_row)

            experiments = [
                (
                    "same_image_image_encoder_box_to_point",
                    row,
                    CONTROL_SPECS["image_encoder_noop"],
                    (image_tensor, box_prompt, original_hw),
                    (image_tensor, point_prompt, original_hw),
                ),
                (
                    "same_image_decoder_layer1_box_to_point",
                    row,
                    CONTROL_SPECS["decoder_layer1_image_stream"],
                    (image_tensor, box_prompt, original_hw),
                    (image_tensor, point_prompt, original_hw),
                ),
                (
                    "same_image_decoder_final_box_to_point",
                    row,
                    CONTROL_SPECS["decoder_final_image_stream"],
                    (image_tensor, box_prompt, original_hw),
                    (image_tensor, point_prompt, original_hw),
                ),
                (
                    "destructive_decoder_layer1_point_to_box",
                    row,
                    CONTROL_SPECS["decoder_layer1_image_stream"],
                    (image_tensor, point_prompt, original_hw),
                    (image_tensor, box_prompt, original_hw),
                ),
                (
                    "destructive_decoder_final_point_to_box",
                    row,
                    CONTROL_SPECS["decoder_final_image_stream"],
                    (image_tensor, point_prompt, original_hw),
                    (image_tensor, box_prompt, original_hw),
                ),
                (
                    "random_image_decoder_layer1_box_to_point",
                    random_clean_row,
                    CONTROL_SPECS["decoder_layer1_image_stream"],
                    (random_image, random_box_prompt, random_hw),
                    (image_tensor, point_prompt, original_hw),
                ),
                (
                    "random_image_decoder_final_box_to_point",
                    random_clean_row,
                    CONTROL_SPECS["decoder_final_image_stream"],
                    (random_image, random_box_prompt, random_hw),
                    (image_tensor, point_prompt, original_hw),
                ),
            ]

            for control_name, clean_row, spec, clean_args, corrupt_args in experiments:
                try:
                    measurement = patcher.measure(
                        [spec],
                        clean_args=clean_args,
                        corrupt_args=corrupt_args,
                        target_mask=target_mask,
                    )[0]
                    handle.write(json.dumps(control_row(control_name, row, clean_row, measurement)) + "\n")
                except Exception as exc:
                    handle.write(
                        json.dumps(
                            {
                                "control_name": control_name,
                                "dataset": row["dataset"],
                                "modality": row.get("modality", ""),
                                "sample_id": row["sample_id"],
                                "clean_sample_id": clean_row["sample_id"],
                                "module_name": spec.module_name,
                                "output_index": spec.output_index,
                                "error": repr(exc),
                            }
                        )
                        + "\n"
                    )
                handle.flush()

            if index % 10 == 0 or index == len(rows):
                print(f"[controls] completed_cases={index}/{len(rows)}", flush=True)

    print(f"Wrote control results to {output_path}")


if __name__ == "__main__":
    main()
