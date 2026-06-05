#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, List

import torch

from medsam_mica.config import PatchSpec
from medsam_mica.medsam import PromptInputs, forward_medsam, load_medsam, scale_box_to_1024, scale_points_to_1024
from medsam_mica.patching import SegmentationPatcher
from scripts.run_stage1_medsam_eval import load_binary_mask, load_rgb_image


DEFAULT_PATCH_SPECS = [
    # Prompt encoder output 1 is the dense prompt embedding. Output 0 is sparse prompt
    # tokens and has different lengths for boxes vs points, so we avoid direct patching.
    PatchSpec(module_name="prompt_encoder", output_index=1),
    # SAM mask decoder transformer returns (queries, keys). Query token layout is:
    # IoU token at 0, mask tokens at 1:5, then sparse prompt tokens. Box and point
    # runs differ only in the sparse-prompt tail length, so shared-token patching is
    # the clean same-image intervention.
    PatchSpec(module_name="mask_decoder.transformer.layers.0", output_index=0, token_dim=1, token_indices=[0]),
    PatchSpec(module_name="mask_decoder.transformer.layers.0", output_index=0, token_dim=1, token_indices=[1, 2, 3, 4]),
    PatchSpec(module_name="mask_decoder.transformer.layers.0", output_index=0, token_dim=1, token_indices=[0, 1, 2, 3, 4]),
    PatchSpec(module_name="mask_decoder.transformer.layers.0", output_index=1),
    PatchSpec(module_name="mask_decoder.transformer.layers.1", output_index=0, token_dim=1, token_indices=[0]),
    PatchSpec(module_name="mask_decoder.transformer.layers.1", output_index=0, token_dim=1, token_indices=[1, 2, 3, 4]),
    PatchSpec(module_name="mask_decoder.transformer.layers.1", output_index=0, token_dim=1, token_indices=[0, 1, 2, 3, 4]),
    PatchSpec(module_name="mask_decoder.transformer.layers.1", output_index=1),
    PatchSpec(module_name="mask_decoder.transformer", output_index=0, token_dim=1, token_indices=[0]),
    PatchSpec(module_name="mask_decoder.transformer", output_index=0, token_dim=1, token_indices=[1, 2, 3, 4]),
    PatchSpec(module_name="mask_decoder.transformer", output_index=0, token_dim=1, token_indices=[0, 1, 2, 3, 4]),
    PatchSpec(module_name="mask_decoder.transformer", output_index=1),
]


def patch_spec_name(spec: PatchSpec) -> str:
    target = f"{spec.module_name}|out{spec.output_index}"
    if spec.output_index == 0 and spec.token_indices is not None:
        tokens = list(spec.token_indices)
        if tokens == [0]:
            return f"{target}|iou_token"
        if tokens == [1, 2, 3, 4]:
            return f"{target}|mask_tokens"
        if tokens == [0, 1, 2, 3, 4]:
            return f"{target}|iou_plus_mask_tokens"
        return f"{target}|tokens_{'-'.join(str(token) for token in tokens)}"
    if spec.output_index == 1 and spec.module_name.startswith("mask_decoder.transformer"):
        return f"{target}|decoder_image_stream"
    if spec.module_name == "prompt_encoder" and spec.output_index == 1:
        return f"{target}|dense_prompt_embedding"
    return target


def load_counterfactuals(path: Path, limit: int | None = None, datasets: set[str] | None = None) -> List[dict]:
    rows: List[dict] = []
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


def make_box_prompt(row: dict, original_hw: tuple[int, int]) -> PromptInputs:
    return PromptInputs(boxes=scale_box_to_1024(row["box_xyxy"], original_hw))


def make_point_prompt(row: dict, original_hw: tuple[int, int]) -> PromptInputs:
    pos = scale_points_to_1024([row["point_xy"]], original_hw)
    neg = scale_points_to_1024([row["negative_point_xy"]], original_hw)
    return PromptInputs(
        point_coords=torch.cat([pos, neg], dim=1),
        point_labels=torch.tensor([[1, 0]], dtype=torch.int64),
    )


def measurement_to_row(counterfactual: dict, measurement) -> dict:
    spec = asdict(measurement.patch_spec)
    gap = float(counterfactual["prompt_routing_gap"])
    rescue_fraction = measurement.delta_dice / gap if gap > 1e-8 else None
    return {
        "dataset": counterfactual["dataset"],
        "modality": counterfactual.get("modality", ""),
        "sample_id": counterfactual["sample_id"],
        "anatomy": counterfactual.get("anatomy", ""),
        "label_id": counterfactual.get("label_id", ""),
        "box_dice": counterfactual["box_dice"],
        "point_dice": counterfactual["point_dice"],
        "prompt_routing_gap": counterfactual["prompt_routing_gap"],
        "patch_name": patch_spec_name(measurement.patch_spec),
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
    parser = argparse.ArgumentParser(description="Run same-image box-to-point prompt-routing activation patching.")
    parser.add_argument("--checkpoint", default="work_dir/MedSAM/medsam_vit_b.pth")
    parser.add_argument("--counterfactuals", default="runs/prompt_routing_counterfactuals/high_gap_80_10.jsonl")
    parser.add_argument("--output", default="runs/prompt_routing_patching/coarse_patch_results.jsonl")
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-type", default="vit_b")
    args = parser.parse_args()

    datasets = set(args.datasets) if args.datasets else None
    counterfactuals = load_counterfactuals(Path(args.counterfactuals), limit=args.limit, datasets=datasets)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = load_medsam(args.checkpoint, model_type=args.model_type, device=args.device)

    def forward_fn(image_tensor: torch.Tensor, prompts: PromptInputs, output_size: tuple[int, int]):
        return forward_medsam(model, image_tensor, prompts, output_size=output_size).logits

    patcher = SegmentationPatcher(model, forward_fn=forward_fn)
    with output_path.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(counterfactuals, start=1):
            image_np, image_tensor = load_rgb_image(row["image_path"])
            target_mask = load_binary_mask(row["mask_path"]).to(args.device)
            original_hw = image_np.shape[:2]
            box_prompt = make_box_prompt(row, original_hw)
            point_prompt = make_point_prompt(row, original_hw)
            for spec in DEFAULT_PATCH_SPECS:
                try:
                    measurements = patcher.measure(
                        [spec],
                        clean_args=(image_tensor, box_prompt, original_hw),
                        corrupt_args=(image_tensor, point_prompt, original_hw),
                        target_mask=target_mask,
                    )
                    handle.write(json.dumps(measurement_to_row(row, measurements[0])) + "\n")
                except Exception as exc:
                    handle.write(
                        json.dumps(
                            {
                                "dataset": row["dataset"],
                                "modality": row.get("modality", ""),
                                "sample_id": row["sample_id"],
                                "patch_name": patch_spec_name(spec),
                                "module_name": spec.module_name,
                                "output_index": spec.output_index,
                                "token_dim": spec.token_dim,
                                "token_indices": list(spec.token_indices) if spec.token_indices is not None else None,
                                "error": repr(exc),
                            }
                        )
                        + "\n"
                    )
                handle.flush()
            if index % 10 == 0 or index == len(counterfactuals):
                print(f"[patch] completed_cases={index}/{len(counterfactuals)}", flush=True)

    print(f"Wrote patching results to {output_path}")


if __name__ == "__main__":
    main()
