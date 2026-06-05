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


SHARED_OUTPUT_TOKENS = [0, 1, 2, 3, 4]


def stage_specs() -> list[tuple[str, PatchSpec]]:
    specs: list[tuple[str, PatchSpec]] = []
    for layer in [0, 1]:
        prefix = f"mask_decoder.transformer.layers.{layer}"
        specs.extend(
            [
                (
                    f"layer{layer}_token_self_attn_out",
                    PatchSpec(f"{prefix}.self_attn", token_dim=1, token_indices=SHARED_OUTPUT_TOKENS),
                ),
                (
                    f"layer{layer}_tokens_after_self_attn_norm",
                    PatchSpec(f"{prefix}.norm1", token_dim=1, token_indices=SHARED_OUTPUT_TOKENS),
                ),
                (
                    f"layer{layer}_token_to_image_attn_out",
                    PatchSpec(f"{prefix}.cross_attn_token_to_image", token_dim=1, token_indices=SHARED_OUTPUT_TOKENS),
                ),
                (
                    f"layer{layer}_tokens_after_token_to_image_norm",
                    PatchSpec(f"{prefix}.norm2", token_dim=1, token_indices=SHARED_OUTPUT_TOKENS),
                ),
                (
                    f"layer{layer}_token_mlp_out",
                    PatchSpec(f"{prefix}.mlp", token_dim=1, token_indices=SHARED_OUTPUT_TOKENS),
                ),
                (
                    f"layer{layer}_tokens_after_mlp_norm",
                    PatchSpec(f"{prefix}.norm3", token_dim=1, token_indices=SHARED_OUTPUT_TOKENS),
                ),
                (
                    f"layer{layer}_image_to_token_attn_out",
                    PatchSpec(f"{prefix}.cross_attn_image_to_token"),
                ),
                (
                    f"layer{layer}_image_after_image_to_token_norm",
                    PatchSpec(f"{prefix}.norm4"),
                ),
                (
                    f"layer{layer}_block_output_tokens",
                    PatchSpec(prefix, output_index=0, token_dim=1, token_indices=SHARED_OUTPUT_TOKENS),
                ),
                (
                    f"layer{layer}_block_output_image_stream",
                    PatchSpec(prefix, output_index=1),
                ),
            ]
        )
    specs.extend(
        [
            (
                "final_token_to_image_attn_out",
                PatchSpec("mask_decoder.transformer.final_attn_token_to_image", token_dim=1, token_indices=SHARED_OUTPUT_TOKENS),
            ),
            (
                "final_tokens_after_norm",
                PatchSpec("mask_decoder.transformer.norm_final_attn", token_dim=1, token_indices=SHARED_OUTPUT_TOKENS),
            ),
            (
                "transformer_output_tokens",
                PatchSpec("mask_decoder.transformer", output_index=0, token_dim=1, token_indices=SHARED_OUTPUT_TOKENS),
            ),
            (
                "transformer_output_image_stream",
                PatchSpec("mask_decoder.transformer", output_index=1),
            ),
            (
                "pre_mask_upsampling_embedding",
                PatchSpec("mask_decoder.output_upscaling"),
            ),
            (
                "mask_decoder_low_res_logits",
                PatchSpec("mask_decoder", output_index=0),
            ),
        ]
    )
    return specs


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


def measurement_to_row(counterfactual: dict[str, Any], stage_name: str, measurement) -> dict[str, Any]:
    spec = asdict(measurement.patch_spec)
    gap = float(counterfactual["prompt_routing_gap"])
    return {
        "dataset": counterfactual["dataset"],
        "modality": counterfactual.get("modality", ""),
        "sample_id": counterfactual["sample_id"],
        "anatomy": counterfactual.get("anatomy", ""),
        "label_id": counterfactual.get("label_id", ""),
        "box_dice": counterfactual["box_dice"],
        "point_dice": counterfactual["point_dice"],
        "prompt_routing_gap": counterfactual["prompt_routing_gap"],
        "patch_name": stage_name,
        **spec,
        "baseline_dice": measurement.baseline_dice,
        "patched_dice": measurement.patched_dice,
        "delta_dice": measurement.delta_dice,
        "rescue_fraction": measurement.delta_dice / gap if gap > 1e-8 else None,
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
    parser = argparse.ArgumentParser(description="Run layer/stage-resolved box-to-point prompt-routing patching.")
    parser.add_argument("--checkpoint", default="work_dir/MedSAM/medsam_vit_b.pth")
    parser.add_argument("--counterfactuals", default="runs/prompt_routing_counterfactuals/high_gap_80_10.jsonl")
    parser.add_argument("--output", default="runs/prompt_routing_patching/stage_sweep.jsonl")
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-type", default="vit_b")
    parser.add_argument("--input-mode", choices=["medsam", "sam"], default="medsam")
    args = parser.parse_args()

    rows = load_counterfactuals(Path(args.counterfactuals), limit=args.limit, datasets=set(args.datasets) if args.datasets else None)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model = load_medsam(args.checkpoint, model_type=args.model_type, device=args.device)

    def forward_fn(image_tensor: torch.Tensor, prompts: PromptInputs, output_size: tuple[int, int]):
        return forward_medsam(model, image_tensor, prompts, output_size=output_size, input_mode=args.input_mode).logits

    patcher = SegmentationPatcher(model, forward_fn=forward_fn)
    specs = stage_specs()
    with output_path.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(rows, start=1):
            image_np, image_tensor = load_rgb_image(row["image_path"])
            target_mask = load_binary_mask(row["mask_path"]).to(args.device)
            original_hw = image_np.shape[:2]
            box_prompt = make_box_prompt(row, original_hw)
            point_prompt = make_point_prompt(row, original_hw)
            for stage_name, spec in specs:
                try:
                    measurement = patcher.measure(
                        [spec],
                        clean_args=(image_tensor, box_prompt, original_hw),
                        corrupt_args=(image_tensor, point_prompt, original_hw),
                        target_mask=target_mask,
                    )[0]
                    handle.write(json.dumps(measurement_to_row(row, stage_name, measurement)) + "\n")
                except Exception as exc:
                    handle.write(
                        json.dumps(
                            {
                                "dataset": row["dataset"],
                                "modality": row.get("modality", ""),
                                "sample_id": row["sample_id"],
                                "patch_name": stage_name,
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
            if index % 10 == 0 or index == len(rows):
                print(f"[stage-sweep] completed_cases={index}/{len(rows)}", flush=True)

    print(f"Wrote stage sweep results to {output_path}")


if __name__ == "__main__":
    main()
