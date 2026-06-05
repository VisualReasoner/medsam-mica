#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from medsam_mica.config import PatchSpec
from medsam_mica.instrumentation import ActivationRecorder
from medsam_mica.medsam import PromptInputs, forward_medsam, load_medsam, scale_box_to_1024, scale_points_to_1024
from medsam_mica.metrics import boundary_f1_score, dice_score, false_negative_rate, false_positive_rate, hausdorff95
from medsam_mica.patching import _extract_tensor, _patched_tensor, _replace_tensor
from scripts.run_stage1_medsam_eval import load_binary_mask, load_rgb_image


SPEC_SETS: dict[str, list[tuple[str, PatchSpec]]] = {
    "kstar_only": [
        ("kstar", PatchSpec("mask_decoder.transformer.layers.0.cross_attn_image_to_token")),
    ],
    "kstar_plus_layer1_image": [
        ("kstar", PatchSpec("mask_decoder.transformer.layers.0.cross_attn_image_to_token")),
        ("layer1_image", PatchSpec("mask_decoder.transformer.layers.1", output_index=1)),
    ],
    "layer1_image_only": [
        ("layer1_image", PatchSpec("mask_decoder.transformer.layers.1", output_index=1)),
    ],
    "kstar_plus_transformer_image": [
        ("kstar", PatchSpec("mask_decoder.transformer.layers.0.cross_attn_image_to_token")),
        ("transformer_image", PatchSpec("mask_decoder.transformer", output_index=1)),
    ],
    "transformer_image_only": [
        ("transformer_image", PatchSpec("mask_decoder.transformer", output_index=1)),
    ],
    "kstar_plus_premask": [
        ("kstar", PatchSpec("mask_decoder.transformer.layers.0.cross_attn_image_to_token")),
        ("premask", PatchSpec("mask_decoder.output_upscaling")),
    ],
    "premask_only": [
        ("premask", PatchSpec("mask_decoder.output_upscaling")),
    ],
    "downstream_image_path_only": [
        ("layer1_image", PatchSpec("mask_decoder.transformer.layers.1", output_index=1)),
        ("transformer_image", PatchSpec("mask_decoder.transformer", output_index=1)),
        ("premask", PatchSpec("mask_decoder.output_upscaling")),
    ],
    "image_path_joint": [
        ("kstar", PatchSpec("mask_decoder.transformer.layers.0.cross_attn_image_to_token")),
        ("layer1_image", PatchSpec("mask_decoder.transformer.layers.1", output_index=1)),
        ("transformer_image", PatchSpec("mask_decoder.transformer", output_index=1)),
        ("premask", PatchSpec("mask_decoder.output_upscaling")),
    ],
}


def load_counterfactuals(path: Path, limit: int | None, datasets: set[str] | None) -> list[dict[str, Any]]:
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
    return PromptInputs(point_coords=torch.cat([pos, neg], dim=1), point_labels=torch.tensor([[1, 0]], dtype=torch.int64))


def metric_bundle(logits: torch.Tensor, target_mask: torch.Tensor) -> dict[str, float | None]:
    return {
        "dice": dice_score(logits, target_mask, from_logits=True),
        "boundary_f1": boundary_f1_score(logits, target_mask, from_logits=True),
        "fn": false_negative_rate(logits, target_mask, from_logits=True),
        "fp": false_positive_rate(logits, target_mask, from_logits=True),
        "hd95": hausdorff95(logits, target_mask, from_logits=True),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Joint reverse corruption at k* and downstream image-stream sites.")
    parser.add_argument("--checkpoint", default="work_dir/MedSAM/medsam_vit_b.pth")
    parser.add_argument("--counterfactuals", default="runs/prompt_routing_counterfactuals/high_gap_80_10.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-type", default="vit_b")
    parser.add_argument("--input-mode", choices=["medsam", "sam"], default="medsam")
    args = parser.parse_args()

    rows = load_counterfactuals(Path(args.counterfactuals), args.limit, set(args.datasets) if args.datasets else None)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model = load_medsam(args.checkpoint, model_type=args.model_type, device=args.device)

    def forward_fn(image_tensor: torch.Tensor, prompts: PromptInputs, output_size: tuple[int, int]):
        return forward_medsam(model, image_tensor, prompts, output_size=output_size, input_mode=args.input_mode).logits

    module_map = dict(model.named_modules())
    with output_path.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(rows, start=1):
            image_np, image_tensor = load_rgb_image(row["image_path"])
            target_mask = load_binary_mask(row["mask_path"]).to(args.device)
            original_hw = image_np.shape[:2]
            box_prompt = make_box_prompt(row, original_hw)
            point_prompt = make_point_prompt(row, original_hw)
            box_logits = forward_fn(image_tensor, box_prompt, original_hw)
            point_logits = forward_fn(image_tensor, point_prompt, original_hw)
            box_metrics = metric_bundle(box_logits, target_mask)
            point_metrics = metric_bundle(point_logits, target_mask)
            gap = max(float(box_metrics["dice"]) - float(point_metrics["dice"]), 1e-8)

            for set_name, named_specs in SPEC_SETS.items():
                specs = [spec for _name, spec in named_specs]
                module_names = list(dict.fromkeys(spec.module_name for spec in specs))
                with ActivationRecorder(model, module_names) as recorder:
                    forward_fn(image_tensor, point_prompt, original_hw)
                clean_cache = recorder.cache
                handles = []

                def make_hook(spec: PatchSpec):
                    clean_output = clean_cache[spec.module_name]

                    def hook(_module, _inputs, output):
                        base_tensor = _extract_tensor(output, spec.output_index)
                        clean_tensor = _extract_tensor(clean_output, spec.output_index)
                        patched = _patched_tensor(base_tensor, clean_tensor.to(base_tensor.device), spec)
                        return _replace_tensor(output, spec.output_index, patched)

                    return hook

                try:
                    for spec in specs:
                        handles.append(module_map[spec.module_name].register_forward_hook(make_hook(spec)))
                    patched_logits = forward_fn(image_tensor, box_prompt, original_hw)
                finally:
                    for handle_hook in handles:
                        handle_hook.remove()

                patched_metrics = metric_bundle(patched_logits, target_mask)
                delta = float(patched_metrics["dice"]) - float(box_metrics["dice"])
                record = {
                    "dataset": row["dataset"],
                    "modality": row.get("modality", ""),
                    "sample_id": row["sample_id"],
                    "control_name": set_name,
                    "patched_sites": "+".join(name for name, _spec in named_specs),
                    "box_dice": box_metrics["dice"],
                    "point_dice": point_metrics["dice"],
                    "patched_dice": patched_metrics["dice"],
                    "dice_change": delta,
                    "destructive_fraction": -delta / gap,
                    "box_boundary_f1": box_metrics["boundary_f1"],
                    "patched_boundary_f1": patched_metrics["boundary_f1"],
                    "box_fn": box_metrics["fn"],
                    "patched_fn": patched_metrics["fn"],
                    "box_fp": box_metrics["fp"],
                    "patched_fp": patched_metrics["fp"],
                    "box_hd95": box_metrics["hd95"],
                    "patched_hd95": patched_metrics["hd95"],
                    "specs": [asdict(spec) for spec in specs],
                }
                handle.write(json.dumps(record) + "\n")
                handle.flush()
            if index % 10 == 0 or index == len(rows):
                print(f"[multisite-reverse] completed_cases={index}/{len(rows)}", flush=True)
    print(f"Wrote multi-site reverse corruption results to {output_path}")


if __name__ == "__main__":
    main()
