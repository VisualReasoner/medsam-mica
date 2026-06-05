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
from medsam_mica.patching import SegmentationPatcher, _extract_tensor, _patched_tensor, _replace_tensor
from scripts.run_stage1_medsam_eval import load_binary_mask, load_rgb_image


IMAGE_STREAM_SPECS = {
    "decoder_layer1_image_stream": PatchSpec(module_name="mask_decoder.transformer.layers.1", output_index=1),
    "decoder_final_image_stream": PatchSpec(module_name="mask_decoder.transformer", output_index=1),
}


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


def pick_rows(rows: list[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    return rows if limit is None else rows[:limit]


def make_box_prompt(row: dict[str, Any], original_hw: tuple[int, int], box_xyxy: list[float] | None = None) -> PromptInputs:
    return PromptInputs(boxes=scale_box_to_1024(box_xyxy or row["box_xyxy"], original_hw))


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
    return image_tensor, mask, original_hw


def clamp_box(box: list[float], original_hw: tuple[int, int]) -> list[float]:
    h, w = original_hw
    x0, y0, x1, y1 = box
    x0 = max(0.0, min(float(w - 2), x0))
    y0 = max(0.0, min(float(h - 2), y0))
    x1 = max(x0 + 1.0, min(float(w - 1), x1))
    y1 = max(y0 + 1.0, min(float(h - 1), y1))
    return [x0, y0, x1, y1]


def shifted_box(row: dict[str, Any], original_hw: tuple[int, int], *, scale: float = 1.25) -> list[float]:
    h, w = original_hw
    x0, y0, x1, y1 = [float(v) for v in row["box_xyxy"]]
    bw = max(1.0, x1 - x0)
    bh = max(1.0, y1 - y0)
    candidates = [
        [x0 + scale * bw, y0, x1 + scale * bw, y1],
        [x0 - scale * bw, y0, x1 - scale * bw, y1],
        [x0, y0 + scale * bh, x1, y1 + scale * bh],
        [x0, y0 - scale * bh, x1, y1 - scale * bh],
    ]
    target_center = torch.tensor([(x0 + x1) / 2.0, (y0 + y1) / 2.0])
    scored: list[tuple[float, list[float]]] = []
    for candidate in candidates:
        clamped = clamp_box(candidate, original_hw)
        cx = (clamped[0] + clamped[2]) / 2.0
        cy = (clamped[1] + clamped[3]) / 2.0
        dist = torch.linalg.vector_norm(torch.tensor([cx, cy]) - target_center).item()
        area_ratio = ((clamped[2] - clamped[0]) * (clamped[3] - clamped[1])) / (bw * bh)
        scored.append((dist * min(area_ratio, 1.0), clamped))
    return max(scored, key=lambda item: item[0])[1]


def far_box(row: dict[str, Any], original_hw: tuple[int, int]) -> list[float]:
    h, w = original_hw
    x0, y0, x1, y1 = [float(v) for v in row["box_xyxy"]]
    bw = max(1.0, x1 - x0)
    bh = max(1.0, y1 - y0)
    candidates = [
        [0.0, 0.0, bw, bh],
        [w - bw - 1.0, 0.0, w - 1.0, bh],
        [0.0, h - bh - 1.0, bw, h - 1.0],
        [w - bw - 1.0, h - bh - 1.0, w - 1.0, h - 1.0],
    ]
    target_center = torch.tensor([(x0 + x1) / 2.0, (y0 + y1) / 2.0])
    return max(
        (clamp_box(candidate, original_hw) for candidate in candidates),
        key=lambda box: torch.linalg.vector_norm(torch.tensor([(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0]) - target_center).item(),
    )


def rectangle_mask(box: list[float], original_hw: tuple[int, int], device: torch.device) -> torch.Tensor:
    h, w = original_hw
    x0, y0, x1, y1 = [int(round(v)) for v in clamp_box(box, original_hw)]
    mask = torch.zeros((1, 1, h, w), dtype=torch.float32, device=device)
    mask[..., y0 : y1 + 1, x0 : x1 + 1] = 1.0
    return mask


def select_random_row(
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
    if not candidates:
        return current
    return random.choice(candidates)


def output_tensor(output, output_index: int | None):
    if output_index is None:
        return output
    return output[output_index]


def replace_output_tensor(output, output_index: int | None, patched_tensor: torch.Tensor):
    if output_index is None:
        return patched_tensor
    items = list(output)
    items[output_index] = patched_tensor
    return tuple(items)


def measure_zero_stream(
    model: torch.nn.Module,
    forward_fn,
    spec: PatchSpec,
    corrupt_args,
    target_mask: torch.Tensor,
) -> tuple[float, float, float]:
    module = dict(model.named_modules())[spec.module_name]
    baseline_logits = forward_fn(*corrupt_args)
    baseline = dice_score(baseline_logits, target_mask, from_logits=True)

    def hook(_module, _inputs, output):
        tensor = output_tensor(output, spec.output_index)
        return replace_output_tensor(output, spec.output_index, torch.zeros_like(tensor))

    handle = module.register_forward_hook(hook)
    try:
        patched_logits = forward_fn(*corrupt_args)
    finally:
        handle.remove()
    patched = dice_score(patched_logits, target_mask, from_logits=True)
    return baseline, patched, patched - baseline


def patched_logits(
    model: torch.nn.Module,
    patcher: SegmentationPatcher,
    spec: PatchSpec,
    clean_args,
    corrupt_args,
) -> torch.Tensor:
    _, clean_cache = patcher.capture([spec.module_name], *clean_args)
    clean_output = clean_cache[spec.module_name]
    module = dict(model.named_modules())[spec.module_name]

    def hook(_module, _inputs, output):
        base_tensor = _extract_tensor(output, spec.output_index)
        clean_tensor = _extract_tensor(clean_output, spec.output_index)
        patched = _patched_tensor(base_tensor, clean_tensor.to(base_tensor.device), spec)
        return _replace_tensor(output, spec.output_index, patched)

    handle = module.register_forward_hook(hook)
    try:
        return patcher.forward_fn(*corrupt_args)
    finally:
        handle.remove()


def base_row(control_name: str, row: dict[str, Any], clean_row: dict[str, Any], spec: PatchSpec) -> dict[str, Any]:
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
        "label_id": row.get("label_id", ""),
        "box_dice": row["box_dice"],
        "point_dice": row["point_dice"],
        "prompt_routing_gap": row["prompt_routing_gap"],
        **asdict(spec),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run specificity controls for decoder image-stream routing.")
    parser.add_argument("--checkpoint", default="work_dir/MedSAM/medsam_vit_b.pth")
    parser.add_argument("--counterfactuals", default="runs/prompt_routing_counterfactuals/high_gap_80_10.jsonl")
    parser.add_argument("--output", default="runs/prompt_routing_patching/specificity_controls.jsonl")
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-type", default="vit_b")
    args = parser.parse_args()

    random.seed(args.seed)
    device = torch.device(args.device)
    all_rows = load_counterfactuals(Path(args.counterfactuals))
    datasets = set(args.datasets) if args.datasets else None
    rows = pick_rows([row for row in all_rows if datasets is None or row["dataset"] in datasets], args.limit)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model = load_medsam(args.checkpoint, model_type=args.model_type, device=args.device)

    def forward_fn(image_tensor: torch.Tensor, prompts: PromptInputs, output_size: tuple[int, int]):
        return forward_medsam(model, image_tensor, prompts, output_size=output_size).logits

    patcher = SegmentationPatcher(model, forward_fn=forward_fn)
    cache: dict[str, tuple[torch.Tensor, torch.Tensor, tuple[int, int]]] = {}

    def get_case(row: dict[str, Any]):
        key = row["sample_id"]
        if key not in cache:
            image_tensor, mask, original_hw = load_case(row)
            cache[key] = (image_tensor, mask.to(device), original_hw)
        return cache[key]

    with output_path.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(rows, start=1):
            image_tensor, target_mask, original_hw = get_case(row)
            point_prompt = make_point_prompt(row, original_hw)
            correct_box_prompt = make_box_prompt(row, original_hw)
            shifted = shifted_box(row, original_hw)
            far = far_box(row, original_hw)
            shifted_box_prompt = make_box_prompt(row, original_hw, shifted)
            far_box_prompt = make_box_prompt(row, original_hw, far)
            shifted_mask = rectangle_mask(shifted, original_hw, device)
            far_mask = rectangle_mask(far, original_hw, device)

            same_modality = select_random_row(all_rows, row, same_modality=True)
            mismatched_modality = select_random_row(all_rows, row, same_modality=False)
            mismatched_anatomy = select_random_row(all_rows, row, same_anatomy=False)

            clean_variants = [
                ("same_image_correct_box", row, image_tensor, original_hw, correct_box_prompt, None),
                ("same_image_shifted_box", row, image_tensor, original_hw, shifted_box_prompt, shifted_mask),
                ("same_image_far_box", row, image_tensor, original_hw, far_box_prompt, far_mask),
            ]
            for name, clean_row, clean_image, clean_hw, clean_prompt, wrong_region_mask in clean_variants:
                for spec_name, spec in IMAGE_STREAM_SPECS.items():
                    measurement = patcher.measure(
                        [spec],
                        clean_args=(clean_image, clean_prompt, clean_hw),
                        corrupt_args=(image_tensor, point_prompt, original_hw),
                        target_mask=target_mask,
                    )[0]
                    row_out = base_row(f"{name}_{spec_name}", row, clean_row, spec)
                    row_out.update(
                        {
                            "baseline_dice": measurement.baseline_dice,
                            "patched_dice": measurement.patched_dice,
                            "delta_dice": measurement.delta_dice,
                            "rescue_fraction": measurement.delta_dice / float(row["prompt_routing_gap"]),
                            "wrong_box_xyxy": shifted if "shifted" in name else far if "far" in name else None,
                            "wrong_region_dice": None,
                        }
                    )
                    if wrong_region_mask is not None:
                        logits = patched_logits(
                            model,
                            patcher,
                            spec,
                            (clean_image, clean_prompt, clean_hw),
                            (image_tensor, point_prompt, original_hw),
                        )
                        row_out["wrong_region_dice"] = dice_score(logits, wrong_region_mask, from_logits=True)
                    handle.write(json.dumps(row_out) + "\n")

            random_variants = [
                ("random_same_modality_box", same_modality),
                ("random_mismatched_modality_box", mismatched_modality),
                ("random_mismatched_anatomy_box", mismatched_anatomy),
            ]
            for name, clean_row in random_variants:
                clean_image, _clean_mask, clean_hw = get_case(clean_row)
                clean_prompt = make_box_prompt(clean_row, clean_hw)
                for spec_name, spec in IMAGE_STREAM_SPECS.items():
                    measurement = patcher.measure(
                        [spec],
                        clean_args=(clean_image, clean_prompt, clean_hw),
                        corrupt_args=(image_tensor, point_prompt, original_hw),
                        target_mask=target_mask,
                    )[0]
                    row_out = base_row(f"{name}_{spec_name}", row, clean_row, spec)
                    row_out.update(
                        {
                            "baseline_dice": measurement.baseline_dice,
                            "patched_dice": measurement.patched_dice,
                            "delta_dice": measurement.delta_dice,
                            "rescue_fraction": measurement.delta_dice / float(row["prompt_routing_gap"]),
                            "wrong_box_xyxy": None,
                            "wrong_region_dice": None,
                        }
                    )
                    handle.write(json.dumps(row_out) + "\n")

            for spec_name, spec in IMAGE_STREAM_SPECS.items():
                baseline, patched, delta = measure_zero_stream(
                    model,
                    forward_fn,
                    spec,
                    (image_tensor, point_prompt, original_hw),
                    target_mask,
                )
                row_out = base_row(f"zero_stream_{spec_name}", row, row, spec)
                row_out.update(
                    {
                        "baseline_dice": baseline,
                        "patched_dice": patched,
                        "delta_dice": delta,
                        "rescue_fraction": delta / float(row["prompt_routing_gap"]),
                        "wrong_box_xyxy": None,
                        "wrong_region_dice": None,
                    }
                )
                handle.write(json.dumps(row_out) + "\n")

            handle.flush()
            if index % 10 == 0 or index == len(rows):
                print(f"[specificity] completed_cases={index}/{len(rows)}", flush=True)

    print(f"Wrote specificity control results to {output_path}")


if __name__ == "__main__":
    main()
