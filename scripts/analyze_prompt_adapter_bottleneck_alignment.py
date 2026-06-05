#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from medsam_mica.medsam import PromptInputs, forward_medsam, load_medsam, scale_box_to_1024, scale_points_to_1024
from medsam_mica.metrics import dice_score
from medsam_mica.repair import CausalRoutingAdapter
from scripts.train_prompt_routing_adapter import (
    BOTTLENECK_MODULE,
    VARIANT_TO_MODULE,
    VARIANT_TO_OUTPUT_INDEX,
    _replace_output,
    _select_output,
    split_rows,
)
from scripts.run_stage1_medsam_eval import load_binary_mask, load_rgb_image


def load_rows(path: Path, *, limit: int | None, seed: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    rng = random.Random(seed)
    rng.shuffle(rows)
    if limit is not None:
        rows = rows[:limit]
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


def load_adapter(checkpoint_path: Path, device: torch.device) -> tuple[CausalRoutingAdapter, str, int | None, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    args = checkpoint.get("args", {})
    variant = checkpoint["variant"]
    module_name = checkpoint.get("module_name", VARIANT_TO_MODULE[variant])
    output_index = VARIANT_TO_OUTPUT_INDEX.get(variant)
    rank = int(args.get("rank", 16))
    adapter = CausalRoutingAdapter(hidden_dim=256, rank=rank, dropout=0.0).to(device)
    adapter.load_state_dict(checkpoint["adapter_state_dict"])
    adapter.eval()
    return adapter, module_name, output_index, args


def forward_and_capture(
    model: torch.nn.Module,
    forward_fn,
    image_tensor: torch.Tensor,
    prompt: PromptInputs,
    original_hw: tuple[int, int],
    *,
    adapter: CausalRoutingAdapter | None = None,
    adapter_module_name: str | None = None,
    adapter_output_index: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    cache: dict[str, torch.Tensor] = {}
    modules = dict(model.named_modules())
    bottleneck_module = modules[BOTTLENECK_MODULE]

    def bottleneck_hook(_module, _inputs, output):
        cache["bottleneck"] = output.detach()

    handles = [bottleneck_module.register_forward_hook(bottleneck_hook)]
    if adapter is not None:
        if adapter_module_name is None:
            raise ValueError("adapter_module_name is required when adapter is provided")
        adapter_module = modules[adapter_module_name]

        def adapter_hook(_module, _inputs, output):
            selected = _select_output(output, adapter_output_index)
            adapted = adapter(selected)
            return _replace_output(output, adapter_output_index, adapted)

        handles.append(adapter_module.register_forward_hook(adapter_hook))
    try:
        logits = forward_fn(image_tensor, prompt, original_hw)
    finally:
        for handle in reversed(handles):
            handle.remove()
    return logits, cache["bottleneck"]


def cosine_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((1.0 - F.cosine_similarity(a.flatten(1), b.flatten(1), dim=1)).mean().item())


def relative_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    num = torch.linalg.vector_norm((a - b).flatten(1), dim=1)
    denom = torch.linalg.vector_norm(b.flatten(1), dim=1).clamp_min(1e-8)
    return float((num / denom).mean().item())


def main() -> None:
    parser = argparse.ArgumentParser(description="Test whether a prompt-side adapter repairs the causal bottleneck state.")
    parser.add_argument("--checkpoint", default="work_dir/MedSAM/medsam_vit_b.pth")
    parser.add_argument("--adapter-checkpoint", required=True)
    parser.add_argument("--counterfactuals", default="runs/prompt_routing_counterfactuals/high_gap_70_20.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--train-fraction", type=float, default=0.7)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-type", default="vit_b")
    parser.add_argument("--input-mode", choices=["medsam", "sam"], default="medsam")
    args = parser.parse_args()

    device = torch.device(args.device)
    rows = load_rows(Path(args.counterfactuals), limit=args.limit, seed=args.seed)
    _train_rows, _val_rows, test_rows = split_rows(rows, args.train_fraction, args.val_fraction)

    model = load_medsam(args.checkpoint, model_type=args.model_type, device=device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    adapter, adapter_module_name, adapter_output_index, adapter_args = load_adapter(Path(args.adapter_checkpoint), device)

    def forward_fn(image_tensor: torch.Tensor, prompts: PromptInputs, output_size: tuple[int, int]):
        return forward_medsam(model, image_tensor, prompts, output_size=output_size, input_mode=args.input_mode).logits

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle, torch.inference_mode():
        for row in test_rows:
            image_np, image_tensor = load_rgb_image(row["image_path"])
            target_mask = load_binary_mask(row["mask_path"]).to(device)
            original_hw = image_np.shape[:2]
            box_prompt = make_box_prompt(row, original_hw)
            point_prompt = make_point_prompt(row, original_hw)

            box_logits, box_state = forward_and_capture(model, forward_fn, image_tensor, box_prompt, original_hw)
            point_logits, point_state = forward_and_capture(model, forward_fn, image_tensor, point_prompt, original_hw)
            repaired_logits, repaired_state = forward_and_capture(
                model,
                forward_fn,
                image_tensor,
                point_prompt,
                original_hw,
                adapter=adapter,
                adapter_module_name=adapter_module_name,
                adapter_output_index=adapter_output_index,
            )

            point_cos = cosine_distance(point_state, box_state)
            repaired_cos = cosine_distance(repaired_state, box_state)
            point_l2 = relative_l2(point_state, box_state)
            repaired_l2 = relative_l2(repaired_state, box_state)
            record = {
                "dataset": row["dataset"],
                "modality": row.get("modality"),
                "sample_id": row.get("sample_id"),
                "adapter_checkpoint": str(args.adapter_checkpoint),
                "adapter_module_name": adapter_module_name,
                "adapter_variant": adapter_args.get("variant", "seg_only_prompt_sparse"),
                "point_dice": dice_score(point_logits, target_mask, from_logits=True),
                "box_dice": dice_score(box_logits, target_mask, from_logits=True),
                "repaired_point_dice": dice_score(repaired_logits, target_mask, from_logits=True),
                "point_to_box_cosine_distance": point_cos,
                "repaired_to_box_cosine_distance": repaired_cos,
                "cosine_distance_reduction": (point_cos - repaired_cos) / max(point_cos, 1e-8),
                "point_to_box_relative_l2": point_l2,
                "repaired_to_box_relative_l2": repaired_l2,
                "relative_l2_reduction": (point_l2 - repaired_l2) / max(point_l2, 1e-8),
            }
            handle.write(json.dumps(record) + "\n")
            handle.flush()


if __name__ == "__main__":
    main()

