#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from types import MethodType
from typing import Any

import torch

from medsam_mica.medsam import PromptInputs, forward_medsam, load_medsam, scale_box_to_1024, scale_points_to_1024
from medsam_mica.metrics import boundary_f1_score, dice_score, false_negative_rate, false_positive_rate, hausdorff95
from scripts.train_prompt_routing_adapter import BOTTLENECK_MODULE
from scripts.run_stage1_medsam_eval import load_binary_mask, load_rgb_image


def load_rows(path: Path, *, limit: int | None, seed: int, datasets: set[str] | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if datasets is None or row["dataset"] in datasets:
                    rows.append(row)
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


def head_out(module: torch.nn.Module, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    q_proj = module._separate_heads(module.q_proj(q), module.num_heads)
    k_proj = module._separate_heads(module.k_proj(k), module.num_heads)
    v_proj = module._separate_heads(module.v_proj(v), module.num_heads)
    _, _, _, c_per_head = q_proj.shape
    attn = q_proj @ k_proj.permute(0, 1, 3, 2)
    attn = torch.softmax(attn / math.sqrt(c_per_head), dim=-1)
    return attn @ v_proj, attn


def run_with_capture(model: torch.nn.Module, forward_fn, image_tensor: torch.Tensor, prompt: PromptInputs, original_hw: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    module = dict(model.named_modules())[BOTTLENECK_MODULE]
    cache: dict[str, torch.Tensor] = {}
    original_forward = module.forward

    def wrapped(self, q, k, v):
        per_head, attn = head_out(self, q, k, v)
        cache["head_out"] = per_head.detach()
        cache["attn"] = attn.detach()
        return self.out_proj(self._recombine_heads(per_head))

    module.forward = MethodType(wrapped, module)
    try:
        logits = forward_fn(image_tensor, prompt, original_hw)
    finally:
        module.forward = original_forward
    return logits, cache["head_out"], cache["attn"]


def run_with_head_patch(
    model: torch.nn.Module,
    forward_fn,
    image_tensor: torch.Tensor,
    prompt: PromptInputs,
    original_hw: tuple[int, int],
    clean_head_out: torch.Tensor,
    head_indices: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    module = dict(model.named_modules())[BOTTLENECK_MODULE]
    cache: dict[str, torch.Tensor] = {}
    original_forward = module.forward
    heads = torch.as_tensor(head_indices, dtype=torch.long, device=clean_head_out.device)

    def wrapped(self, q, k, v):
        per_head, attn = head_out(self, q, k, v)
        patched = per_head.clone()
        patched[:, heads] = clean_head_out.to(patched.device)[:, heads]
        cache["patched_head_out"] = patched.detach()
        cache["attn"] = attn.detach()
        return self.out_proj(self._recombine_heads(patched))

    module.forward = MethodType(wrapped, module)
    try:
        logits = forward_fn(image_tensor, prompt, original_hw)
    finally:
        module.forward = original_forward
    return logits, cache["patched_head_out"]


def metric_record(logits: torch.Tensor, target_mask: torch.Tensor) -> dict[str, float | None]:
    return {
        "dice": dice_score(logits, target_mask, from_logits=True),
        "boundary_f1": boundary_f1_score(logits, target_mask, from_logits=True),
        "fn": false_negative_rate(logits, target_mask, from_logits=True),
        "fp": false_positive_rate(logits, target_mask, from_logits=True),
        "hd95": hausdorff95(logits, target_mask, from_logits=True),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Head-resolved patching at the first image-to-token bottleneck.")
    parser.add_argument("--checkpoint", default="work_dir/MedSAM/medsam_vit_b.pth")
    parser.add_argument("--counterfactuals", default="runs/prompt_routing_counterfactuals/high_gap_80_10.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-type", default="vit_b")
    parser.add_argument("--input-mode", choices=["medsam", "sam"], default="medsam")
    args = parser.parse_args()

    device = torch.device(args.device)
    model = load_medsam(args.checkpoint, model_type=args.model_type, device=device)
    model.eval()
    rows = load_rows(Path(args.counterfactuals), limit=args.limit, seed=args.seed, datasets=set(args.datasets) if args.datasets else None)

    def forward_fn(image_tensor: torch.Tensor, prompts: PromptInputs, output_size: tuple[int, int]):
        return forward_medsam(model, image_tensor, prompts, output_size=output_size, input_mode=args.input_mode).logits

    module = dict(model.named_modules())[BOTTLENECK_MODULE]
    head_ids = list(range(module.num_heads))
    head_sets: dict[str, list[int]] = {f"head_{idx}": [idx] for idx in head_ids}
    head_sets["all_heads"] = head_ids

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle, torch.inference_mode():
        for i, row in enumerate(rows, start=1):
            image_np, image_tensor = load_rgb_image(row["image_path"])
            target_mask = load_binary_mask(row["mask_path"]).to(device)
            original_hw = image_np.shape[:2]
            box_prompt = make_box_prompt(row, original_hw)
            point_prompt = make_point_prompt(row, original_hw)
            box_logits, box_heads, box_attn = run_with_capture(model, forward_fn, image_tensor, box_prompt, original_hw)
            point_logits, point_heads, point_attn = run_with_capture(model, forward_fn, image_tensor, point_prompt, original_hw)
            box_metrics = metric_record(box_logits, target_mask)
            point_metrics = metric_record(point_logits, target_mask)
            gap = max(float(box_metrics["dice"]) - float(point_metrics["dice"]), 1e-8)
            for name, heads in head_sets.items():
                patched_logits, _ = run_with_head_patch(model, forward_fn, image_tensor, point_prompt, original_hw, box_heads, heads)
                patched = metric_record(patched_logits, target_mask)
                record = {
                    "dataset": row["dataset"],
                    "modality": row.get("modality"),
                    "sample_id": row.get("sample_id"),
                    "patch_name": name,
                    "head_indices": heads,
                    "box_dice": box_metrics["dice"],
                    "point_dice": point_metrics["dice"],
                    "patched_dice": patched["dice"],
                    "delta_dice": float(patched["dice"]) - float(point_metrics["dice"]),
                    "rescue_fraction": (float(patched["dice"]) - float(point_metrics["dice"])) / gap,
                    "box_boundary_f1": box_metrics["boundary_f1"],
                    "point_boundary_f1": point_metrics["boundary_f1"],
                    "patched_boundary_f1": patched["boundary_f1"],
                    "box_hd95": box_metrics["hd95"],
                    "point_hd95": point_metrics["hd95"],
                    "patched_hd95": patched["hd95"],
                    "box_attn_entropy": float((-(box_attn * box_attn.clamp_min(1e-12).log()).sum(dim=-1)).mean().item()),
                    "point_attn_entropy": float((-(point_attn * point_attn.clamp_min(1e-12).log()).sum(dim=-1)).mean().item()),
                }
                handle.write(json.dumps(record) + "\n")
            if i % 10 == 0:
                print(f"[head-patch] completed_cases={i}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()

