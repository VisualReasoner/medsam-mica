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


def forward_capture_state(model: torch.nn.Module, forward_fn, image_tensor: torch.Tensor, prompt: PromptInputs, original_hw: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    cache: dict[str, torch.Tensor] = {}
    module = dict(model.named_modules())[BOTTLENECK_MODULE]

    def hook(_module, _inputs, output):
        cache["state"] = output.detach()

    handle = module.register_forward_hook(hook)
    try:
        logits = forward_fn(image_tensor, prompt, original_hw)
    finally:
        handle.remove()
    return logits, cache["state"]


def cosine_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((1.0 - F.cosine_similarity(a.flatten(1), b.flatten(1), dim=1)).mean().item())


def relative_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    numerator = torch.linalg.vector_norm((a - b).flatten(1), dim=1)
    denominator = torch.linalg.vector_norm(b.flatten(1), dim=1).clamp_min(1e-8)
    return float((numerator / denominator).mean().item())


def run_model(
    *,
    model_name: str,
    checkpoint: str,
    model_type: str,
    input_mode: str,
    rows: list[dict[str, Any]],
    device: torch.device,
) -> list[dict[str, Any]]:
    model = load_medsam(checkpoint, model_type=model_type, device=device)
    model.eval()

    def forward_fn(image_tensor: torch.Tensor, prompts: PromptInputs, output_size: tuple[int, int]):
        return forward_medsam(model, image_tensor, prompts, output_size=output_size, input_mode=input_mode).logits

    records: list[dict[str, Any]] = []
    with torch.inference_mode():
        for index, row in enumerate(rows, start=1):
            image_np, image_tensor = load_rgb_image(row["image_path"])
            target_mask = load_binary_mask(row["mask_path"]).to(device)
            original_hw = image_np.shape[:2]
            box_logits, box_state = forward_capture_state(model, forward_fn, image_tensor, make_box_prompt(row, original_hw), original_hw)
            point_logits, point_state = forward_capture_state(model, forward_fn, image_tensor, make_point_prompt(row, original_hw), original_hw)
            box_dice = dice_score(box_logits, target_mask, from_logits=True)
            point_dice = dice_score(point_logits, target_mask, from_logits=True)
            records.append(
                {
                    "model": model_name,
                    "dataset": row["dataset"],
                    "modality": row.get("modality"),
                    "sample_id": row.get("sample_id"),
                    "box_dice": box_dice,
                    "point_dice": point_dice,
                    "prompt_routing_gap": box_dice - point_dice,
                    "normalized_gap": (box_dice - point_dice) / max(box_dice, 1e-8),
                    "box_point_cosine_distance": cosine_distance(box_state, point_state),
                    "box_point_relative_l2": relative_l2(box_state, point_state),
                }
            )
            if index % 25 == 0:
                print(f"[{model_name}] completed_cases={index}/{len(rows)}", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare SAM vs MedSAM box-point divergence at the homologous bottleneck.")
    parser.add_argument("--counterfactuals", default="runs/prompt_routing_counterfactuals/all_pairs.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--medsam-checkpoint", default="work_dir/MedSAM/medsam_vit_b.pth")
    parser.add_argument("--sam-checkpoint", default="work_dir/SAM/sam_vit_b_01ec64.pth")
    args = parser.parse_args()

    device = torch.device(args.device)
    rows = load_rows(Path(args.counterfactuals), limit=args.limit, seed=args.seed, datasets=set(args.datasets) if args.datasets else None)
    all_records = []
    all_records.extend(
        run_model(
            model_name="MedSAM ViT-B",
            checkpoint=args.medsam_checkpoint,
            model_type="vit_b",
            input_mode="medsam",
            rows=rows,
            device=device,
        )
    )
    all_records.extend(
        run_model(
            model_name="SAM ViT-B",
            checkpoint=args.sam_checkpoint,
            model_type="vit_b",
            input_mode="sam",
            rows=rows,
            device=device,
        )
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in all_records:
            handle.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()

