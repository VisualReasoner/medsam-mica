#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from medsam_mica.medsam import PromptInputs, forward_medsam, load_medsam, scale_box_to_1024, scale_points_to_1024
from medsam_mica.metrics import dice_score
from scripts.run_stage1_medsam_eval import load_binary_mask, load_rgb_image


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


def forward_multimask(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    prompts: PromptInputs,
    output_size: tuple[int, int],
    *,
    input_mode: str,
):
    if image_tensor.ndim == 3:
        image_tensor = image_tensor.unsqueeze(0)
    device = next(model.parameters()).device
    image_tensor = image_tensor.to(device=device, dtype=torch.float32)
    if input_mode == "medsam":
        encoder_input = image_tensor
    elif input_mode == "sam":
        encoder_input = image_tensor
        if float(encoder_input.max().detach().cpu()) <= 2.0:
            encoder_input = encoder_input * 255.0
        encoder_input = torch.stack([model.preprocess(image) for image in encoder_input], dim=0)
    else:
        raise ValueError(f"Unsupported input_mode: {input_mode}")
    image_embedding = model.image_encoder(encoder_input)
    points = None
    if prompts.point_coords is not None and prompts.point_labels is not None:
        points = (prompts.point_coords.to(device), prompts.point_labels.to(device))
    boxes = prompts.boxes.to(device) if prompts.boxes is not None else None
    masks = prompts.masks.to(device) if prompts.masks is not None else None
    sparse_embeddings, dense_embeddings = model.prompt_encoder(points=points, boxes=boxes, masks=masks)
    low_res_logits, iou_predictions = model.mask_decoder(
        image_embeddings=image_embedding,
        image_pe=model.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_embeddings,
        dense_prompt_embeddings=dense_embeddings,
        multimask_output=True,
    )
    logits = F.interpolate(low_res_logits, size=output_size, mode="bilinear", align_corners=False)
    return logits, iou_predictions


def metrics_for_prompt(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    prompts: PromptInputs,
    target_mask: torch.Tensor,
    original_hw: tuple[int, int],
    *,
    input_mode: str,
) -> dict[str, Any]:
    logits, iou_predictions = forward_multimask(model, image_tensor, prompts, original_hw, input_mode=input_mode)
    per_mask_dice = [dice_score(logits[:, i : i + 1], target_mask, from_logits=True) for i in range(logits.shape[1])]
    iou_scores = iou_predictions.squeeze(0).detach().cpu().tolist()
    selected_index = max(range(len(iou_scores)), key=lambda idx: iou_scores[idx])
    oracle_index = max(range(len(per_mask_dice)), key=lambda idx: per_mask_dice[idx])
    return {
        "selected_index": selected_index,
        "oracle_index": oracle_index,
        "selected_iou_prediction": float(iou_scores[selected_index]),
        "oracle_iou_prediction": float(iou_scores[oracle_index]),
        "selected_dice": float(per_mask_dice[selected_index]),
        "oracle_dice": float(per_mask_dice[oracle_index]),
        "per_mask_dice": per_mask_dice,
        "iou_predictions": iou_scores,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate selected-vs-oracle multimask Dice for point and box prompts.")
    parser.add_argument("--checkpoint", default="work_dir/MedSAM/medsam_vit_b.pth")
    parser.add_argument("--counterfactuals", default="runs/prompt_routing_counterfactuals/high_gap_80_10.jsonl")
    parser.add_argument("--output", default="runs/prompt_routing_patching/multimask_oracle.jsonl")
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

    with output_path.open("w", encoding="utf-8") as handle:
        with torch.inference_mode():
            for index, row in enumerate(rows, start=1):
                image_np, image_tensor = load_rgb_image(row["image_path"])
                target_mask = load_binary_mask(row["mask_path"]).to(args.device)
                original_hw = image_np.shape[:2]
                for prompt_type, prompt in [
                    ("box", make_box_prompt(row, original_hw)),
                    ("point", make_point_prompt(row, original_hw)),
                ]:
                    result = metrics_for_prompt(model, image_tensor, prompt, target_mask, original_hw, input_mode=args.input_mode)
                    handle.write(
                        json.dumps(
                            {
                                "dataset": row["dataset"],
                                "modality": row.get("modality", ""),
                                "sample_id": row["sample_id"],
                                "prompt_type": prompt_type,
                                "stage1_box_dice": row["box_dice"],
                                "stage1_point_dice": row["point_dice"],
                                "prompt_routing_gap": row["prompt_routing_gap"],
                                **result,
                            }
                        )
                        + "\n"
                    )
                handle.flush()
                if index % 10 == 0 or index == len(rows):
                    print(f"[multimask] completed_cases={index}/{len(rows)}", flush=True)

    print(f"Wrote multimask oracle results to {output_path}")


if __name__ == "__main__":
    main()
