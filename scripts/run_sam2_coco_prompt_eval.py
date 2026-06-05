#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from medsam_mica.metrics import dice_score, iou_score
from scripts.run_stage1_medsam_eval import load_binary_mask, load_metadata


REPO_ROOT = Path(__file__).resolve().parents[1]
SAM2_ROOT = REPO_ROOT / "external" / "Medical-SAM2"


def build_predictor(args: argparse.Namespace):
    sys.path.insert(0, str(SAM2_ROOT))
    from hydra.core.global_hydra import GlobalHydra
    from hydra import initialize_config_dir
    from sam2_train.build_sam import build_sam2
    from sam2_train.sam2_image_predictor import SAM2ImagePredictor

    config_dir = str((SAM2_ROOT / "sam2_train").resolve())
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        model = build_sam2(args.sam_config, ckpt_path=args.sam_ckpt, device=args.device, apply_postprocessing=True)
    if args.pretrain and Path(args.pretrain).exists():
        weights = torch.load(args.pretrain, map_location="cpu")
        state_dict = weights.get("model", weights)
        model.load_state_dict(state_dict, strict=False)
    return SAM2ImagePredictor(model)


def best_dice(masks: np.ndarray, target: torch.Tensor) -> tuple[float, float, int]:
    scores = []
    for idx, mask in enumerate(masks):
        dice = dice_score(torch.from_numpy(mask[None, None].astype(np.float32)), target)
        iou = iou_score(torch.from_numpy(mask[None, None].astype(np.float32)), target)
        scores.append((dice, iou, idx))
    return max(scores, key=lambda item: item[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SAM2 point/box prompts on COCO metadata.")
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sam-ckpt", default="external/Medical-SAM2/checkpoints/sam2_hiera_small.pt")
    parser.add_argument("--sam-config", default="sam2_hiera_s")
    parser.add_argument("--pretrain", default="")
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    predictor = build_predictor(args)
    rows = load_metadata(args.metadata)[: args.limit]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for idx, row in enumerate(rows, start=1):
            image = np.array(Image.open(row["image_path"]).convert("RGB"))
            target = load_binary_mask(row["mask_path"])
            predictor.set_image(image)
            point_coords = np.array([row["point_xy"], row["negative_point_xy"]], dtype=np.float32)
            point_labels = np.array([1, 0], dtype=np.int32)
            box = np.array(row["box_xyxy"], dtype=np.float32)
            point_masks, point_ious, _ = predictor.predict(point_coords=point_coords, point_labels=point_labels, multimask_output=True)
            box_masks, box_ious, _ = predictor.predict(box=box, multimask_output=True)
            point_dice, point_iou, point_best = best_dice(point_masks, target)
            box_dice, box_iou, box_best = best_dice(box_masks, target)
            record = {
                **row,
                "model": "SAM2",
                "point_dice": point_dice,
                "point_iou": point_iou,
                "point_best_mask": point_best,
                "point_pred_iou": float(point_ious[point_best]),
                "box_dice": box_dice,
                "box_iou": box_iou,
                "box_best_mask": box_best,
                "box_pred_iou": float(box_ious[box_best]),
                "prompt_routing_gap": box_dice - point_dice,
            }
            handle.write(json.dumps(record) + "\n")
            if idx % 50 == 0:
                print(f"[sam2-coco] completed={idx}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
