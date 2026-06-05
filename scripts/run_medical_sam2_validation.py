#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
MEDICAL_SAM2_ROOT = REPO_ROOT / "external" / "Medical-SAM2"


def run_validation(args: argparse.Namespace, prompt: str) -> dict:
    # Medical-SAM2 modules parse sys.argv at import time, so construct a clean argv.
    sys.path.insert(0, str(MEDICAL_SAM2_ROOT))
    sys.argv = [
        "medical_sam2_eval",
        "-net",
        "sam2",
        "-exp_name",
        f"MedSAM2_{prompt}",
        "-prompt",
        prompt,
        "-prompt_freq",
        str(args.prompt_freq),
        "-gpu_device",
        str(args.gpu_device),
        "-image_size",
        str(args.image_size),
        "-out_size",
        str(args.image_size),
        "-dataset",
        "btcv",
        "-data_path",
        args.data_path,
        "-sam_ckpt",
        args.sam_ckpt,
        "-sam_config",
        args.sam_config,
        "-pretrain",
        args.pretrain,
    ]
    import cfg
    from func_3d.dataset import BTCV
    from func_3d.function import validation_sam
    from func_3d.utils import get_network
    from torch.utils.data import DataLoader

    ext_args = cfg.parse_args()
    device = torch.device("cuda", ext_args.gpu_device)
    net = get_network(ext_args, ext_args.net, use_gpu=True, gpu_device=device, distribution=ext_args.distributed)
    net.to(dtype=torch.bfloat16)
    if args.pretrain and Path(args.pretrain).exists():
        weights = torch.load(args.pretrain, map_location="cpu")
        state_dict = weights.get("model", weights)
        net.load_state_dict(state_dict, strict=False)
    torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dataset = BTCV(ext_args, ext_args.data_path, mode="Test", prompt=prompt)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    loss, (iou, dice) = validation_sam(ext_args, loader, 0, net)
    return {
        "model": "Medical-SAM2",
        "prompt": prompt,
        "n_cases": len(dataset),
        "loss": float(loss.detach().cpu()) if hasattr(loss, "detach") else float(loss),
        "iou": float(iou),
        "dice": float(dice),
        "image_size": args.image_size,
        "prompt_freq": args.prompt_freq,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Medical-SAM2 validation on converted BTCV-style folders.")
    parser.add_argument("--data-path", default="runs/three_d/medical_sam2_btcv")
    parser.add_argument("--output-json", default="runs/three_d/medical_sam2_eval/summary.json")
    parser.add_argument("--sam-ckpt", default="external/Medical-SAM2/checkpoints/sam2_hiera_small.pt")
    parser.add_argument("--sam-config", default="sam2_hiera_s")
    parser.add_argument("--pretrain", default="external/Medical-SAM2/checkpoints/MedSAM2_pretrain.pth")
    parser.add_argument("--prompts", nargs="+", default=["click", "bbox"])
    parser.add_argument("--prompt-freq", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--gpu-device", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    args = parser.parse_args()

    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for prompt in args.prompts:
        print(f"[medical-sam2] running prompt={prompt}", flush=True)
        results.append(run_validation(args, prompt))
    summary = {"results": results}
    with output_json.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
