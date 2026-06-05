#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
MEDICAL_SAM2_ROOT = REPO_ROOT / "external" / "Medical-SAM2"


def main() -> None:
    parser = argparse.ArgumentParser(description="Dump Medical-SAM2 module names for activation-hook feasibility checks.")
    parser.add_argument("--output-json", default="runs/three_d/medical_sam2_eval/module_names.json")
    parser.add_argument("--sam-ckpt", default="external/Medical-SAM2/checkpoints/sam2_hiera_small.pt")
    parser.add_argument("--sam-config", default="sam2_hiera_s")
    parser.add_argument("--pretrain", default="external/Medical-SAM2/checkpoints/MedSAM2_pretrain.pth")
    parser.add_argument("--gpu-device", type=int, default=0)
    args = parser.parse_args()

    sys.path.insert(0, str(MEDICAL_SAM2_ROOT))
    sys.argv = [
        "medical_sam2_inspect",
        "-net",
        "sam2",
        "-dataset",
        "btcv",
        "-data_path",
        "runs/three_d/medical_sam2_btcv",
        "-sam_ckpt",
        args.sam_ckpt,
        "-sam_config",
        args.sam_config,
        "-pretrain",
        args.pretrain,
        "-gpu_device",
        str(args.gpu_device),
    ]

    import cfg
    from func_3d.utils import get_network

    ext_args = cfg.parse_args()
    device = torch.device("cuda", ext_args.gpu_device)
    net = get_network(ext_args, ext_args.net, use_gpu=True, gpu_device=device, distribution=ext_args.distributed)
    if args.pretrain and Path(args.pretrain).exists():
        weights = torch.load(args.pretrain, map_location="cpu")
        state_dict = weights.get("model", weights)
        net.load_state_dict(state_dict, strict=False)
    module_names = [name for name, _module in net.named_modules()]
    interesting = [
        name
        for name in module_names
        if any(
            pattern in name
            for pattern in (
                "mask_decoder",
                "sam_mask",
                "prompt_encoder",
                "cross_attn",
                "image_to_token",
                "token_to_image",
                "memory_attention",
            )
        )
    ]
    summary = {
        "model": "Medical-SAM2",
        "n_modules": len(module_names),
        "interesting_modules": interesting,
        "all_modules": module_names,
    }
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"output_json": str(output_json), "n_modules": len(module_names), "n_interesting": len(interesting)}, indent=2))


if __name__ == "__main__":
    main()
