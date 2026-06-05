#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch

from medsam_mica.instrumentation import ActivationRecorder
from medsam_mica.medsam import PromptInputs, forward_medsam, load_medsam, scale_box_to_1024, scale_points_to_1024
from scripts.run_stage1_medsam_eval import load_rgb_image


@dataclass(frozen=True)
class ActivationTarget:
    name: str
    module_name: str
    output_index: int | None
    token_dim: int | None = None
    token_indices: tuple[int, ...] | None = None


DEFAULT_TARGETS = [
    ActivationTarget("decoder_layer0_image_stream", "mask_decoder.transformer.layers.0", 1),
    ActivationTarget("decoder_layer1_image_stream", "mask_decoder.transformer.layers.1", 1),
    ActivationTarget("decoder_final_image_stream", "mask_decoder.transformer", 1),
    ActivationTarget("decoder_layer0_mask_tokens", "mask_decoder.transformer.layers.0", 0, token_dim=1, token_indices=(1, 2, 3, 4)),
    ActivationTarget("decoder_layer1_mask_tokens", "mask_decoder.transformer.layers.1", 0, token_dim=1, token_indices=(1, 2, 3, 4)),
    ActivationTarget("decoder_final_mask_tokens", "mask_decoder.transformer", 0, token_dim=1, token_indices=(1, 2, 3, 4)),
]

BOTTLENECK_TARGETS = [
    ActivationTarget(
        "layer0_image_to_token_attn_out",
        "mask_decoder.transformer.layers.0.cross_attn_image_to_token",
        None,
    )
]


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


def extract_tensor(output: Any, target: ActivationTarget) -> torch.Tensor:
    tensor = output if target.output_index is None else output[target.output_index]
    if target.token_indices is not None:
        if target.token_dim is None:
            raise ValueError("token_dim must be provided with token_indices")
        selection = [slice(None)] * tensor.ndim
        selection[target.token_dim] = list(target.token_indices)
        tensor = tensor[tuple(selection)]
    return tensor.detach()


def flatten_last_dim(tensor: torch.Tensor, *, max_vectors: int, generator: torch.Generator) -> torch.Tensor:
    flat = tensor.reshape(-1, tensor.shape[-1]).to(dtype=torch.float16, device="cpu")
    if max_vectors > 0 and flat.shape[0] > max_vectors:
        indices = torch.randperm(flat.shape[0], generator=generator)[:max_vectors]
        flat = flat[indices]
    return flat.contiguous()


def metadata_row(row: dict[str, Any], prompt_type: str, target: ActivationTarget, n_vectors: int) -> dict[str, Any]:
    return {
        "dataset": row["dataset"],
        "modality": row.get("modality", ""),
        "sample_id": row["sample_id"],
        "anatomy": row.get("anatomy", ""),
        "label_id": row.get("label_id", ""),
        "prompt_type": prompt_type,
        "target": target.name,
        "module_name": target.module_name,
        "output_index": target.output_index,
        "token_indices": list(target.token_indices) if target.token_indices is not None else None,
        "box_dice": row["box_dice"],
        "point_dice": row["point_dice"],
        "prompt_routing_gap": row["prompt_routing_gap"],
        "n_vectors": n_vectors,
    }


def save_shard(output_dir: Path, target_name: str, shard_index: int, activations: list[torch.Tensor], metadata: list[dict[str, Any]]) -> None:
    if not activations:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{target_name}_shard{shard_index:04d}.pt"
    torch.save({"activations": torch.cat(activations, dim=0), "metadata": metadata}, path)
    print(f"[cache] wrote {path}", flush=True)


def module_names(targets: Iterable[ActivationTarget]) -> list[str]:
    names: list[str] = []
    for target in targets:
        if target.module_name not in names:
            names.append(target.module_name)
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache same-image box/point activations for SAE feature discovery.")
    parser.add_argument("--checkpoint", default="work_dir/MedSAM/medsam_vit_b.pth")
    parser.add_argument("--counterfactuals", default="runs/prompt_routing_counterfactuals/high_gap_80_10.jsonl")
    parser.add_argument("--output-dir", default="runs/prompt_routing_activations")
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--max-vectors-per-target", type=int, default=512)
    parser.add_argument("--shard-size", type=int, default=25)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-type", default="vit_b")
    parser.add_argument("--input-mode", choices=["medsam", "sam"], default="medsam")
    parser.add_argument("--target-set", choices=["default", "bottleneck"], default="default")
    args = parser.parse_args()

    random.seed(args.seed)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    output_dir = Path(args.output_dir)
    datasets = set(args.datasets) if args.datasets else None
    rows = load_counterfactuals(Path(args.counterfactuals), limit=args.limit, datasets=datasets)
    model = load_medsam(args.checkpoint, model_type=args.model_type, device=args.device)
    targets = BOTTLENECK_TARGETS if args.target_set == "bottleneck" else DEFAULT_TARGETS

    buffers: dict[str, list[torch.Tensor]] = {target.name: [] for target in targets}
    metadata: dict[str, list[dict[str, Any]]] = {target.name: [] for target in targets}
    shard_index = 0

    with torch.inference_mode():
        for case_index, row in enumerate(rows, start=1):
            image_np, image_tensor = load_rgb_image(row["image_path"])
            original_hw = image_np.shape[:2]
            prompts = {
                "box": make_box_prompt(row, original_hw),
                "point": make_point_prompt(row, original_hw),
            }
            for prompt_type, prompt in prompts.items():
                with ActivationRecorder(model, module_names(targets)) as recorder:
                    forward_medsam(model, image_tensor, prompt, output_size=original_hw, input_mode=args.input_mode)
                for target in targets:
                    tensor = extract_tensor(recorder.cache[target.module_name], target)
                    flat = flatten_last_dim(tensor, max_vectors=args.max_vectors_per_target, generator=generator)
                    buffers[target.name].append(flat)
                    metadata[target.name].append(metadata_row(row, prompt_type, target, flat.shape[0]))

            if case_index % args.shard_size == 0:
                for target in targets:
                    save_shard(output_dir, target.name, shard_index, buffers[target.name], metadata[target.name])
                    buffers[target.name].clear()
                    metadata[target.name].clear()
                shard_index += 1
            if case_index % 10 == 0 or case_index == len(rows):
                print(f"[cache] completed_cases={case_index}/{len(rows)}", flush=True)

    for target in targets:
        save_shard(output_dir, target.name, shard_index, buffers[target.name], metadata[target.name])


if __name__ == "__main__":
    main()
