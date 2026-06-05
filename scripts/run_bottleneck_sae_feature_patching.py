#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

import torch

from medsam_mica.config import PatchSpec
from medsam_mica.instrumentation import ActivationRecorder
from medsam_mica.medsam import PromptInputs, forward_medsam, load_medsam, scale_box_to_1024, scale_points_to_1024
from medsam_mica.metrics import boundary_f1_score, dice_score, false_negative_rate, false_positive_rate, hausdorff95
from medsam_mica.sparse_autoencoder import TopKSparseAutoencoder
from scripts.run_stage1_medsam_eval import load_binary_mask, load_rgb_image


BOTTLENECK_SPEC = PatchSpec("mask_decoder.transformer.layers.0.cross_attn_image_to_token")


def load_sae(path: Path, device: torch.device) -> tuple[TopKSparseAutoencoder, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device)
    manifest = checkpoint["manifest"]
    sae = TopKSparseAutoencoder(
        input_dim=manifest["input_dim"],
        dictionary_size=manifest["dictionary_size"],
        topk=manifest["topk"],
    ).to(device)
    sae.load_state_dict(checkpoint["model_state_dict"])
    sae.eval()
    return sae, manifest


def load_feature_ranking(path: Path) -> list[int]:
    with path.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [int(row["feature_index"]) for row in rows]


def feature_sets(ranking: list[int], dictionary_size: int, seed: int, ks: list[int]) -> list[tuple[str, list[int]]]:
    rng = random.Random(seed)
    all_indices = list(range(dictionary_size))
    sets = []
    for k in ks:
        sets.append((f"top_{k}", ranking[:k]))
        random_indices = rng.sample(all_indices, k)
        sets.append((f"random_{k}", random_indices))
    return sets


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


def metrics(logits: torch.Tensor, target_mask: torch.Tensor) -> dict[str, float | None]:
    return {
        "dice": dice_score(logits, target_mask, from_logits=True),
        "boundary_f1": boundary_f1_score(logits, target_mask, from_logits=True),
        "fn": false_negative_rate(logits, target_mask, from_logits=True),
        "fp": false_positive_rate(logits, target_mask, from_logits=True),
        "hd95": hausdorff95(logits, target_mask, from_logits=True),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Patch top-k SAE features at the causal bottleneck.")
    parser.add_argument("--checkpoint", default="work_dir/MedSAM/medsam_vit_b.pth")
    parser.add_argument("--sae", required=True)
    parser.add_argument("--feature-ranking", required=True)
    parser.add_argument("--counterfactuals", default="runs/prompt_routing_counterfactuals/high_gap_80_10.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 5, 10, 50])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-type", default="vit_b")
    parser.add_argument("--input-mode", choices=["medsam", "sam"], default="medsam")
    args = parser.parse_args()

    device = torch.device(args.device)
    rows = load_counterfactuals(Path(args.counterfactuals), limit=args.limit, datasets=set(args.datasets) if args.datasets else None)
    model = load_medsam(args.checkpoint, model_type=args.model_type, device=args.device)
    sae, manifest = load_sae(Path(args.sae), device)
    ranking = load_feature_ranking(Path(args.feature_ranking))
    interventions = feature_sets(ranking, manifest["dictionary_size"], args.seed, args.ks)

    def forward_fn(image_tensor: torch.Tensor, prompts: PromptInputs, output_size: tuple[int, int]):
        return forward_medsam(model, image_tensor, prompts, output_size=output_size, input_mode=args.input_mode).logits

    module = dict(model.named_modules())[BOTTLENECK_SPEC.module_name]
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as handle:
        for case_index, row in enumerate(rows, start=1):
            image_np, image_tensor = load_rgb_image(row["image_path"])
            target_mask = load_binary_mask(row["mask_path"]).to(args.device)
            original_hw = image_np.shape[:2]
            box_prompt = make_box_prompt(row, original_hw)
            point_prompt = make_point_prompt(row, original_hw)

            with torch.inference_mode():
                with ActivationRecorder(model, [BOTTLENECK_SPEC.module_name]) as recorder:
                    forward_fn(image_tensor, box_prompt, original_hw)
                clean_tensor = recorder.cache[BOTTLENECK_SPEC.module_name].to(device)
                baseline_logits = forward_fn(image_tensor, point_prompt, original_hw)
                baseline = metrics(baseline_logits, target_mask)
                box_logits = forward_fn(image_tensor, box_prompt, original_hw)
                box = metrics(box_logits, target_mask)

            for intervention_name, feature_indices in interventions:
                feature_index_tensor = torch.tensor(feature_indices, dtype=torch.long, device=device)

                def hook(_module, _inputs, output):
                    base = output
                    with torch.no_grad():
                        z_base = sae.encode(base)
                        z_clean = sae.encode(clean_tensor.to(base.device, base.dtype))
                        z_mixed = z_base.clone()
                        z_mixed[..., feature_index_tensor] = z_clean[..., feature_index_tensor]
                        delta = sae.decode(z_mixed) - sae.decode(z_base)
                    return base + delta.to(base.device, base.dtype)

                handle_hook = module.register_forward_hook(hook)
                try:
                    with torch.inference_mode():
                        patched_logits = forward_fn(image_tensor, point_prompt, original_hw)
                finally:
                    handle_hook.remove()

                patched = metrics(patched_logits, target_mask)
                gap = float(row["prompt_routing_gap"])
                handle.write(
                    json.dumps(
                        {
                            "dataset": row["dataset"],
                            "modality": row.get("modality", ""),
                            "sample_id": row["sample_id"],
                            "intervention": intervention_name,
                            "n_features": len(feature_indices),
                            "feature_indices": feature_indices,
                            "box_dice": row["box_dice"],
                            "point_dice": row["point_dice"],
                            "prompt_routing_gap": row["prompt_routing_gap"],
                            "baseline_dice": baseline["dice"],
                            "reference_box_dice": box["dice"],
                            "patched_dice": patched["dice"],
                            "delta_dice": patched["dice"] - baseline["dice"],
                            "rescue_fraction": (patched["dice"] - baseline["dice"]) / gap if gap > 1e-8 else None,
                            "baseline_boundary_f1": baseline["boundary_f1"],
                            "patched_boundary_f1": patched["boundary_f1"],
                            "delta_boundary_f1": patched["boundary_f1"] - baseline["boundary_f1"],
                            "baseline_fn": baseline["fn"],
                            "patched_fn": patched["fn"],
                            "baseline_fp": baseline["fp"],
                            "patched_fp": patched["fp"],
                            "baseline_hd95": baseline["hd95"],
                            "patched_hd95": patched["hd95"],
                        }
                    )
                    + "\n"
                )
                handle.flush()
            if case_index % 10 == 0 or case_index == len(rows):
                print(f"[sae-patch] completed_cases={case_index}/{len(rows)}", flush=True)

    print(f"Wrote SAE feature patching results to {output_path}")


if __name__ == "__main__":
    main()
