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
from medsam_mica.metrics import dice_score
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


def load_ranking_records(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        records = []
        for row in csv.DictReader(handle):
            parsed = dict(row)
            parsed["feature_index"] = int(row["feature_index"])
            parsed["box_mean"] = float(row.get("box_mean", 0.0))
            parsed["point_mean"] = float(row.get("point_mean", 0.0))
            parsed["abs_delta"] = float(row.get("abs_delta", 0.0))
            parsed["max_mean"] = max(parsed["box_mean"], parsed["point_mean"])
            records.append(parsed)
        return records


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


def split_rows(rows: list[dict[str, Any]], *, seed: int, train_fraction: float, limit: int | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    rows = list(rows)
    rng.shuffle(rows)
    if limit is not None:
        rows = rows[:limit]
    split = max(1, min(len(rows) - 1, int(len(rows) * train_fraction)))
    return rows[:split], rows[split:]


def make_box_prompt(row: dict[str, Any], original_hw: tuple[int, int]) -> PromptInputs:
    return PromptInputs(boxes=scale_box_to_1024(row["box_xyxy"], original_hw))


def make_point_prompt(row: dict[str, Any], original_hw: tuple[int, int]) -> PromptInputs:
    pos = scale_points_to_1024([row["point_xy"]], original_hw)
    neg = scale_points_to_1024([row["negative_point_xy"]], original_hw)
    return PromptInputs(
        point_coords=torch.cat([pos, neg], dim=1),
        point_labels=torch.tensor([[1, 0]], dtype=torch.int64),
    )


def capture_bottleneck(model: torch.nn.Module, forward_fn, image_tensor: torch.Tensor, prompt: PromptInputs, original_hw: tuple[int, int]) -> torch.Tensor:
    with ActivationRecorder(model, [BOTTLENECK_SPEC.module_name]) as recorder:
        forward_fn(image_tensor, prompt, original_hw)
    return recorder.cache[BOTTLENECK_SPEC.module_name]


def run_with_bottleneck_hook(model: torch.nn.Module, forward_fn, image_tensor: torch.Tensor, prompt: PromptInputs, original_hw: tuple[int, int], hook_fn) -> torch.Tensor:
    module = dict(model.named_modules())[BOTTLENECK_SPEC.module_name]
    handle = module.register_forward_hook(lambda _module, _inputs, output: hook_fn(output))
    try:
        return forward_fn(image_tensor, prompt, original_hw)
    finally:
        handle.remove()


def select_feature_sets(ranking_records: list[dict[str, Any]], dictionary_size: int, *, seed: int, random_repeats: int) -> list[tuple[str, list[int]]]:
    rng = random.Random(seed)
    sets: list[tuple[str, list[int]]] = []
    ranking = [record["feature_index"] for record in ranking_records]
    top_set = set(ranking[:50])
    all_indices = list(range(dictionary_size))
    active_pool = [
        record["feature_index"]
        for record in sorted(ranking_records, key=lambda row: row["max_mean"], reverse=True)
        if record["feature_index"] not in top_set
    ]
    high_delta_pool = [feature for feature in ranking[50: min(len(ranking), 512)] if feature not in top_set]
    for k in [10, 50]:
        sets.append((f"heldout_top_{k}", ranking[:k]))
        for repeat in range(random_repeats):
            sets.append((f"heldout_random_{k}_seed{repeat}", rng.sample(all_indices, k)))
            if len(active_pool) >= k:
                sets.append((f"heldout_active_random_{k}_seed{repeat}", rng.sample(active_pool, k)))
            if len(high_delta_pool) >= k:
                sets.append((f"heldout_near_top_delta_random_{k}_seed{repeat}", rng.sample(high_delta_pool, k)))
    return sets


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate bottleneck SAE features with held-out, reconstruction, and destructive controls.")
    parser.add_argument("--checkpoint", default="work_dir/MedSAM/medsam_vit_b.pth")
    parser.add_argument("--sae", required=True)
    parser.add_argument("--feature-ranking", required=True)
    parser.add_argument("--counterfactuals", default="runs/prompt_routing_counterfactuals/high_gap_80_10.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--train-fraction", type=float, default=0.5)
    parser.add_argument("--random-repeats", type=int, default=10)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-type", default="vit_b")
    parser.add_argument("--input-mode", choices=["medsam", "sam"], default="medsam")
    args = parser.parse_args()

    device = torch.device(args.device)
    model = load_medsam(args.checkpoint, model_type=args.model_type, device=args.device)
    sae, manifest = load_sae(Path(args.sae), device)
    ranking_records = load_ranking_records(Path(args.feature_ranking))
    rows = load_counterfactuals(Path(args.counterfactuals), datasets=set(args.datasets) if args.datasets else None)
    calibration_rows, heldout_rows = split_rows(rows, seed=args.seed, train_fraction=args.train_fraction, limit=args.limit)
    feature_sets = select_feature_sets(ranking_records, manifest["dictionary_size"], seed=args.seed, random_repeats=args.random_repeats)

    def forward_fn(image_tensor: torch.Tensor, prompts: PromptInputs, output_size: tuple[int, int]):
        return forward_medsam(model, image_tensor, prompts, output_size=output_size, input_mode=args.input_mode).logits

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for case_index, row in enumerate(heldout_rows, start=1):
            image_np, image_tensor = load_rgb_image(row["image_path"])
            target_mask = load_binary_mask(row["mask_path"]).to(args.device)
            original_hw = image_np.shape[:2]
            box_prompt = make_box_prompt(row, original_hw)
            point_prompt = make_point_prompt(row, original_hw)
            with torch.inference_mode():
                clean_box = capture_bottleneck(model, forward_fn, image_tensor, box_prompt, original_hw).to(device)
                clean_point = capture_bottleneck(model, forward_fn, image_tensor, point_prompt, original_hw).to(device)
                point_logits = forward_fn(image_tensor, point_prompt, original_hw)
                box_logits = forward_fn(image_tensor, box_prompt, original_hw)
                point_dice = dice_score(point_logits, target_mask, from_logits=True)
                box_dice = dice_score(box_logits, target_mask, from_logits=True)

            interventions: list[tuple[str, str, Any]] = []
            interventions.append(("point_sae_reconstruction_only", "point", lambda base, _other: sae.decode(sae.encode(base))))
            interventions.append(("all_sae_latents_box_to_point", "point", lambda base, other: sae.decode(sae.encode(other))))
            interventions.append(("all_sae_latents_point_to_box", "box", lambda base, other: sae.decode(sae.encode(other))))
            for name, feature_indices in feature_sets:
                feature_index_tensor = torch.tensor(feature_indices, dtype=torch.long, device=device)

                def make_patch(indices: torch.Tensor):
                    def patch(base, other):
                        z_base = sae.encode(base)
                        z_other = sae.encode(other)
                        z_mixed = z_base.clone()
                        z_mixed[..., indices] = z_other[..., indices]
                        return base + (sae.decode(z_mixed) - sae.decode(z_base))

                    return patch

                interventions.append((f"{name}_box_to_point", "point", make_patch(feature_index_tensor)))
                interventions.append((f"{name}_point_to_box", "box", make_patch(feature_index_tensor)))

            for intervention_name, corrupt_prompt_name, patch_fn in interventions:
                corrupt_prompt = point_prompt if corrupt_prompt_name == "point" else box_prompt
                base_state = clean_point if corrupt_prompt_name == "point" else clean_box
                other_state = clean_box if corrupt_prompt_name == "point" else clean_point

                def hook_fn(output):
                    with torch.no_grad():
                        return patch_fn(output, other_state.to(output.device, output.dtype)).to(output.device, output.dtype)

                with torch.inference_mode():
                    logits = run_with_bottleneck_hook(model, forward_fn, image_tensor, corrupt_prompt, original_hw, hook_fn)
                patched_dice = dice_score(logits, target_mask, from_logits=True)
                baseline = point_dice if corrupt_prompt_name == "point" else box_dice
                delta = patched_dice - baseline
                gap = float(row["prompt_routing_gap"])
                handle.write(
                    json.dumps(
                        {
                            "dataset": row["dataset"],
                            "modality": row.get("modality", ""),
                            "sample_id": row["sample_id"],
                            "split_seed": args.seed,
                            "n_calibration": len(calibration_rows),
                            "n_heldout": len(heldout_rows),
                            "intervention": intervention_name,
                            "corrupt_prompt": corrupt_prompt_name,
                            "box_dice": box_dice,
                            "point_dice": point_dice,
                            "stage1_box_dice": row["box_dice"],
                            "stage1_point_dice": row["point_dice"],
                            "prompt_routing_gap": row["prompt_routing_gap"],
                            "patched_dice": patched_dice,
                            "delta_dice": delta,
                            "rescue_fraction": delta / gap if corrupt_prompt_name == "point" and gap > 1e-8 else None,
                            "destructive_fraction": -delta / gap if corrupt_prompt_name == "box" and gap > 1e-8 else None,
                        }
                    )
                    + "\n"
                )
            handle.flush()
            if case_index % 10 == 0 or case_index == len(heldout_rows):
                print(f"[sae-validate] completed_heldout_cases={case_index}/{len(heldout_rows)}", flush=True)

    print(f"Wrote bottleneck SAE validation results to {output_path}")


if __name__ == "__main__":
    main()
