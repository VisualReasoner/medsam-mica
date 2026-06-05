from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import List

import torch

from ..circuits import CircuitGraph
from ..config import FailureBankConfig, PatchSpec, SegmentationCase
from ..failure_bank import build_failure_bank
from ..instrumentation import ActivationRecorder
from ..medsam import PromptInputs, forward_medsam, load_binary_mask, load_image, load_medsam, scale_box_to_1024
from ..patching import SegmentationPatcher


def _parse_box(box_text: str) -> List[float]:
    stripped = box_text.strip().strip("[]")
    return [float(value.strip()) for value in stripped.split(",") if value.strip()]


def _load_cases(path: str | Path) -> List[SegmentationCase]:
    cases: List[SegmentationCase] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            metadata = payload.get("metadata", {})
            cases.append(
                SegmentationCase(
                    case_id=payload["case_id"],
                    dice=float(payload["dice"]),
                    prompt_type=payload.get("prompt_type", "box"),
                    modality=payload.get("modality"),
                    anatomy=payload.get("anatomy"),
                    pathology=payload.get("pathology"),
                    site=payload.get("site"),
                    scanner=payload.get("scanner"),
                    prompt_success=payload.get("prompt_success"),
                    metadata=metadata,
                )
            )
    return cases


def _save_json(path: str | Path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def command_failure_bank(args: argparse.Namespace) -> None:
    config = FailureBankConfig(
        success_threshold=args.success_threshold,
        failure_threshold=args.failure_threshold,
        match_on=tuple(args.match_on),
        contrast_on=tuple(args.contrast_on),
        max_pairs_per_failure=args.max_pairs_per_failure,
    )
    bank = build_failure_bank(_load_cases(args.input), config=config)
    pairs = [
        {
            "clean_case": asdict(pair.clean_case),
            "corrupt_case": asdict(pair.corrupt_case),
            "contrast_axes": pair.contrast_axes,
        }
        for pair in bank.matched_pairs()
    ]
    _save_json(
        args.output,
        {
            "summary": bank.summary(),
            "config": asdict(config),
            "pairs": pairs,
        },
    )


def command_trace_box(args: argparse.Namespace) -> None:
    model = load_medsam(args.checkpoint, model_type=args.model_type, device=args.device)
    original_image, image_tensor = load_image(args.image)
    box = scale_box_to_1024(_parse_box(args.box), original_image.shape[:2])
    prompts = PromptInputs(boxes=box)
    with ActivationRecorder(model, args.modules) as recorder:
        output = forward_medsam(
            model,
            image_tensor.to(args.device),
            prompts,
            output_size=original_image.shape[:2],
        )
    if args.save_tensors:
        save_path = Path(args.output)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"logits": output.logits.cpu(), "activations": recorder.cache}, save_path)
        return
    summary = {}
    for name, value in recorder.cache.items():
        tensor = value[args.output_index] if isinstance(value, (tuple, list)) and args.output_index is not None else value
        if not isinstance(tensor, torch.Tensor):
            continue
        summary[name] = {
            "shape": list(tensor.shape),
            "mean": float(tensor.float().mean().item()),
            "std": float(tensor.float().std().item()),
        }
    _save_json(args.output, summary)


def command_patch_box(args: argparse.Namespace) -> None:
    model = load_medsam(args.checkpoint, model_type=args.model_type, device=args.device)
    clean_image_np, clean_tensor = load_image(args.clean_image)
    corrupt_image_np, corrupt_tensor = load_image(args.corrupt_image)
    clean_box = scale_box_to_1024(_parse_box(args.clean_box), clean_image_np.shape[:2])
    corrupt_box = scale_box_to_1024(_parse_box(args.corrupt_box), corrupt_image_np.shape[:2])
    target_mask = load_binary_mask(args.target_mask, size=corrupt_image_np.shape[:2]).to(args.device)

    def forward_fn(image_tensor: torch.Tensor, box_tensor: torch.Tensor):
        prompts = PromptInputs(boxes=box_tensor)
        return forward_medsam(
            model,
            image_tensor.to(args.device),
            prompts,
            output_size=corrupt_image_np.shape[:2],
        ).logits

    patch_spec = PatchSpec(
        module_name=args.module_name,
        output_index=args.output_index,
        scale=args.scale,
        feature_dim=args.feature_dim,
        feature_indices=args.feature_indices,
        token_dim=args.token_dim,
        token_indices=args.token_indices,
    )
    patcher = SegmentationPatcher(model, forward_fn=forward_fn)
    measurements = patcher.measure(
        [patch_spec],
        clean_args=(clean_tensor, clean_box),
        corrupt_args=(corrupt_tensor, corrupt_box),
        target_mask=target_mask,
    )
    _save_json(
        args.output,
        [
            {
                **asdict(measurement.patch_spec),
                "baseline_dice": measurement.baseline_dice,
                "patched_dice": measurement.patched_dice,
                "delta_dice": measurement.delta_dice,
                "baseline_boundary_f1": measurement.baseline_boundary_f1,
                "patched_boundary_f1": measurement.patched_boundary_f1,
                "delta_boundary_f1": measurement.delta_boundary_f1,
                "baseline_fn": measurement.baseline_fn,
                "patched_fn": measurement.patched_fn,
                "baseline_fp": measurement.baseline_fp,
                "patched_fp": measurement.patched_fp,
                "baseline_hd95": measurement.baseline_hd95,
                "patched_hd95": measurement.patched_hd95,
            }
            for measurement in measurements
        ],
    )


def command_graph(args: argparse.Namespace) -> None:
    with Path(args.input).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    graph = CircuitGraph.from_patch_measurements(
        [
            type(
                "PatchRow",
                (),
                {
                    "patch_spec": PatchSpec(
                        module_name=row["module_name"],
                        output_index=row.get("output_index"),
                        scale=row.get("scale", 1.0),
                        feature_dim=row.get("feature_dim", -1),
                        feature_indices=row.get("feature_indices"),
                        token_dim=row.get("token_dim"),
                        token_indices=row.get("token_indices"),
                    ),
                    "delta_dice": row["delta_dice"],
                    "delta_boundary_f1": row["delta_boundary_f1"],
                },
            )()
            for row in payload
        ],
        min_delta_dice=args.min_delta_dice,
    )
    graph.to_json(args.output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Med-MICA tooling for MedSAM.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    failure_bank = subparsers.add_parser("failure-bank", help="Build a paired failure bank from case metrics.")
    failure_bank.add_argument("--input", required=True)
    failure_bank.add_argument("--output", required=True)
    failure_bank.add_argument("--success-threshold", type=float, default=0.8)
    failure_bank.add_argument("--failure-threshold", type=float, default=0.2)
    failure_bank.add_argument("--match-on", nargs="+", default=["anatomy"])
    failure_bank.add_argument("--contrast-on", nargs="+", default=["modality"])
    failure_bank.add_argument("--max-pairs-per-failure", type=int, default=3)
    failure_bank.set_defaults(func=command_failure_bank)

    trace = subparsers.add_parser("trace-box", help="Trace MedSAM activations for a box prompt.")
    trace.add_argument("--checkpoint", required=True)
    trace.add_argument("--image", required=True)
    trace.add_argument("--box", required=True)
    trace.add_argument("--modules", nargs="+", required=True)
    trace.add_argument("--output", required=True)
    trace.add_argument("--device", default="cpu")
    trace.add_argument("--model-type", default="vit_b")
    trace.add_argument("--output-index", type=int, default=None)
    trace.add_argument("--save-tensors", action="store_true")
    trace.set_defaults(func=command_trace_box)

    patch = subparsers.add_parser("patch-box", help="Patch clean activations into a corrupted MedSAM example.")
    patch.add_argument("--checkpoint", required=True)
    patch.add_argument("--clean-image", required=True)
    patch.add_argument("--clean-box", required=True)
    patch.add_argument("--corrupt-image", required=True)
    patch.add_argument("--corrupt-box", required=True)
    patch.add_argument("--target-mask", required=True)
    patch.add_argument("--module-name", required=True)
    patch.add_argument("--output", required=True)
    patch.add_argument("--device", default="cpu")
    patch.add_argument("--model-type", default="vit_b")
    patch.add_argument("--output-index", type=int, default=None)
    patch.add_argument("--scale", type=float, default=1.0)
    patch.add_argument("--feature-dim", type=int, default=-1)
    patch.add_argument("--feature-indices", nargs="*", type=int, default=None)
    patch.add_argument("--token-dim", type=int, default=None)
    patch.add_argument("--token-indices", nargs="*", type=int, default=None)
    patch.set_defaults(func=command_patch_box)

    graph = subparsers.add_parser("routing-graph", help="Convert patch measurements to a routing graph.")
    graph.add_argument("--input", required=True)
    graph.add_argument("--output", required=True)
    graph.add_argument("--min-delta-dice", type=float, default=0.0)
    graph.set_defaults(func=command_graph)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)
