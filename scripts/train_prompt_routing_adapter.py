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
from medsam_mica.repair import CausalRoutingAdapter, DynamicRoutingAdapter, PromptDecoupledMaskHead
from scripts.run_stage1_medsam_eval import load_binary_mask, load_rgb_image


BOTTLENECK_MODULE = "mask_decoder.transformer.layers.0.cross_attn_image_to_token"
TOKEN_TO_IMAGE_MODULE = "mask_decoder.transformer.layers.0.cross_attn_token_to_image"
LAYER1_IMAGE_TO_TOKEN_MODULE = "mask_decoder.transformer.layers.1.cross_attn_image_to_token"
FINAL_TOKEN_TO_IMAGE_MODULE = "mask_decoder.transformer.final_attn_token_to_image"

VARIANT_TO_MODULE = {
    "causal_route": BOTTLENECK_MODULE,
    "seg_only_bottleneck": BOTTLENECK_MODULE,
    "seg_only_token_to_image": TOKEN_TO_IMAGE_MODULE,
    "seg_only_layer1_image_to_token": LAYER1_IMAGE_TO_TOKEN_MODULE,
    "seg_only_final_token_to_image": FINAL_TOKEN_TO_IMAGE_MODULE,
    "seg_only_prompt_sparse": "prompt_encoder",
    "stable_sam_drp": TOKEN_TO_IMAGE_MODULE,
    "stable_sam_drp_bottleneck": BOTTLENECK_MODULE,
    "desam_pdmm_proxy": BOTTLENECK_MODULE,
    "desam_pdmm_layer1_image_to_token": LAYER1_IMAGE_TO_TOKEN_MODULE,
}

VARIANT_TO_OUTPUT_INDEX = {
    "seg_only_prompt_sparse": 0,
}


def load_rows(path: Path, *, limit: int | None, seed: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    rng = random.Random(seed)
    rng.shuffle(rows)
    if limit is not None:
        rows = rows[:limit]
    return rows


def split_rows(rows: list[dict[str, Any]], train_fraction: float, val_fraction: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    n_train = max(1, int(len(rows) * train_fraction))
    n_val = max(1, int(len(rows) * val_fraction))
    return rows[:n_train], rows[n_train : n_train + n_val], rows[n_train + n_val :]


def make_box_prompt(row: dict[str, Any], original_hw: tuple[int, int]) -> PromptInputs:
    return PromptInputs(boxes=scale_box_to_1024(row["box_xyxy"], original_hw))


def make_point_prompt(row: dict[str, Any], original_hw: tuple[int, int]) -> PromptInputs:
    pos = scale_points_to_1024([row["point_xy"]], original_hw)
    neg = scale_points_to_1024([row["negative_point_xy"]], original_hw)
    return PromptInputs(
        point_coords=torch.cat([pos, neg], dim=1),
        point_labels=torch.tensor([[1, 0]], dtype=torch.int64),
    )


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    target = target.to(device=logits.device, dtype=logits.dtype)
    intersection = (probs * target).sum(dim=(-2, -1))
    denom = probs.sum(dim=(-2, -1)) + target.sum(dim=(-2, -1))
    return (1.0 - (2.0 * intersection + eps) / (denom + eps)).mean()


def segmentation_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    target = target.to(device=logits.device, dtype=logits.dtype)
    return soft_dice_loss(logits, target) + 0.25 * F.binary_cross_entropy_with_logits(logits, target)


def _select_output(output, output_index: int | None):
    if output_index is None:
        return output
    if not isinstance(output, (tuple, list)):
        raise TypeError("output_index requires tuple/list output")
    return output[output_index]


def _replace_output(output, output_index: int | None, replacement):
    if output_index is None:
        return replacement
    if isinstance(output, tuple):
        items = list(output)
        items[output_index] = replacement
        return tuple(items)
    if isinstance(output, list):
        items = list(output)
        items[output_index] = replacement
        return items
    raise TypeError("output_index requires tuple/list output")


def capture_module(
    model: torch.nn.Module,
    module_name: str,
    forward_fn,
    image_tensor: torch.Tensor,
    prompt: PromptInputs,
    original_hw: tuple[int, int],
    *,
    output_index: int | None = None,
) -> torch.Tensor:
    cache: dict[str, torch.Tensor] = {}
    module = dict(model.named_modules())[module_name]

    def hook(_module, _inputs, output):
        cache["activation"] = _select_output(output, output_index).detach()

    handle = module.register_forward_hook(hook)
    try:
        forward_fn(image_tensor, prompt, original_hw)
    finally:
        handle.remove()
    return cache["activation"]


def forward_with_adapter(
    model: torch.nn.Module,
    module_name: str,
    adapter: torch.nn.Module,
    forward_fn,
    image_tensor: torch.Tensor,
    prompt: PromptInputs,
    original_hw: tuple[int, int],
    *,
    output_index: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    cache: dict[str, torch.Tensor] = {}
    module = dict(model.named_modules())[module_name]

    def hook(_module, _inputs, output):
        selected = _select_output(output, output_index)
        adapted = adapter(selected)
        cache["adapted"] = adapted
        return _replace_output(output, output_index, adapted)

    handle = module.register_forward_hook(hook)
    try:
        logits = forward_fn(image_tensor, prompt, original_hw)
    finally:
        handle.remove()
    return logits, cache["adapted"]


def forward_with_decoupled_head(
    model: torch.nn.Module,
    module_name: str,
    head: PromptDecoupledMaskHead,
    forward_fn,
    image_tensor: torch.Tensor,
    prompt: PromptInputs,
    original_hw: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    cache: dict[str, torch.Tensor] = {}
    module = dict(model.named_modules())[module_name]

    def hook(_module, _inputs, output):
        cache["activation"] = output

    handle = module.register_forward_hook(hook)
    try:
        forward_fn(image_tensor, prompt, original_hw)
    finally:
        handle.remove()
    return head(cache["activation"], original_hw), cache["activation"]


def evaluate(
    model: torch.nn.Module,
    module_name: str,
    adapter: torch.nn.Module,
    forward_fn,
    rows: list[dict[str, Any]],
    device: torch.device,
    *,
    decoupled_head: bool = False,
    output_index: int | None = None,
) -> dict[str, float]:
    adapter.eval()
    point_dice: list[float] = []
    repaired_dice: list[float] = []
    box_dice: list[float] = []
    gap_closed: list[float] = []
    with torch.inference_mode():
        for row in rows:
            image_np, image_tensor = load_rgb_image(row["image_path"])
            target_mask = load_binary_mask(row["mask_path"]).to(device)
            original_hw = image_np.shape[:2]
            box_prompt = make_box_prompt(row, original_hw)
            point_prompt = make_point_prompt(row, original_hw)
            point_logits = forward_fn(image_tensor, point_prompt, original_hw)
            box_logits = forward_fn(image_tensor, box_prompt, original_hw)
            if decoupled_head:
                repaired_logits, _ = forward_with_decoupled_head(model, module_name, adapter, forward_fn, image_tensor, point_prompt, original_hw)
            else:
                repaired_logits, _ = forward_with_adapter(
                    model,
                    module_name,
                    adapter,
                    forward_fn,
                    image_tensor,
                    point_prompt,
                    original_hw,
                    output_index=output_index,
                )
            p = dice_score(point_logits, target_mask, from_logits=True)
            b = dice_score(box_logits, target_mask, from_logits=True)
            r = dice_score(repaired_logits, target_mask, from_logits=True)
            point_dice.append(p)
            box_dice.append(b)
            repaired_dice.append(r)
            gap_closed.append((r - p) / max(b - p, 1e-8))
    return {
        "n": float(len(rows)),
        "point_dice": float(sum(point_dice) / max(len(point_dice), 1)),
        "box_dice": float(sum(box_dice) / max(len(box_dice), 1)),
        "repaired_point_dice": float(sum(repaired_dice) / max(len(repaired_dice), 1)),
        "gap_closed": float(sum(gap_closed) / max(len(gap_closed), 1)),
    }


def evaluate_by_dataset(
    model: torch.nn.Module,
    module_name: str,
    adapter: torch.nn.Module,
    forward_fn,
    rows: list[dict[str, Any]],
    device: torch.device,
    *,
    decoupled_head: bool = False,
    output_index: int | None = None,
) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["dataset"], []).append(row)
    return {
        dataset: evaluate(
            model,
            module_name,
            adapter,
            forward_fn,
            dataset_rows,
            device,
            decoupled_head=decoupled_head,
            output_index=output_index,
        )
        for dataset, dataset_rows in sorted(grouped.items())
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a deployable point-only prompt-routing adapter.")
    parser.add_argument("--checkpoint", default="work_dir/MedSAM/medsam_vit_b.pth")
    parser.add_argument("--counterfactuals", default="runs/prompt_routing_counterfactuals/high_gap_70_20.jsonl")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--variant", choices=sorted(VARIANT_TO_MODULE), default="causal_route")
    parser.add_argument("--eval-counterfactuals", nargs="*", default=[])
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--route-weight", type=float, default=1.0)
    parser.add_argument("--train-fraction", type=float, default=0.7)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-type", default="vit_b")
    parser.add_argument("--input-mode", choices=["medsam", "sam"], default="medsam")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    rows = load_rows(Path(args.counterfactuals), limit=args.limit, seed=args.seed)
    train_rows, val_rows, test_rows = split_rows(rows, args.train_fraction, args.val_fraction)
    module_name = VARIANT_TO_MODULE[args.variant]
    output_index = VARIANT_TO_OUTPUT_INDEX.get(args.variant)

    model = load_medsam(args.checkpoint, model_type=args.model_type, device=device)
    for param in model.parameters():
        param.requires_grad_(False)

    if args.variant.startswith("stable_sam_drp"):
        adapter: torch.nn.Module = DynamicRoutingAdapter(hidden_dim=256, rank=args.rank, dropout=0.05).to(device)
    elif args.variant.startswith("desam_pdmm"):
        adapter = PromptDecoupledMaskHead(hidden_dim=256, width=max(32, args.rank * 8), dropout=0.05).to(device)
    else:
        adapter = CausalRoutingAdapter(hidden_dim=256, rank=args.rank, dropout=0.05).to(device)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=1e-4)

    def forward_fn(image_tensor: torch.Tensor, prompts: PromptInputs, output_size: tuple[int, int]):
        return forward_medsam(model, image_tensor, prompts, output_size=output_size, input_mode=args.input_mode).logits

    metrics_path = output_dir / f"{args.variant}_metrics.jsonl"
    best_val = -1.0
    best_path = output_dir / f"{args.variant}_best.pt"
    with metrics_path.open("w", encoding="utf-8") as log_handle:
        for epoch in range(1, args.epochs + 1):
            adapter.train()
            random.Random(args.seed + epoch).shuffle(train_rows)
            losses: list[float] = []
            for step, row in enumerate(train_rows, start=1):
                image_np, image_tensor = load_rgb_image(row["image_path"])
                target_mask = load_binary_mask(row["mask_path"]).to(device)
                original_hw = image_np.shape[:2]
                box_prompt = make_box_prompt(row, original_hw)
                point_prompt = make_point_prompt(row, original_hw)

                with torch.inference_mode():
                    teacher_state = capture_module(
                        model,
                        module_name,
                        forward_fn,
                        image_tensor,
                        box_prompt,
                        original_hw,
                        output_index=output_index,
                    ).to(device)

                if args.variant.startswith("desam_pdmm"):
                    logits, adapted_state = forward_with_decoupled_head(model, module_name, adapter, forward_fn, image_tensor, point_prompt, original_hw)
                else:
                    logits, adapted_state = forward_with_adapter(
                        model,
                        module_name,
                        adapter,
                        forward_fn,
                        image_tensor,
                        point_prompt,
                        original_hw,
                        output_index=output_index,
                    )
                loss = segmentation_loss(logits, target_mask)
                if args.variant == "causal_route":
                    loss = loss + args.route_weight * (1.0 - F.cosine_similarity(adapted_state.flatten(1), teacher_state.flatten(1), dim=1)).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
                if step % 50 == 0:
                    print(f"[{args.variant}] epoch={epoch} step={step}/{len(train_rows)} loss={sum(losses[-50:]) / len(losses[-50:]):.4f}", flush=True)

            val_summary = evaluate(
                model,
                module_name,
                adapter,
                forward_fn,
                val_rows,
                device,
                decoupled_head=args.variant.startswith("desam_pdmm"),
                output_index=output_index,
            )
            record = {
                "variant": args.variant,
                "epoch": epoch,
                "train_loss": float(sum(losses) / max(len(losses), 1)),
                "val": val_summary,
            }
            log_handle.write(json.dumps(record) + "\n")
            log_handle.flush()
            print(json.dumps(record), flush=True)
            if val_summary["repaired_point_dice"] > best_val:
                best_val = val_summary["repaired_point_dice"]
                torch.save(
                    {
                        "variant": args.variant,
                        "module_name": module_name,
                        "adapter_class": adapter.__class__.__name__,
                        "adapter_state_dict": adapter.state_dict(),
                        "args": vars(args),
                        "val": val_summary,
                    },
                    best_path,
                )

    checkpoint = torch.load(best_path, map_location=device)
    adapter.load_state_dict(checkpoint["adapter_state_dict"])
    decoupled_head = args.variant.startswith("desam_pdmm")
    test_summary = evaluate(
        model,
        module_name,
        adapter,
        forward_fn,
        test_rows,
        device,
        decoupled_head=decoupled_head,
        output_index=output_index,
    )
    test_by_dataset = evaluate_by_dataset(
        model,
        module_name,
        adapter,
        forward_fn,
        test_rows,
        device,
        decoupled_head=decoupled_head,
        output_index=output_index,
    )
    external_eval = {}
    for eval_path in args.eval_counterfactuals:
        eval_rows = load_rows(Path(eval_path), limit=None, seed=args.seed)
        external_eval[eval_path] = {
            "pooled": evaluate(
                model,
                module_name,
                adapter,
                forward_fn,
                eval_rows,
                device,
                decoupled_head=decoupled_head,
                output_index=output_index,
            ),
            "by_dataset": evaluate_by_dataset(
                model,
                module_name,
                adapter,
                forward_fn,
                eval_rows,
                device,
                decoupled_head=decoupled_head,
                output_index=output_index,
            ),
        }
    summary = {
        "variant": args.variant,
        "module_name": module_name,
        "best_checkpoint": str(best_path),
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "n_test": len(test_rows),
        "test": test_summary,
        "test_by_dataset": test_by_dataset,
        "external_eval": external_eval,
    }
    (output_dir / f"{args.variant}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
