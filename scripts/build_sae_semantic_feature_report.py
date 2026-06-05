#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image, ImageDraw


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


DEFAULT_FEATURE_CARDS = [
    {
        "feature_index": 1960,
        "semantic_tag": "CT liver foreground / box-induced routing",
        "claim_type": "anatomy-suggestive",
        "preferred_examples": "box",
        "preferred_dataset": "flare22_ct",
        "preferred_anatomy": "liver",
    },
    {
        "feature_index": 749,
        "semantic_tag": "CT vessel / box-route feature",
        "claim_type": "anatomy-suggestive + prompt-routing",
        "preferred_examples": "box",
        "preferred_dataset": "flare22_ct",
        "preferred_anatomy": "aorta",
    },
    {
        "feature_index": 3153,
        "semantic_tag": "ultrasound LV endocardium / box-induced routing",
        "claim_type": "modality/anatomy-suggestive",
        "preferred_examples": "box",
        "preferred_dataset": "camus_us",
        "preferred_anatomy": "left_ventricle_endocardium",
    },
    {
        "feature_index": 424,
        "semantic_tag": "endoscopy polyp / box-induced routing",
        "claim_type": "modality/anatomy-suggestive",
        "preferred_examples": "box",
        "preferred_dataset": "kvasir_seg_endoscopy",
        "preferred_anatomy": "polyp",
    },
    {
        "feature_index": 612,
        "semantic_tag": "MRI hippocampus-small-structure routing",
        "claim_type": "modality/anatomy-suggestive",
        "preferred_examples": "box",
        "preferred_dataset": "msd_hippocampus_mri",
        "preferred_anatomy": "hippocampus",
    },
    {
        "feature_index": 1246,
        "semantic_tag": "MRI prostate / point-failure routing",
        "claim_type": "anatomy-suggestive + prompt-routing",
        "preferred_examples": "point",
        "preferred_dataset": "msd_prostate_mri",
        "preferred_anatomy": "prostate",
    },
    {
        "feature_index": 2529,
        "semantic_tag": "CT kidney point-active failure",
        "claim_type": "prompt-routing",
        "preferred_examples": "point",
        "preferred_dataset": "flare22_ct",
        "preferred_anatomy": "left_kidney",
    },
    {
        "feature_index": 338,
        "semantic_tag": "endoscopy polyp point-active failure",
        "claim_type": "modality/anatomy-suggestive + prompt-routing",
        "preferred_examples": "point",
        "preferred_dataset": "kvasir_seg_endoscopy",
        "preferred_anatomy": "polyp",
    },
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_atlas_csv(path: Path) -> dict[int, dict[str, Any]]:
    output: dict[int, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            feature_index = int(row["feature_index"])
            output[feature_index] = row
    return output


def numeric(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def normalize_image(array: np.ndarray) -> np.ndarray:
    arr = array.astype(np.float32)
    if arr.max() > 1.5:
        arr /= 255.0
    return np.clip(arr, 0.0, 1.0)


def load_image(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def load_mask(path: Path) -> np.ndarray:
    arr = np.asarray(Image.open(path).convert("L"))
    return arr > 0


def overlay_mask_and_prompt(row: dict[str, Any], repo_root: Path) -> np.ndarray:
    image = normalize_image(load_image(repo_root / row["image_path"]))
    mask = load_mask(repo_root / row["mask_path"])
    out = image.copy()
    green = np.asarray([0.05, 0.85, 0.25], dtype=np.float32)
    out[mask] = 0.62 * out[mask] + 0.38 * green

    pil = Image.fromarray((out * 255).astype(np.uint8))
    draw = ImageDraw.Draw(pil)
    x0, y0, x1, y1 = [int(v) for v in row["box_xyxy"]]
    draw.rectangle([x0, y0, x1, y1], outline=(0, 200, 255), width=2)
    px, py = [int(v) for v in row["point_xy"]]
    nx, ny = [int(v) for v in row.get("negative_point_xy", row["point_xy"])]
    r = 3
    draw.ellipse([px - r, py - r, px + r, py + r], fill=(255, 60, 50), outline=(255, 255, 255))
    draw.ellipse([nx - r, ny - r, nx + r, ny + r], fill=(255, 220, 50), outline=(40, 40, 40))
    return np.asarray(pil)


def counter_summary(examples: list[dict[str, Any]], key: str) -> tuple[str, float, str]:
    values = [str(example.get(key, "")) for example in examples if example.get(key, "") != ""]
    if not values:
        return "", 0.0, ""
    counts = Counter(values)
    top, count = counts.most_common(1)[0]
    summary = ", ".join(f"{name}:{value}" for name, value in counts.most_common(4))
    return top, count / max(len(values), 1), summary


def choose_examples(
    feature_block: dict[str, Any],
    card: dict[str, Any],
    row_by_sample: dict[str, dict[str, Any]],
    *,
    n_examples: int,
) -> list[dict[str, Any]]:
    preferred = card.get("preferred_examples", "any")
    keys = {
        "box": ["top_box_examples", "top_any_examples", "top_point_examples"],
        "point": ["top_point_examples", "top_any_examples", "top_box_examples"],
        "any": ["top_any_examples", "top_box_examples", "top_point_examples"],
    }.get(preferred, ["top_any_examples", "top_box_examples", "top_point_examples"])

    preferred_dataset = card.get("preferred_dataset")
    preferred_anatomy = card.get("preferred_anatomy")

    def matches_card(row: dict[str, Any]) -> bool:
        if preferred_dataset and row.get("dataset") != preferred_dataset:
            return False
        if preferred_anatomy and row.get("anatomy") != preferred_anatomy:
            return False
        return True

    candidates: list[dict[str, Any]] = []
    fallback: list[dict[str, Any]] = []
    used: set[str] = set()
    selected: list[dict[str, Any]] = []
    for key in keys:
        for example in feature_block.get(key, []):
            sample_id = example.get("sample_id")
            if not sample_id or sample_id in used or sample_id not in row_by_sample:
                continue
            row = dict(row_by_sample[sample_id])
            row["atlas_activation"] = example.get("activation")
            row["atlas_prompt_type"] = example.get("prompt_type")
            used.add(sample_id)
            if matches_card(row):
                candidates.append(row)
            else:
                fallback.append(row)
    selected = candidates[:n_examples]
    if len(selected) < n_examples:
        selected.extend(fallback[: n_examples - len(selected)])
    return selected


def card_row(
    feature_index: int,
    card: dict[str, Any],
    atlas_row: dict[str, Any],
    examples: list[dict[str, Any]],
) -> dict[str, Any]:
    top_dataset, dataset_purity, dataset_counts = counter_summary(examples, "dataset")
    top_modality, modality_purity, modality_counts = counter_summary(examples, "modality")
    top_anatomy, anatomy_purity, anatomy_counts = counter_summary(examples, "anatomy")
    prompt_type, prompt_purity, prompt_counts = counter_summary(examples, "atlas_prompt_type")
    return {
        "feature_index": feature_index,
        "semantic_tag": card["semantic_tag"],
        "claim_type": card["claim_type"],
        "preferred_examples": card["preferred_examples"],
        "rank": atlas_row.get("rank", ""),
        "delta_box_minus_point": atlas_row.get("delta_box_minus_point", ""),
        "abs_delta_box_point": atlas_row.get("abs_delta_box_point", ""),
        "top_modality_atlas": atlas_row.get("top_modality", ""),
        "top_modality_z": atlas_row.get("top_modality_z", ""),
        "top_dataset_atlas": atlas_row.get("top_dataset", ""),
        "top_anatomy_atlas": atlas_row.get("top_anatomy", ""),
        "top_anatomy_z": atlas_row.get("top_anatomy_z", ""),
        "top_dataset_examples": top_dataset,
        "dataset_purity": f"{dataset_purity:.3f}",
        "dataset_counts": dataset_counts,
        "top_modality_examples": top_modality,
        "modality_purity": f"{modality_purity:.3f}",
        "modality_counts": modality_counts,
        "top_anatomy_examples": top_anatomy,
        "anatomy_purity": f"{anatomy_purity:.3f}",
        "anatomy_counts": anatomy_counts,
        "top_prompt_examples": prompt_type,
        "prompt_purity": f"{prompt_purity:.3f}",
        "prompt_counts": prompt_counts,
        "n_examples": len(examples),
    }


def render_top_examples_pdf(
    output_pdf: Path,
    selected: list[tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]],
    *,
    examples_per_feature: int,
    repo_root: Path,
) -> None:
    n_rows = len(selected)
    n_cols = 1 + examples_per_feature
    fig_w = 2.2 + 2.05 * examples_per_feature
    fig_h = 1.72 * n_rows
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), constrained_layout=True)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_index, (card, atlas_row, examples) in enumerate(selected):
        feature_index = int(card["feature_index"])
        text_ax = axes[row_index, 0]
        text_ax.axis("off")
        delta = numeric(atlas_row, "delta_box_minus_point")
        top_modality = atlas_row.get("top_modality", "")
        top_anatomy = atlas_row.get("top_anatomy", "")
        text = (
            f"f{feature_index}\\n"
            f"{card['semantic_tag']}\\n"
            f"{card['claim_type']}\\n"
            f"rank {atlas_row.get('rank', '')}, Δbox-point {delta:+.3f}\\n"
            f"atlas: {top_modality}, {top_anatomy}"
        )
        text_ax.text(0.02, 0.5, text, ha="left", va="center", fontsize=7.6, wrap=True)
        for col in range(examples_per_feature):
            ax = axes[row_index, col + 1]
            ax.axis("off")
            if col >= len(examples):
                continue
            example = examples[col]
            ax.imshow(overlay_mask_and_prompt(example, repo_root))
            title = (
                f"{example.get('dataset', '')}\\n"
                f"{example.get('anatomy', '')} | "
                f"{example.get('atlas_prompt_type', '')} | "
                f"a={float(example.get('atlas_activation') or 0):.2f}"
            )
            ax.set_title(title, fontsize=6.6, pad=2)

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(output_pdf) as pdf:
        pdf.savefig(fig)
    png_path = output_pdf.with_suffix(".png")
    fig.savefig(png_path, dpi=260)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build reviewer-facing semantic cards for bottleneck SAE features."
    )
    parser.add_argument("--atlas-csv", required=True)
    parser.add_argument("--top-examples", required=True)
    parser.add_argument("--counterfactuals", default="runs/prompt_routing_counterfactuals/all_pairs.jsonl")
    parser.add_argument("--output-dir", default="runs/prompt_routing_feature_atlas/bottleneck_exact_9620552")
    parser.add_argument("--paper-figures-dir", default=None)
    parser.add_argument("--examples-per-feature", type=int, default=4)
    parser.add_argument("--feature-indices", nargs="*", type=int, default=None)
    args = parser.parse_args()

    atlas = load_atlas_csv(Path(args.atlas_csv))
    examples_by_feature = json.load(open(args.top_examples, "r", encoding="utf-8"))
    counterfactual_rows = load_jsonl(Path(args.counterfactuals))
    row_by_sample = {row["sample_id"]: row for row in counterfactual_rows}

    cards = DEFAULT_FEATURE_CARDS
    if args.feature_indices:
        selected_indices = set(args.feature_indices)
        cards = [card for card in DEFAULT_FEATURE_CARDS if int(card["feature_index"]) in selected_indices]
        for feature_index in args.feature_indices:
            if all(int(card["feature_index"]) != feature_index for card in cards):
                cards.append(
                    {
                        "feature_index": feature_index,
                        "semantic_tag": "reviewer-selected feature",
                        "claim_type": "candidate",
                        "preferred_examples": "any",
                    }
                )

    selected: list[tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]] = []
    summary_rows: list[dict[str, Any]] = []
    selected_json: list[dict[str, Any]] = []
    for card in cards:
        feature_index = int(card["feature_index"])
        atlas_row = atlas.get(feature_index)
        feature_block = examples_by_feature.get(str(feature_index))
        if atlas_row is None or feature_block is None:
            print(f"[semantic-cards] skipping missing feature {feature_index}", flush=True)
            continue
        examples = choose_examples(
            feature_block,
            card,
            row_by_sample,
            n_examples=args.examples_per_feature,
        )
        if not examples:
            print(f"[semantic-cards] no examples matched feature {feature_index}", flush=True)
            continue
        selected.append((card, atlas_row, examples))
        summary_rows.append(card_row(feature_index, card, atlas_row, examples))
        selected_json.append(
            {
                "card": card,
                "atlas": atlas_row,
                "examples": [
                    {
                        "sample_id": example.get("sample_id"),
                        "dataset": example.get("dataset"),
                        "modality": example.get("modality"),
                        "anatomy": example.get("anatomy"),
                        "label_id": example.get("label_id"),
                        "atlas_activation": example.get("atlas_activation"),
                        "atlas_prompt_type": example.get("atlas_prompt_type"),
                        "image_path": example.get("image_path"),
                        "mask_path": example.get("mask_path"),
                        "box_xyxy": example.get("box_xyxy"),
                        "point_xy": example.get("point_xy"),
                        "negative_point_xy": example.get("negative_point_xy"),
                        "box_dice": example.get("box_dice"),
                        "point_dice": example.get("point_dice"),
                        "prompt_routing_gap": example.get("prompt_routing_gap"),
                    }
                    for example in examples
                ],
            }
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "layer0_image_to_token_attn_out_semantic_feature_cards.csv"
    json_path = output_dir / "layer0_image_to_token_attn_out_semantic_feature_cards.json"
    examples_json_path = output_dir / "layer0_image_to_token_attn_out_semantic_feature_examples.json"
    pdf_path = output_dir / "layer0_image_to_token_attn_out_semantic_top_examples.pdf"

    if summary_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(summary_rows, handle, indent=2)
        with examples_json_path.open("w", encoding="utf-8") as handle:
            json.dump(selected_json, handle, indent=2)
    render_top_examples_pdf(
        pdf_path,
        selected,
        examples_per_feature=args.examples_per_feature,
        repo_root=REPO_ROOT,
    )
    print(f"[semantic-cards] wrote {csv_path}")
    print(f"[semantic-cards] wrote {json_path}")
    print(f"[semantic-cards] wrote {examples_json_path}")
    print(f"[semantic-cards] wrote {pdf_path}")

    if args.paper_figures_dir is not None:
        paper_dir = Path(args.paper_figures_dir)
        paper_dir.mkdir(parents=True, exist_ok=True)
        paper_pdf = paper_dir / "fig_sae_semantic_top_examples.pdf"
        paper_png = paper_dir / "fig_sae_semantic_top_examples.png"
        paper_pdf.write_bytes(pdf_path.read_bytes())
        paper_png.write_bytes(pdf_path.with_suffix(".png").read_bytes())
        print(f"[semantic-cards] copied paper figure to {paper_pdf}")


if __name__ == "__main__":
    main()
