#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
from PIL import Image


ROWS = [
    ("CT", "flare22_ct"),
    ("MRI", "msd_hippocampus_mri"),
    ("US", "camus_us"),
    ("End", "kvasir_seg_endoscopy"),
    ("COCO", "coco_natural"),
]

COLUMNS = [
    ("Input + prompts", "input_prompt.png"),
    ("Box feature", "box_feature.png"),
    ("Point feature", "point_feature.png"),
    ("SAE Top-50", "sae_top50_mask_feature.png"),
]


def load_panel(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    side = max(image.size)
    canvas = Image.new("RGB", (side, side), (255, 255, 255))
    canvas.paste(image, ((side - image.size[0]) // 2, (side - image.size[1]) // 2))
    image = canvas.resize((768, 768), Image.Resampling.LANCZOS)
    return np.asarray(image).astype(np.float32) / 255.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble medical + COCO SAE spatial-prior feature panels.")
    parser.add_argument(
        "--panel-root",
        default="/home/xy274/scratch_pi_xl693/xy274/PaperOrchestra/workspace_medsam_mica/figure_assets/sae_bottleneck_clean_panels",
    )
    parser.add_argument(
        "--output-pdf",
        default="/home/xy274/scratch_pi_xl693/xy274/PaperOrchestra/workspace_medsam_mica/figures/fig_sae_spatial_prior_features_plus_coco.pdf",
    )
    parser.add_argument(
        "--output-png",
        default="/home/xy274/scratch_pi_xl693/xy274/PaperOrchestra/workspace_medsam_mica/figures/fig_sae_spatial_prior_features_plus_coco.png",
    )
    args = parser.parse_args()

    panel_root = Path(args.panel_root)
    n_rows = len(ROWS)
    n_cols = len(COLUMNS)
    fig = plt.figure(figsize=(8.8, 1.95 * n_rows))
    grid = fig.add_gridspec(n_rows, n_cols, wspace=0.035, hspace=0.055)

    for row_idx, (row_label, folder) in enumerate(ROWS):
        for col_idx, (col_label, filename) in enumerate(COLUMNS):
            ax = fig.add_subplot(grid[row_idx, col_idx])
            ax.imshow(load_panel(panel_root / folder / filename))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row_idx == 0:
                ax.set_title(col_label, fontsize=11.0, pad=6, weight="semibold")
            if col_idx == 0:
                ax.set_ylabel(row_label, fontsize=10.5, rotation=0, labelpad=28, va="center", weight="semibold")

    cbar_ax = fig.add_axes([0.972, 0.16, 0.012, 0.68])
    sm = ScalarMappable(norm=Normalize(vmin=0.0, vmax=1.0), cmap="turbo")
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_ticks([0.0, 0.5, 1.0])
    cbar.set_label("feature magnitude", fontsize=8.5, labelpad=4)
    cbar.ax.tick_params(labelsize=7.5, length=2)

    fig.subplots_adjust(left=0.088, right=0.955, top=0.94, bottom=0.02)
    output_pdf = Path(args.output_pdf)
    output_png = Path(args.output_png)
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_pdf, bbox_inches="tight")
    fig.savefig(output_png, dpi=340, bbox_inches="tight")
    plt.close(fig)
    print(f"[plus-coco] wrote {output_pdf}")
    print(f"[plus-coco] wrote {output_png}")


if __name__ == "__main__":
    main()
