#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medsam_mica.paper_datasets import MODEL_ASSETS, download_model_asset


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the official MedSAM checkpoint used by the stage-1 paper pipeline.")
    parser.add_argument("--asset", default="medsam_vit_b", choices=sorted(MODEL_ASSETS.keys()))
    parser.add_argument("--output-path", default="work_dir/MedSAM/medsam_vit_b.pth")
    parser.add_argument("--output-manifest", default="work_dir/MedSAM/checkpoint_manifest.json")
    args = parser.parse_args()

    manifest = download_model_asset(args.asset, args.output_path)
    output_manifest = Path(args.output_manifest)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with output_manifest.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(f"Wrote checkpoint manifest to {output_manifest}")


if __name__ == "__main__":
    main()
