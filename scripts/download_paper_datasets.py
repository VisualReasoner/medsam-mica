#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medsam_mica.paper_datasets import DATASET_SPECS, STAGE1_EXACT_PLAN, download_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public datasets for the Med-MICA paper pipeline.")
    parser.add_argument("--raw-root", default="data/raw")
    parser.add_argument("--datasets", nargs="+", default=STAGE1_EXACT_PLAN, choices=sorted(DATASET_SPECS.keys()))
    parser.add_argument("--output-manifest", default="data/raw/download_manifest.json")
    args = parser.parse_args()

    manifest = []
    for dataset_name in args.datasets:
        manifest.append(download_dataset(dataset_name, args.raw_root))

    output_path = Path(args.output_manifest)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(f"Wrote download manifest to {output_path}")


if __name__ == "__main__":
    main()
