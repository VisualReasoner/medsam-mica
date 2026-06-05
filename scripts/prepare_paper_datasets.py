#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medsam_mica.paper_datasets import DATASET_SPECS, STAGE1_EXACT_PLAN, prepare_stage1_plan


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare public paper datasets into unified MedSAM slice format.")
    parser.add_argument("--raw-root", default="data/raw")
    parser.add_argument("--processed-root", default="data/processed")
    parser.add_argument("--datasets", nargs="+", default=STAGE1_EXACT_PLAN, choices=sorted(DATASET_SPECS.keys()))
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--max-slices-per-case", type=int, default=None)
    parser.add_argument("--output-manifest", default="data/processed/stage1_manifest.json")
    args = parser.parse_args()

    manifest = prepare_stage1_plan(
        args.raw_root,
        args.processed_root,
        dataset_names=args.datasets,
        max_cases=args.max_cases,
        max_slices_per_case=args.max_slices_per_case,
    )
    output_path = Path(args.output_manifest)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(f"Wrote processed manifest to {output_path}")


if __name__ == "__main__":
    main()
