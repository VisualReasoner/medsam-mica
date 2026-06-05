#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable


DATASET_SPECS = {
    "flare22_ct": {
        "modality": "CT",
        "image_dir": "flare22_ct/FLARE22Train/images",
        "label_dir": "flare22_ct/FLARE22Train/labels",
        "image_suffix": "_0000.nii.gz",
        "label_suffix": ".nii.gz",
        "label_from_stem": lambda stem: stem.replace("_0000", ""),
    },
    "msd_liver_ct": {
        "modality": "CT",
        "image_dir": "msd_liver_ct/Task03_Liver/imagesTr",
        "label_dir": "msd_liver_ct/Task03_Liver/labelsTr",
        "image_suffix": ".nii.gz",
        "label_suffix": ".nii.gz",
        "label_from_stem": lambda stem: stem,
    },
    "msd_heart_mri": {
        "modality": "MRI",
        "image_dir": "msd_heart_mri/Task02_Heart/imagesTr",
        "label_dir": "msd_heart_mri/Task02_Heart/labelsTr",
        "image_suffix": ".nii.gz",
        "label_suffix": ".nii.gz",
        "label_from_stem": lambda stem: stem,
    },
    "msd_prostate_mri": {
        "modality": "MRI",
        "image_dir": "msd_prostate_mri/Task05_Prostate/imagesTr",
        "label_dir": "msd_prostate_mri/Task05_Prostate/labelsTr",
        "image_suffix": ".nii.gz",
        "label_suffix": ".nii.gz",
        "label_from_stem": lambda stem: stem,
    },
    "msd_hippocampus_mri": {
        "modality": "MRI",
        "image_dir": "msd_hippocampus_mri/Task04_Hippocampus/imagesTr",
        "label_dir": "msd_hippocampus_mri/Task04_Hippocampus/labelsTr",
        "image_suffix": ".nii.gz",
        "label_suffix": ".nii.gz",
        "label_from_stem": lambda stem: stem,
    },
}


def iter_images(image_dir: Path) -> Iterable[Path]:
    for path in sorted(image_dir.glob("*.nii.gz")):
        if path.name.startswith("._"):
            continue
        yield path


def strip_nii_gz(path: Path) -> str:
    name = path.name
    if name.endswith(".nii.gz"):
        return name[:-7]
    return path.stem


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a manifest of raw 3D NIfTI image/label pairs for 3D SAM baselines.")
    parser.add_argument("--raw-root", default="data/raw")
    parser.add_argument("--output-jsonl", default="runs/three_d/volume_manifest.jsonl")
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_SPECS))
    parser.add_argument("--max-cases-per-dataset", type=int, default=8)
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    rows: list[dict] = []
    for dataset in args.datasets:
        spec = DATASET_SPECS[dataset]
        image_dir = raw_root / spec["image_dir"]
        label_dir = raw_root / spec["label_dir"]
        count = 0
        for image_path in iter_images(image_dir):
            stem = strip_nii_gz(image_path)
            label_stem = spec["label_from_stem"](stem)
            label_path = label_dir / f"{label_stem}{spec['label_suffix']}"
            if not label_path.exists():
                continue
            rows.append(
                {
                    "dataset": dataset,
                    "modality": spec["modality"],
                    "case_id": label_stem,
                    "image_path": str(image_path),
                    "label_path": str(label_path),
                }
            )
            count += 1
            if args.max_cases_per_dataset is not None and count >= args.max_cases_per_dataset:
                break

    output_jsonl = Path(args.output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    summary = {
        "output_jsonl": str(output_jsonl),
        "n_cases": len(rows),
        "datasets": args.datasets,
        "max_cases_per_dataset": args.max_cases_per_dataset,
    }
    summary_path = output_jsonl.with_suffix(".summary.json")
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
