#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import nibabel as nib
import SimpleITK as sitk

from build_3d_volume_manifest import DATASET_SPECS, iter_images, strip_nii_gz


def foreground_labels(label_path: Path) -> list[dict[str, Any]]:
    label = sitk.GetArrayFromImage(sitk.ReadImage(str(label_path)))
    values, counts = np.unique(label, return_counts=True)
    rows = []
    for value, count in zip(values, counts):
        value = int(value)
        if value == 0:
            continue
        rows.append({"label_index": value, "voxel_count": int(count)})
    return sorted(rows, key=lambda row: row["voxel_count"], reverse=True)


def ensure_scalar_nifti(image_path: Path, scalar_root: Path, image_channel: int) -> tuple[Path, dict[str, Any]]:
    image = nib.load(str(image_path))
    data = np.asarray(image.get_fdata())
    meta: dict[str, Any] = {
        "source_image_path": str(image_path),
        "source_image_shape": list(data.shape),
        "image_channel": None,
    }
    if data.ndim <= 3:
        return image_path, meta

    if data.ndim != 4:
        raise ValueError(f"Unsupported image dimension for {image_path}: {data.shape}")
    if image_channel < 0 or image_channel >= data.shape[-1]:
        raise ValueError(f"Requested channel {image_channel} but {image_path} has shape {data.shape}")

    scalar_root.mkdir(parents=True, exist_ok=True)
    output_path = scalar_root / f"{strip_nii_gz(image_path)}_ch{image_channel}.nii.gz"
    scalar = data[..., image_channel]
    nib.save(nib.Nifti1Image(scalar.astype(np.float32), image.affine, image.header), str(output_path))
    meta["image_channel"] = image_channel
    meta["scalar_image_path"] = str(output_path)
    return output_path, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build target-specific 3D NIfTI manifest rows for promptable 3D SAM evaluation.")
    parser.add_argument("--raw-root", default="data/raw")
    parser.add_argument("--output-jsonl", default="runs/three_d/target_manifest.jsonl")
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_SPECS))
    parser.add_argument("--max-cases-per-dataset", type=int, default=4)
    parser.add_argument("--max-targets-per-case", type=int, default=1)
    parser.add_argument("--scalar-image-root", default="runs/three_d/scalar_images")
    parser.add_argument("--image-channel", type=int, default=0)
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    scalar_root = Path(args.scalar_image_root)
    rows: list[dict[str, Any]] = []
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
            scalar_image_path, image_meta = ensure_scalar_nifti(image_path, scalar_root / dataset, args.image_channel)
            labels = foreground_labels(label_path)
            for target in labels[: args.max_targets_per_case]:
                rows.append(
                    {
                        "dataset": dataset,
                        "modality": spec["modality"],
                        "case_id": label_stem,
                        "image_path": str(scalar_image_path),
                        **image_meta,
                        "label_path": str(label_path),
                        "label_index": target["label_index"],
                        "label_voxel_count": target["voxel_count"],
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
        "n_targets": len(rows),
        "datasets": args.datasets,
        "max_cases_per_dataset": args.max_cases_per_dataset,
        "max_targets_per_case": args.max_targets_per_case,
        "image_channel_for_4d_inputs": args.image_channel,
        "scalar_image_root": str(scalar_root),
    }
    summary_path = output_jsonl.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
