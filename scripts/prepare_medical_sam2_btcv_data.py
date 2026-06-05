#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def normalize_slice(slice_2d: np.ndarray) -> np.ndarray:
    arr = slice_2d.astype(np.float32)
    lo, hi = np.percentile(arr, [1, 99])
    arr = np.clip(arr, lo, hi)
    arr = (arr - arr.min()) / max(float(arr.max() - arr.min()), 1e-8)
    return (arr * 255).astype(np.uint8)


def convert_case(row: dict, output_root: Path, mode: str, *, max_frames: int | None) -> dict:
    image = sitk.GetArrayFromImage(sitk.ReadImage(row["image_path"]))
    label = sitk.GetArrayFromImage(sitk.ReadImage(row["label_path"])).astype(np.int16)
    if image.ndim == 4:
        image = image[..., 0]
    if image.shape != label.shape:
        raise ValueError(f"Shape mismatch for {row['case_id']}: image={image.shape}, label={label.shape}")

    nonempty = [idx for idx in range(label.shape[0]) if np.any(label[idx] > 0)]
    if not nonempty:
        raise ValueError(f"No foreground labels for {row['case_id']}")
    if max_frames is not None and len(nonempty) > max_frames:
        # Uniformly sample a contiguous-ish subset while preserving volume coverage.
        indices = np.linspace(0, len(nonempty) - 1, max_frames).round().astype(int)
        nonempty = [nonempty[int(i)] for i in indices]

    safe_case = f"{row['dataset']}__{row['case_id']}".replace("/", "_")
    image_dir = output_root / mode / "image" / safe_case
    mask_dir = output_root / mode / "mask" / safe_case
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    for out_idx, slice_idx in enumerate(nonempty):
        gray = normalize_slice(image[slice_idx])
        rgb = np.repeat(gray[..., None], 3, axis=-1)
        Image.fromarray(rgb).save(image_dir / f"{out_idx}.jpg", quality=95)
        np.save(mask_dir / f"{out_idx}.npy", label[slice_idx].astype(np.int16))

    return {
        **row,
        "medical_sam2_case": safe_case,
        "mode": mode,
        "n_frames": len(nonempty),
        "source_slice_min": int(min(nonempty)),
        "source_slice_max": int(max(nonempty)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert raw NIfTI volume manifest to Medical-SAM2 BTCV-style JPG/NPY folders.")
    parser.add_argument("--manifest", default="runs/three_d/volume_manifest_eval.jsonl")
    parser.add_argument("--output-root", default="runs/three_d/medical_sam2_btcv")
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=32)
    args = parser.parse_args()

    rows = load_jsonl(Path(args.manifest))
    if args.max_cases is not None:
        rows = rows[: args.max_cases]
    output_root = Path(args.output_root)
    converted = []
    for row in rows:
        # Use the same cases for both modes so the external validation loader is satisfied.
        converted.append(convert_case(row, output_root, "Training", max_frames=args.max_frames))
        converted.append(convert_case(row, output_root, "Test", max_frames=args.max_frames))
        print(f"[medical-sam2-data] converted {row['dataset']} {row['case_id']}", flush=True)

    manifest_path = output_root / "converted_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for row in converted:
            handle.write(json.dumps(row) + "\n")
    summary = {
        "output_root": str(output_root),
        "manifest": str(manifest_path),
        "n_rows": len(converted),
        "n_unique_cases": len(rows),
        "max_frames": args.max_frames,
    }
    with (output_root / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
