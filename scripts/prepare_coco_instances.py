#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pycocotools.coco import COCO


def center_point(mask: np.ndarray) -> list[int]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return [0, 0]
    centroid = np.array([xs.mean(), ys.mean()])
    coords = np.stack([xs, ys], axis=1)
    idx = int(np.argmin(np.sum((coords - centroid) ** 2, axis=1)))
    return [int(coords[idx, 0]), int(coords[idx, 1])]


def negative_point(mask: np.ndarray, bbox_xyxy: list[int]) -> list[int]:
    h, w = mask.shape
    x0, y0, x1, y1 = bbox_xyxy
    candidates = [
        (max(0, x0 - 5), max(0, y0 - 5)),
        (min(w - 1, x1 + 5), max(0, y0 - 5)),
        (max(0, x0 - 5), min(h - 1, y1 + 5)),
        (min(w - 1, x1 + 5), min(h - 1, y1 + 5)),
        (0, 0),
        (w - 1, 0),
        (0, h - 1),
        (w - 1, h - 1),
    ]
    for x, y in candidates:
        if mask[y, x] == 0:
            return [int(x), int(y)]
    ys, xs = np.where(mask == 0)
    if len(xs) == 0:
        return [0, 0]
    return [int(xs[0]), int(ys[0])]


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert COCO instance annotations into the MedSAM-MICA metadata format.")
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--annotations-json", required=True)
    parser.add_argument("--output-root", default="data/processed/coco_val2017_instances")
    parser.add_argument("--max-instances", type=int, default=2000)
    parser.add_argument("--min-area", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    output_root = Path(args.output_root)
    mask_dir = output_root / "masks"
    image_dir = output_root / "images"
    mask_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    coco = COCO(args.annotations_json)
    ann_ids = coco.getAnnIds(iscrowd=False)
    anns = coco.loadAnns(ann_ids)
    anns = [ann for ann in anns if float(ann.get("area", 0.0)) >= args.min_area and len(ann.get("bbox", [])) == 4]
    random.Random(args.seed).shuffle(anns)
    categories = {cat["id"]: cat["name"] for cat in coco.loadCats(coco.getCatIds())}

    rows = []
    seen_images: dict[int, Path] = {}
    for ann in anns:
        if len(rows) >= args.max_instances:
            break
        img = coco.loadImgs([ann["image_id"]])[0]
        source_image = Path(args.images_dir) / img["file_name"]
        if not source_image.exists():
            continue
        mask = coco.annToMask(ann).astype(np.uint8)
        if mask.sum() < args.min_area:
            continue
        x, y, w, h = ann["bbox"]
        bbox = [int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h))]
        bbox[0] = max(0, min(bbox[0], img["width"] - 1))
        bbox[2] = max(0, min(bbox[2], img["width"] - 1))
        bbox[1] = max(0, min(bbox[1], img["height"] - 1))
        bbox[3] = max(0, min(bbox[3], img["height"] - 1))
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue
        if ann["image_id"] not in seen_images:
            copied_image = image_dir / img["file_name"]
            if not copied_image.exists():
                Image.open(source_image).convert("RGB").save(copied_image)
            seen_images[ann["image_id"]] = copied_image
        sample_id = f"coco_{ann['image_id']}_ann_{ann['id']}"
        mask_path = mask_dir / f"{sample_id}.png"
        cv2.imwrite(str(mask_path), mask * 255)
        rows.append(
            {
                "dataset": output_root.name,
                "split": "val2017",
                "sample_id": sample_id,
                "case_id": str(ann["image_id"]),
                "modality": "natural",
                "anatomy": categories.get(ann["category_id"], str(ann["category_id"])),
                "label_id": int(ann["category_id"]),
                "image_path": str(seen_images[ann["image_id"]]),
                "mask_path": str(mask_path),
                "box_xyxy": bbox,
                "point_xy": center_point(mask),
                "negative_point_xy": negative_point(mask, bbox),
                "area": int(mask.sum()),
            }
        )

    metadata = output_root / "metadata.jsonl"
    with metadata.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    summary = {"dataset": output_root.name, "n_instances": len(rows), "n_images": len(seen_images), "metadata": str(metadata)}
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

