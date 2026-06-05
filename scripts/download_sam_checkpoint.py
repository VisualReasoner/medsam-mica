#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import certifi
import requests


ASSETS = {
    "sam_vit_b": {
        "url": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
        "filename": "sam_vit_b_01ec64.pth",
    },
    "sam_vit_l": {
        "url": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",
        "filename": "sam_vit_l_0b3195.pth",
    },
    "sam_vit_h": {
        "url": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
        "filename": "sam_vit_h_4b8939.pth",
    },
}


def download(url: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and output_path.stat().st_size > 0:
        print(f"[download] exists: {output_path} ({output_path.stat().st_size} bytes)")
        return
    tmp_path = output_path.with_suffix(output_path.suffix + ".part")
    print(f"[download] {url} -> {output_path}", flush=True)
    with requests.get(url, stream=True, timeout=120, verify=certifi.where()) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", "0") or "0")
        received = 0
        with tmp_path.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                handle.write(chunk)
                received += len(chunk)
                if total:
                    print(f"[download] {output_path.name}: {received / total:.1%} ({received}/{total} bytes)", end="\r", flush=True)
    tmp_path.replace(output_path)
    print(f"\n[download] complete: {output_path} ({output_path.stat().st_size} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official Segment Anything checkpoints.")
    parser.add_argument("--asset", choices=sorted(ASSETS), default="sam_vit_b")
    parser.add_argument("--output-path", default=None)
    args = parser.parse_args()

    spec = ASSETS[args.asset]
    output_path = Path(args.output_path) if args.output_path else Path("work_dir/SAM") / spec["filename"]
    download(spec["url"], output_path)


if __name__ == "__main__":
    main()
