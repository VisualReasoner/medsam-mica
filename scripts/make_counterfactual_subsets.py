#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Callable


def load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_balanced(rows: list[dict], output_path: Path, *, per_dataset: int, rng: random.Random, predicate: Callable[[dict], bool]) -> dict:
    by_dataset: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if predicate(row):
            by_dataset[row["dataset"]].append(row)
    selected = []
    counts = {}
    for dataset, group in sorted(by_dataset.items()):
        shuffled = list(group)
        rng.shuffle(shuffled)
        chosen = shuffled[:per_dataset]
        counts[dataset] = len(chosen)
        selected.extend(chosen)
    rng.shuffle(selected)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps(row) + "\n")
    return {"path": str(output_path), "n": len(selected), "counts": counts}


def main() -> None:
    parser = argparse.ArgumentParser(description="Create balanced all/high-gap/point-success counterfactual subsets.")
    parser.add_argument("--all-pairs", default="runs/prompt_routing_counterfactuals/all_pairs.jsonl")
    parser.add_argument("--output-dir", default="runs/prompt_routing_counterfactuals/subsets")
    parser.add_argument("--per-dataset", type=int, default=100)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    rows = load_rows(Path(args.all_pairs))
    rng = random.Random(args.seed)
    output_dir = Path(args.output_dir)
    specs = {
        "all_random": lambda row: True,
        "high_gap_70_20": lambda row: float(row["box_dice"]) >= 0.70 and float(row["point_dice"]) <= 0.20,
        "high_gap_80_10": lambda row: float(row["box_dice"]) >= 0.80 and float(row["point_dice"]) <= 0.10,
        "point_success_50": lambda row: float(row["point_dice"]) >= 0.50,
        "point_success_70": lambda row: float(row["point_dice"]) >= 0.70,
    }
    manifest = {}
    for name, predicate in specs.items():
        manifest[name] = write_balanced(
            rows,
            output_dir / f"{name}_seed{args.seed}_per_dataset{args.per_dataset}.jsonl",
            per_dataset=args.per_dataset,
            rng=rng,
            predicate=predicate,
        )
    manifest_path = output_dir / f"manifest_seed{args.seed}_per_dataset{args.per_dataset}.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(json.dumps(manifest, indent=2))
    print(f"Wrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()
