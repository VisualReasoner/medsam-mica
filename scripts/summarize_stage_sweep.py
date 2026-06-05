#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any


def safe_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def bootstrap_ci(values: list[float], *, n_bootstrap: int, seed: int) -> tuple[float | str, float | str]:
    if not values:
        return "", ""
    if len(values) == 1:
        return values[0], values[0]
    rng = random.Random(seed)
    samples = []
    n = len(values)
    for _ in range(n_bootstrap):
        samples.append(mean(values[rng.randrange(n)] for _ in range(n)))
    samples.sort()
    low_index = int(0.025 * (n_bootstrap - 1))
    high_index = int(0.975 * (n_bootstrap - 1))
    return samples[low_index], samples[high_index]


def read_rows(paths: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for input_path in paths:
        path = Path(input_path)
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    row["source_file"] = path.name
                    rows.append(row)
    return rows


def summarize(rows: list[dict[str, Any]], *, n_bootstrap: int, seed: int) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row.get("dataset", "")), str(row.get("modality", "")), str(row.get("patch_name", "")))].append(row)

    output = []
    for (dataset, modality, patch_name), group in sorted(grouped.items()):
        ok = [row for row in group if "error" not in row]
        errors = len(group) - len(ok)
        deltas = [safe_float(row.get("delta_dice")) for row in ok]
        rescues = [safe_float(row.get("rescue_fraction")) for row in ok]
        patched = [safe_float(row.get("patched_dice")) for row in ok]
        baseline = [safe_float(row.get("baseline_dice")) for row in ok]
        gaps = [safe_float(row.get("prompt_routing_gap")) for row in ok]
        deltas = [value for value in deltas if value is not None]
        rescues = [value for value in rescues if value is not None]
        patched = [value for value in patched if value is not None]
        baseline = [value for value in baseline if value is not None]
        gaps = [value for value in gaps if value is not None]
        rescue_low, rescue_high = bootstrap_ci(rescues, n_bootstrap=n_bootstrap, seed=seed)
        output.append(
            {
                "dataset": dataset,
                "modality": modality,
                "patch_name": patch_name,
                "n_total": len(group),
                "n_ok": len(ok),
                "n_error": errors,
                "baseline_dice_mean": mean(baseline) if baseline else "",
                "prompt_routing_gap_mean": mean(gaps) if gaps else "",
                "patched_dice_mean": mean(patched) if patched else "",
                "delta_dice_mean": mean(deltas) if deltas else "",
                "delta_dice_median": median(deltas) if deltas else "",
                "rescue_fraction_mean": mean(rescues) if rescues else "",
                "rescue_fraction_median": median(rescues) if rescues else "",
                "rescue_fraction_ci_low": rescue_low,
                "rescue_fraction_ci_high": rescue_high,
                "passes_bottleneck_threshold": bool(rescues and mean(rescues) >= 0.5 and isinstance(rescue_low, float) and rescue_low >= 0.4),
            }
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize stage-sweep prompt-routing patching results with bootstrap CIs.")
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--output-csv", default="runs/prompt_routing_patching/stage_sweep_summary.csv")
    parser.add_argument("--output-json", default="runs/prompt_routing_patching/stage_sweep_summary.json")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    rows = summarize(read_rows(args.inputs), n_bootstrap=args.n_bootstrap, seed=args.seed)
    output_csv = Path(args.output_csv)
    output_json = Path(args.output_json)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else ["dataset", "modality", "patch_name"]
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with output_json.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)
    print(f"Wrote {len(rows)} stage summary rows to {output_csv} and {output_json}")


if __name__ == "__main__":
    main()
