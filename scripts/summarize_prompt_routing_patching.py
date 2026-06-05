#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any


def _safe_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok_rows = [row for row in rows if "error" not in row]
    error_rows = [row for row in rows if "error" in row]
    deltas = [_safe_float(row.get("delta_dice")) for row in ok_rows]
    rescues = [_safe_float(row.get("rescue_fraction")) for row in ok_rows]
    patched = [_safe_float(row.get("patched_dice")) for row in ok_rows]
    baseline = [_safe_float(row.get("baseline_dice")) for row in ok_rows]
    gaps = [_safe_float(row.get("prompt_routing_gap")) for row in ok_rows]
    deltas = [value for value in deltas if value is not None]
    rescues = [value for value in rescues if value is not None]
    patched = [value for value in patched if value is not None]
    baseline = [value for value in baseline if value is not None]
    gaps = [value for value in gaps if value is not None]

    return {
        "n_total": len(rows),
        "n_ok": len(ok_rows),
        "n_error": len(error_rows),
        "baseline_dice_mean": mean(baseline) if baseline else "",
        "prompt_routing_gap_mean": mean(gaps) if gaps else "",
        "patched_dice_mean": mean(patched) if patched else "",
        "delta_dice_mean": mean(deltas) if deltas else "",
        "delta_dice_median": median(deltas) if deltas else "",
        "delta_dice_max": max(deltas) if deltas else "",
        "rescue_fraction_mean": mean(rescues) if rescues else "",
        "rescue_fraction_median": median(rescues) if rescues else "",
        "rescue_fraction_max": max(rescues) if rescues else "",
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize prompt-routing patching JSONL files.")
    parser.add_argument("inputs", nargs="+", help="Patching result JSONL files.")
    parser.add_argument("--output-csv", default="runs/prompt_routing_patching/patching_summary.csv")
    parser.add_argument("--output-json", default="runs/prompt_routing_patching/patching_summary.json")
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    for input_path in args.inputs:
        path = Path(input_path)
        for row in _read_jsonl(path):
            row["source_file"] = path.name
            rows.append(row)

    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        patch_name = str(row.get("patch_name") or row.get("control_name") or row.get("intervention") or "")
        groups[
            (
                str(row.get("dataset", "")),
                str(row.get("modality", "")),
                patch_name,
            )
        ].append(row)

    summary_rows: list[dict[str, Any]] = []
    for (dataset, modality, patch_name), group_rows in sorted(groups.items()):
        summary_rows.append(
            {
                "dataset": dataset,
                "modality": modality,
                "patch_name": patch_name,
                **_summarize_group(group_rows),
            }
        )

    output_csv = Path(args.output_csv)
    output_json = Path(args.output_json)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(summary_rows[0].keys()) if summary_rows else ["dataset", "modality", "patch_name"]
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    with output_json.open("w", encoding="utf-8") as handle:
        json.dump(summary_rows, handle, indent=2)

    print(f"Wrote {len(summary_rows)} summary rows to {output_csv} and {output_json}")


if __name__ == "__main__":
    main()
