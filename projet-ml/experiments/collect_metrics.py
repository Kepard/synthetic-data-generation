#!/usr/bin/env python3
"""
collect_metrics.py — Parse SPMF output + ground-truth JSON → CSV metrics row.

Usage
-----
    # Single dataset, single algorithm
    python collect_metrics.py \\
        --spmf-output results/fpgrowth_0.05.txt \\
        --groundtruth datasets/fim/youtube_1k/youtube_1k_groundtruth.json \\
        --algorithm FPGrowth \\
        --theta 0.05 \\
        --runtime-ms 29 \\
        --csv-out results/tables/fim_metrics.csv

    # Append mode (default): each call adds one row to the CSV.
    # Use --overwrite to start fresh.

Output columns
--------------
    dataset, algorithm, theta, num_transactions, num_items,
    num_mined, recall, avg_support_error, max_support_error, runtime_ms
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Optional


def parse_spmf_output(path: Path) -> list[dict]:
    """Parse SPMF output file → list of {itemset: frozenset, support: int}."""
    results = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split("#SUP:")
            if len(parts) == 2:
                items = frozenset(int(x) for x in parts[0].strip().split())
                sup = int(parts[1].strip())
                results.append({"itemset": items, "support": sup})
    return results


def compute_metrics(
    mined: list[dict],
    ground_truth_path: Path,
    algorithm: str,
    theta: float,
    runtime_ms: Optional[int],
) -> dict:
    """Compare mined patterns against ground truth, return a metrics dict."""
    with open(ground_truth_path) as f:
        gt_data = json.load(f)

    gt = gt_data.get("ground_truth", {})
    planted = gt.get("planted_patterns", [])
    stats = gt.get("dataset_stats", {})
    n = stats.get("num_transactions", 1)

    # Dataset name from path
    dataset_name = ground_truth_path.parent.name

    # Build mined lookup
    mined_lookup = {m["itemset"]: m["support"] for m in mined}

    # Check each planted pattern
    n_found = 0
    errors = []
    for p in planted:
        target_itemset = frozenset(p["itemset"])
        target_sup = p["target_support"]
        spmf_count = mined_lookup.get(target_itemset)

        if spmf_count is not None:
            n_found += 1
            measured_sup = spmf_count / n
            errors.append(abs(measured_sup - target_sup))
        else:
            errors.append(target_sup)  # worst case: full miss

    recall = n_found / len(planted) if planted else 0.0
    avg_err = sum(errors) / len(errors) if errors else 0.0
    max_err = max(errors) if errors else 0.0

    return {
        "dataset": dataset_name,
        "algorithm": algorithm,
        "theta": theta,
        "num_transactions": n,
        "num_items": stats.get("num_items", 0),
        "num_mined": len(mined),
        "recall": round(recall, 4),
        "avg_support_error": round(avg_err, 4),
        "max_support_error": round(max_err, 4),
        "runtime_ms": runtime_ms if runtime_ms is not None else "",
    }


FIELDNAMES = [
    "dataset", "algorithm", "theta", "num_transactions", "num_items",
    "num_mined", "recall", "avg_support_error", "max_support_error", "runtime_ms",
]


def write_csv_row(row: dict, csv_path: Path, overwrite: bool = False) -> None:
    """Append (or overwrite) a single row to the CSV file."""
    mode = "w" if overwrite or not csv_path.exists() else "a"
    write_header = mode == "w" or not csv_path.exists()

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect SPMF experiment metrics into a CSV file.",
    )
    parser.add_argument("--spmf-output", required=True, help="SPMF output .txt file")
    parser.add_argument("--groundtruth", required=True, help="Ground-truth JSON file")
    parser.add_argument("--algorithm", required=True, help="Algorithm name (e.g. FPGrowth)")
    parser.add_argument("--theta", required=True, type=float, help="Support threshold used")
    parser.add_argument("--runtime-ms", type=int, default=None, help="SPMF runtime in ms")
    parser.add_argument(
        "--csv-out", default="results/tables/fim_metrics.csv",
        help="Output CSV path (default: results/tables/fim_metrics.csv)",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite CSV instead of append")
    args = parser.parse_args()

    spmf_path = Path(args.spmf_output)
    gt_path = Path(args.groundtruth)

    if not spmf_path.exists():
        print(f"ERROR: SPMF output not found: {spmf_path}", file=sys.stderr)
        sys.exit(1)
    if not gt_path.exists():
        print(f"ERROR: Ground-truth not found: {gt_path}", file=sys.stderr)
        sys.exit(1)

    mined = parse_spmf_output(spmf_path)
    row = compute_metrics(mined, gt_path, args.algorithm, args.theta, args.runtime_ms)
    write_csv_row(row, Path(args.csv_out), overwrite=args.overwrite)

    print(
        f"{row['dataset']}: {row['algorithm']} θ={row['theta']}  "
        f"mined={row['num_mined']}  recall={row['recall']}  "
        f"runtime={row['runtime_ms']}ms"
    )


if __name__ == "__main__":
    main()
