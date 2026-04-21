#!/usr/bin/env python3
"""
collect_metrics.py — Parse SPMF output + ground-truth JSON → CSV metrics row.

Library used by experiments/run_experiments.py.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Optional


def parse_spmf_output(path: Path) -> list[dict]:
    """Parse SPMF FIM output → list of {itemset: frozenset, support: int}."""
    results = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split("#SUP:")
            if len(parts) == 2:
                items = frozenset(int(x) for x in parts[0].strip().split())
                sup = int(parts[1].strip())
                results.append({"itemset": items, "support": sup})
    return results


def parse_spmf_huim_output(path: Path) -> list[dict]:
    """Parse SPMF HUI-Miner output → list of {itemset: frozenset, utility: int}."""
    results = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split("#UTIL:")
            if len(parts) == 2:
                items = frozenset(int(x) for x in parts[0].strip().split())
                util = int(parts[1].strip())
                results.append({"itemset": items, "utility": util})
    return results


def compute_metrics(
    mined: list[dict],
    ground_truth_path: Path,
    algorithm: str,
    theta: float,
    runtime_ms: Optional[int],
) -> dict:
    """Compare FIM mined patterns against ground truth, return a metrics dict."""
    with open(ground_truth_path) as f:
        gt_data = json.load(f)

    gt = gt_data.get("ground_truth", {})
    planted = gt.get("planted_patterns", [])
    stats = gt.get("dataset_stats", {})
    n = stats.get("num_transactions", 1)
    dataset_name = ground_truth_path.parent.name
    mined_lookup = {m["itemset"]: m["support"] for m in mined}

    n_found = 0
    errors = []
    for p in planted:
        target_itemset = frozenset(p["itemset"])
        spmf_count = mined_lookup.get(target_itemset)
        if spmf_count is not None:
            n_found += 1
            errors.append(abs(spmf_count / n - p["target_support"]))
        else:
            errors.append(p["target_support"])

    recall = n_found / len(planted) if planted else 0.0
    return {
        "dataset": dataset_name,
        "algorithm": algorithm,
        "theta": theta,
        "num_transactions": n,
        "num_items": stats.get("num_items", 0),
        "num_mined": len(mined),
        "recall": round(recall, 4),
        "avg_support_error": round(sum(errors) / len(errors) if errors else 0.0, 4),
        "max_support_error": round(max(errors) if errors else 0.0, 4),
        "runtime_ms": runtime_ms if runtime_ms is not None else "",
    }


def compute_huim_metrics(
    mined: list[dict],
    ground_truth_path: Path,
    algorithm: str,
    delta: float,
    runtime_ms: Optional[int],
) -> dict:
    """Compare HUIM mined patterns against ground truth, return a metrics dict."""
    with open(ground_truth_path) as f:
        gt_data = json.load(f)

    gt = gt_data.get("ground_truth", {})
    planted = gt.get("planted_patterns", [])
    stats = gt.get("dataset_stats", {})
    dt = gt.get("decoupling_table", {})
    dataset_name = ground_truth_path.parent.name

    mined_lookup = {m["itemset"]: m["utility"] for m in mined}

    # Count how many planted HUIs (is_hui=True) are found in SPMF output
    planted_huis = [p for p in planted if p.get("is_hui", False)]
    n_found = sum(
        1 for p in planted_huis
        if frozenset(p["itemset"]) in mined_lookup
    )
    hui_recall = n_found / len(planted_huis) if planted_huis else 0.0

    return {
        "dataset": dataset_name,
        "algorithm": algorithm,
        "delta": delta,
        "num_transactions": stats.get("num_transactions", 0),
        "num_items": stats.get("num_items", 0),
        "num_mined": len(mined),
        "hui_recall": round(hui_recall, 4),
        "cell_B_count": dt.get("cell_B_count", 0),
        "cell_C_count": dt.get("cell_C_count", 0),
        "runtime_ms": runtime_ms if runtime_ms is not None else "",
    }


FIM_FIELDNAMES = [
    "dataset", "algorithm", "theta", "num_transactions", "num_items",
    "num_mined", "recall", "avg_support_error", "max_support_error", "runtime_ms",
]

HUIM_FIELDNAMES = [
    "dataset", "algorithm", "delta", "num_transactions", "num_items",
    "num_mined", "hui_recall", "cell_B_count", "cell_C_count", "runtime_ms",
]


def write_csv_row(row: dict, csv_path: Path, fieldnames: list, overwrite: bool = False) -> None:
    """Append (or overwrite) a single row to the CSV file."""
    mode = "w" if overwrite or not csv_path.exists() else "a"
    write_header = mode == "w" or not csv_path.exists()

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
