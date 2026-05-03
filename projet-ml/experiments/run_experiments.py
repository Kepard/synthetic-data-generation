#!/usr/bin/env python3
"""
run_experiments.py — OFAT experiment runner for FIM and HUIM.

The item catalog (LLM call) is generated ONCE per mode and reused across all
OFAT sweep points.  The statistical generator is called directly (no subprocess).
SPMF is still launched via subprocess because it is a Java binary.

Usage (from projet-ml/):
    python experiments/run_experiments.py --mode fim
    python experiments/run_experiments.py --mode huim
    python experiments/run_experiments.py --mode fim --overwrite   # clear CSV first

Environment:
    LLM_API_KEY, OPENAI_API_KEY, or GEMINI_API_KEY  required for catalog (OpenAI-compatible API)
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT          = Path(__file__).resolve().parent.parent   # projet-ml/
GENERATOR_DIR = ROOT / "generator"
SPMF_JAR      = ROOT / "spmf" / "spmf.jar"
FIM_CSV       = ROOT / "results" / "tables" / "fim_metrics.csv"
HUIM_CSV      = ROOT / "results" / "tables" / "huim_metrics.csv"

# Generator and metrics modules
sys.path.insert(0, str(GENERATOR_DIR))
sys.path.insert(0, str(Path(__file__).parent))

from llm_catalog import generate_catalog
from statistical_engine import FIMGenerator, HUIMGenerator
from collect_metrics import (
    parse_spmf_output, parse_spmf_huim_output,
    compute_metrics, compute_huim_metrics,
    write_csv_row, FIM_FIELDNAMES, HUIM_FIELDNAMES,
)

# ── Sweep helpers ──────────────────────────────────────────────────────────────

def _value_label(v) -> str:
    """Convert any sweep value to a safe directory-name fragment."""
    if isinstance(v, list):
        return str(v[-1])              # [1, 20] → "20"
    return str(v).replace(".", "_")    # 0.01 → "0_01", "power_law" stays


def _subset_catalog(catalog: dict, affinity: dict, n: int) -> tuple[dict, dict]:
    """Return catalog and affinity restricted to item IDs 1..n."""
    sub_cat = {k: v for k, v in catalog.items() if k <= n}
    sub_aff = {k: {kk: vv for kk, vv in row.items() if kk <= n}
               for k, row in affinity.items() if k <= n}
    return sub_cat, sub_aff

# ── OFAT sweep definitions ─────────────────────────────────────────────────────
#
# Each entry defines one dimension of the OFAT study.
#
# Fields:
#   dim          human label, also used as subfolder prefix
#   param        dot-path key to patch in the base config (e.g. "huim.min_utility_threshold")
#   values       list of values to sweep
#   algorithms   SPMF algorithm names to run on every generated dataset
#   remove_keys  (optional) top-level keys to drop before generation
#                  e.g. remove "density" when sweeping avg_length so avg_length takes effect

FIM_SWEEPS = [
    {
        "dim": "density",
        # Density values are translated to avg_length = density * num_items at runtime
        # (spec §3.1.1). The patch target is still avg_length.
        #
        # Baseline ρ = avg_length / num_items = 5 / 300 ≈ 0.017, so the sweep
        # brackets the baseline. Upper bound kept at 0.04 (avg_length = 12):
        # past ρ ≈ 0.05 on |I|=300, FPGrowth at θ=10% explodes (multi-GB output).
        "param": "avg_length",
        "values": [0.005, 0.010, 0.020, 0.040],
        "value_is_density": True,
        "algorithms": ["FPGrowth_itemsets", "Eclat", "Apriori"],
    },
    {
        "dim": "size",
        "param": "num_transactions",
        # Brackets the baseline (10 000) without pushing into multi-minute runs.
        "values": [500, 2000, 5000, 10000],
        "algorithms": ["FPGrowth_itemsets", "Eclat", "Apriori"],
    },
    {
        "dim": "avg_length",
        "param": "avg_length",
        # Includes the baseline ℓ̄=10.
        "values": [3, 5, 8, 10, 15],
        "algorithms": ["FPGrowth_itemsets", "Eclat", "Apriori"],
    },
    {
        "dim": "noise",
        "param": "noise_ratio",
        # Includes the baseline noise=0.3.
        "values": [0.0, 0.1, 0.3, 0.5],
        "algorithms": ["FPGrowth_itemsets", "Eclat", "Apriori"],
    },
    {
        "dim": "vocab",
        "param": "num_items",
        # Capped at 200 for laptop safety (Apriori struggles past |I|≈1000 at θ=10%).
        "values": [20, 50, 100, 200],
        "algorithms": ["FPGrowth_itemsets", "Eclat", "Apriori"],
    },
    {
        "dim": "patterns",
        "param": "num_planted_patterns",
        "values": [3, 5, 10, 20],
        "algorithms": ["FPGrowth_itemsets", "Eclat", "Apriori"],
    },
]

# HUIM OFAT sweeps.  Auto-calibrated δ sits at midpoint(max_rare, min_freq),
# which leaves many borderline itemsets qualifying as HUI → SPMF output explodes.
# We mine at `delta_multiplier × calibrated_δ` (>1.0) so cell B patterns clear
# the threshold while noise and near-threshold itemsets are pruned.  This is
# monotone-preserving (higher δ → fewer HUIs) and does not falsify OFAT
# conclusions, since every sweep point uses the same multiplier.
HUIM_SWEEPS = [
    {
        "dim": "delta",
        "param": "huim.min_utility_threshold",
        # Share one dataset; values are MULTIPLIERS of the auto-calibrated δ.
        # Spans both sides of 1.0× so recall transitions from ≈1.0 (δ below
        # planted-HUI utilities) to ≈0 (δ above them) instead of only the
        # dead zone. 0.8× may produce large SPMF outputs for dense configs.
        "values": [0.8, 1.0, 1.2, 1.5, 2.0],
        "algorithms": ["HUI-Miner", "FHM"],
        "share_dataset": True,   # generate once, mine at varying thresholds
    },
    {
        "dim": "decouple_ratio",
        "param": "huim.decouple_ratio",
        # 0.0 is dropped: no rare-HUI patterns → calibration has nothing to
        # separate.  0.5 is kept because at higher rare ratios the pattern space
        # has enough utility contrast to mine cleanly at 2× calibrated δ.
        "values": [0.10, 0.30, 0.50],
        "algorithms": ["HUI-Miner", "FHM"],
        "base_patches": {"huim.min_utility_threshold": 0},
        "delta_multiplier": 2.0,
    },
    {
        "dim": "profit_dist",
        "param": "huim.profit_distribution",
        "values": ["uniform", "power_law"],
        "algorithms": ["HUI-Miner", "FHM"],
        "base_patches": {"huim.min_utility_threshold": 0},
        "delta_multiplier": 2.0,
    },
    {
        "dim": "qmax",
        "param": "huim.quantity_range",
        # Values are [lo, hi] pairs; _value_label uses hi as the directory suffix.
        # qmax=20 inflates per-transaction utilities ~4× vs qmax=5, so δ scales
        # with the calibration — multiplier keeps HUI counts comparable.
        "values": [[1, 2], [1, 5], [1, 10], [1, 20]],
        "algorithms": ["HUI-Miner", "FHM"],
        "base_patches": {"huim.min_utility_threshold": 0},
        "delta_multiplier": 2.5,
    },
]

# ── Config helpers ─────────────────────────────────────────────────────────────

def load_base_config(path: Path) -> dict:
    with open(path) as f:
        return {k: v for k, v in json.load(f).items() if not k.startswith("_")}


def patch_config(base: dict, patches: dict[str, Any],
                 remove_keys: list[str] | None = None) -> dict:
    """Apply dot-path patches to a config dict, return a new dict (no mutation)."""
    cfg = copy.deepcopy(base)  # deep copy: nested dicts (e.g. huim.*) must not bleed across calls

    for key_path, value in patches.items():
        keys = key_path.split(".")
        obj = cfg
        for k in keys[:-1]:
            obj = obj.setdefault(k, {})
        obj[keys[-1]] = value

    for key in (remove_keys or []):
        cfg.pop(key, None)

    return cfg

# ── Dataset generation ─────────────────────────────────────────────────────────

def _generate_dataset_point(
    generator_cls,
    save_fn,
    cfg: dict,
    out_dir: Path,
    catalog: dict,
    affinity: np.ndarray,
    catalog_json: dict,
) -> tuple[Path, dict]:
    """Generate one dataset point and save outputs.  Returns (dat_path, ground_truth).

    catalog_json: pre-sorted {str(id): name} dict, written as-is to the catalog file.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    name = out_dir.name

    generator = generator_cls(config=cfg, catalog=catalog, affinity=affinity)
    data, ground_truth = generator.generate()

    dat_path = out_dir / f"{name}.dat"
    save_fn(data, dat_path)
    generator.save_ground_truth(ground_truth, out_dir / f"{name}_groundtruth.json")
    with open(out_dir / f"{name}_catalog.json", "w") as f:
        json.dump(catalog_json, f, indent=2)

    return dat_path, ground_truth

# ── SPMF runner ────────────────────────────────────────────────────────────────

SPMF_MAX_OUTPUT_MB = 50   # output files larger than this indicate too many patterns


def run_spmf(algorithm: str, dat_path: Path, out_path: Path, threshold: str) -> int | None:
    """Run one SPMF algorithm and return wall-clock runtime in ms.

    Returns None (and prints a warning) when SPMF output exceeds
    SPMF_MAX_OUTPUT_MB — callers should skip the row.

    Note: SPMF exits with code 0 even on errors (wrong algorithm name, bad input).
    We detect silent failures by checking that the output file is non-empty.
    """
    t0 = time.perf_counter()
    result = subprocess.run(
        ["java", "-Xmx1g", "-jar", str(SPMF_JAR), "run", algorithm,
         str(dat_path), str(out_path), threshold],
        capture_output=True, text=True,
    )
    runtime_ms = int((time.perf_counter() - t0) * 1000)

    if not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError(
            f"SPMF produced no output for '{algorithm}' "
            f"(exit={result.returncode}).\n{result.stderr.strip()}"
        )

    size_mb = out_path.stat().st_size / (1024 * 1024)
    if size_mb > SPMF_MAX_OUTPUT_MB:
        print(f"    WARN: '{algorithm}' output {size_mb:.1f} MB > "
              f"{SPMF_MAX_OUTPUT_MB} MB at threshold={threshold}. Skipping row.")
        return None

    return runtime_ms

# ── FIM sweep ─────────────────────────────────────────────────────────────────

def run_fim_sweep(sweep: dict, base_cfg: dict,
                  catalog: dict, affinity: np.ndarray, catalog_json: dict,
                  csv_path: Path) -> None:
    print(f"\n── FIM dim: {sweep['dim']} ──")
    fim_theta = float(base_cfg["fim_theta"])
    threshold_arg = f"{int(fim_theta * 100)}%"

    for v in sweep["values"]:
        label   = f"{sweep['dim']}_{_value_label(v)}"
        out_dir = ROOT / "datasets" / "fim" / label
        # Density sweep: translate density → avg_length = density * num_items.
        patch_value = v * base_cfg["num_items"] if sweep.get("value_is_density") else v
        cfg     = patch_config(base_cfg, {sweep["param"]: patch_value},
                               remove_keys=sweep.get("remove_keys"))

        # When sweeping num_items, subset catalog to the exact vocabulary size.
        n_items = cfg["num_items"]
        if n_items < len(catalog):
            sw_catalog, sw_affinity = _subset_catalog(catalog, affinity, n_items)
            sw_catalog_json = {str(k): vv for k, vv in sorted(sw_catalog.items())}
        else:
            sw_catalog, sw_affinity, sw_catalog_json = catalog, affinity, catalog_json

        print(f"  generating {label} …")
        dat_path, _ = _generate_dataset_point(
            FIMGenerator, FIMGenerator.save_spmf,
            cfg, out_dir, sw_catalog, sw_affinity, sw_catalog_json,
        )
        gt_path  = out_dir / f"{label}_groundtruth.json"

        for algo in sweep["algorithms"]:
            with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tf:
                spmf_out = Path(tf.name)
            try:
                runtime_ms = run_spmf(algo, dat_path, spmf_out, threshold_arg)
                if runtime_ms is None:
                    continue
                mined = parse_spmf_output(spmf_out)
                row   = compute_metrics(mined, gt_path, algo, fim_theta, runtime_ms)
                write_csv_row(row, csv_path, FIM_FIELDNAMES)
                print(f"    {algo}: mined={row['num_mined']}  "
                      f"recall={row['recall']}  {runtime_ms}ms")
            finally:
                spmf_out.unlink(missing_ok=True)


def run_fim(overwrite: bool) -> None:
    base_cfg = load_base_config(GENERATOR_DIR / "config_fim.json")

    # Generate catalog at the largest vocabulary needed across all sweeps.
    # Smaller-vocabulary sweep points will subset this catalog automatically.
    max_items = base_cfg["num_items"]
    for sw in FIM_SWEEPS:
        if sw["param"] == "num_items":
            max_items = max(max_items, max(sw["values"]))

    print(f"Generating FIM item catalog ({max_items} items, once for all sweeps) …")
    catalog, affinity = generate_catalog(
        context=base_cfg["context"],
        num_items=max_items,
        ground_truth_patterns=[],
        base_url=base_cfg.get("llm_base_url"),
        model_name=base_cfg.get("llm_model"),
    )
    catalog_json = {str(k): v for k, v in sorted(catalog.items())}

    if overwrite and FIM_CSV.exists():
        FIM_CSV.unlink()

    for sweep in FIM_SWEEPS:
        run_fim_sweep(sweep, base_cfg, catalog, affinity, catalog_json, FIM_CSV)
    print(f"\nFIM metrics → {FIM_CSV}")

# ── HUIM sweep ─────────────────────────────────────────────────────────────────

def run_huim_sweep(sweep: dict, base_cfg: dict,
                   catalog: dict, affinity: np.ndarray, catalog_json: dict,
                   csv_path: Path) -> None:
    """
    Build a list of (row_label, dat_path, gt_path, delta_used) mining jobs and
    run SPMF on each one. This unifies the per-value path and the "share a
    single dataset, vary δ at mining time" path from the delta sweep.
    """
    print(f"\n── HUIM dim: {sweep['dim']} ──")
    base_patches: dict = sweep.get("base_patches", {})
    multiplier: float = float(sweep.get("delta_multiplier", 1.0))
    share: bool = sweep.get("share_dataset", False)

    jobs: list[tuple[str, Path, Path, int]] = []

    if share:
        # Generate once with auto-calibrated δ, then mine at values[i] × δ_cal.
        base_label = f"{sweep['dim']}_base"
        out_dir    = ROOT / "datasets" / "huim" / base_label
        cfg        = patch_config(base_cfg, {**base_patches, sweep["param"]: 0})
        print(f"  generating {base_label} (shared) …")
        dat_path, ground_truth = _generate_dataset_point(
            HUIMGenerator, HUIMGenerator.save_spmf_huim,
            cfg, out_dir, catalog, affinity, catalog_json,
        )
        gt_path   = out_dir / f"{base_label}_groundtruth.json"
        cal_delta = ground_truth["decoupling_table"]["delta_used"]
        for mult in sweep["values"]:
            jobs.append((f"{sweep['dim']}_{int(mult * 100)}pct",
                         dat_path, gt_path, int(mult * cal_delta)))
    else:
        for v in sweep["values"]:
            label   = f"{sweep['dim']}_{_value_label(v)}"
            out_dir = ROOT / "datasets" / "huim" / label
            cfg     = patch_config(base_cfg, {**base_patches, sweep["param"]: v})
            print(f"  generating {label} …")
            dat_path, ground_truth = _generate_dataset_point(
                HUIMGenerator, HUIMGenerator.save_spmf_huim,
                cfg, out_dir, catalog, affinity, catalog_json,
            )
            gt_path    = out_dir / f"{label}_groundtruth.json"
            cal_delta  = ground_truth["decoupling_table"]["delta_used"]
            delta_used = int(multiplier * cal_delta)
            if multiplier != 1.0:
                print(f"    calibrated δ={cal_delta:.0f} × {multiplier} → mining at δ={delta_used}")
            jobs.append((label, dat_path, gt_path, delta_used))

    for label, dat_path, gt_path, delta_used in jobs:
        for algo in sweep["algorithms"]:
            with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tf:
                spmf_out = Path(tf.name)
            try:
                runtime_ms = run_spmf(algo, dat_path, spmf_out, str(delta_used))
                if runtime_ms is None:
                    continue
                mined = parse_spmf_huim_output(spmf_out)
                row   = compute_huim_metrics(mined, gt_path, algo, delta_used, runtime_ms)
                row["dataset"] = label
                write_csv_row(row, csv_path, HUIM_FIELDNAMES)
                print(f"    {algo}: mined={row['num_mined']}  "
                      f"hui_recall={row['hui_recall']}  "
                      f"cell_B={row['cell_B_count']} cell_C={row['cell_C_count']}  "
                      f"{runtime_ms}ms")
            finally:
                spmf_out.unlink(missing_ok=True)


def run_huim(overwrite: bool) -> None:
    base_cfg = load_base_config(GENERATOR_DIR / "config_huim.json")

    print("Generating HUIM item catalog (once for all sweeps) …")
    catalog, affinity = generate_catalog(
        context=base_cfg["context"],
        num_items=base_cfg["num_items"],
        ground_truth_patterns=[],
        base_url=base_cfg.get("llm_base_url"),
        model_name=base_cfg.get("llm_model"),
    )
    catalog_json = {str(k): v for k, v in sorted(catalog.items())}

    if overwrite and HUIM_CSV.exists():
        HUIM_CSV.unlink()

    for sweep in HUIM_SWEEPS:
        run_huim_sweep(sweep, base_cfg, catalog, affinity, catalog_json, HUIM_CSV)
    print(f"\nHUIM metrics → {HUIM_CSV}")

# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="OFAT experiment runner (FIM / HUIM)")
    parser.add_argument("--mode", choices=["fim", "huim"], required=True)
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite the output CSV instead of appending")
    args = parser.parse_args()

    if args.mode == "fim":
        run_fim(args.overwrite)
    else:
        run_huim(args.overwrite)


if __name__ == "__main__":
    main()
