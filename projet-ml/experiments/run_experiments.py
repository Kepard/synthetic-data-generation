#!/usr/bin/env python3
"""
run_experiments.py — OFAT experiment runner for FIM and HUIM.

Generates one dataset per OFAT point, runs SPMF algorithm(s),
and appends metrics to a CSV file.

Usage (from projet-ml/):
    python experiments/run_experiments.py --mode fim
    python experiments/run_experiments.py --mode huim
    python experiments/run_experiments.py --mode fim --overwrite   # clear CSV first

Environment:
    GEMINI_API_KEY  required (forwarded to generate.py)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT          = Path(__file__).resolve().parent.parent   # projet-ml/
GENERATOR_DIR = ROOT / "generator"
SPMF_JAR      = ROOT / "spmf" / "spmf.jar"
FIM_CSV       = ROOT / "results" / "tables" / "fim_metrics.csv"
HUIM_CSV      = ROOT / "results" / "tables" / "huim_metrics.csv"

sys.path.insert(0, str(Path(__file__).parent))
from collect_metrics import (
    parse_spmf_output, parse_spmf_huim_output,
    compute_metrics, compute_huim_metrics,
    write_csv_row, FIM_FIELDNAMES, HUIM_FIELDNAMES,
)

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

FIM_THETA = 0.10   # fixed support threshold for all FIM OFAT runs
#
# Why 0.10 and not 0.05:
#   At high density or long avg_length, lowering θ causes the number of frequent
#   itemsets to explode exponentially (e.g. density=0.20, θ=0.05 → millions of
#   patterns → OOM on a laptop).  θ=0.10 keeps output tractable while still
#   covering all planted patterns (support_range min = 0.10 in config_fim.json).

FIM_SWEEPS = [
    {
        "dim": "density",
        "param": "density",
        # 0.20 and above at θ=0.10 with 100 items → still exponential output; cap at 0.15.
        "values": [0.01, 0.05, 0.10, 0.15],
        "algorithms": ["FPGrowth_itemsets", "Eclat"],
    },
    {
        "dim": "size",
        "param": "num_transactions",
        # 10 000 rows × LLM catalog call is slow; 5 000 shows the same scaling trend.
        "values": [100, 500, 2000, 5000],
        "algorithms": ["FPGrowth_itemsets"],
    },
    {
        "dim": "avg_length",
        "param": "avg_length",
        # avg_length=15 → implied density ≈ 0.15; beyond that OOM risk same as density sweep.
        "values": [3, 5, 8, 12],
        "remove_keys": ["density"],   # density takes precedence; remove it so avg_length governs
        "algorithms": ["FPGrowth_itemsets", "Eclat"],
    },
    {
        "dim": "noise",
        "param": "noise_ratio",
        "values": [0.0, 0.1, 0.2, 0.4, 0.6],
        "algorithms": ["FPGrowth_itemsets"],
    },
]

# Delta values are calibrated against ecommerce_1k: power-law profits [1,100],
# qty uniform [1,5], avg 8 items/tx → pattern utilities land in ~500–1600 range.
HUIM_SWEEPS = [
    {
        "dim": "delta",
        "param": "huim.min_utility_threshold",
        "values": [300, 500, 700, 900, 1200],
        "algorithms": ["HUI-Miner", "FHM"],
    },
    {
        "dim": "decouple_ratio",
        "param": "huim.decouple_ratio",
        "values": [0.0, 0.10, 0.25, 0.50],
        "algorithms": ["HUI-Miner", "FHM"],
    },
]

# ── Config patching ────────────────────────────────────────────────────────────

def patch_config(base_path: Path, patches: dict[str, Any],
                 remove_keys: list[str] | None = None) -> dict:
    """Load base config, apply dot-path patches, return a new dict (no mutation)."""
    with open(base_path) as f:
        cfg = {k: v for k, v in json.load(f).items() if not k.startswith("_")}

    for key_path, value in patches.items():
        keys = key_path.split(".")
        obj = cfg
        for k in keys[:-1]:
            obj = obj.setdefault(k, {})
        obj[keys[-1]] = value

    for key in (remove_keys or []):
        cfg.pop(key, None)

    return cfg

# ── Subprocess helpers ─────────────────────────────────────────────────────────

def generate_dataset(config: dict, out_dir: Path, mode: str) -> None:
    """Write config to a temp file and invoke generate.py."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(config, f, indent=2)
        tmp_path = Path(f.name)

    try:
        subprocess.run(
            [sys.executable, str(GENERATOR_DIR / "generate.py"),
             "--mode", mode, "--config", str(tmp_path),
             "--output-dir", str(out_dir)],
            cwd=str(GENERATOR_DIR),
            check=True,
        )
    finally:
        tmp_path.unlink(missing_ok=True)


def run_spmf(algorithm: str, dat_path: Path, out_path: Path, threshold: str) -> int:
    """Run one SPMF algorithm and return wall-clock runtime in ms.

    Note: SPMF exits with code 0 even on errors (wrong algorithm name, bad input).
    We detect silent failures by checking that the output file is non-empty.
    """
    t0 = time.perf_counter()
    result = subprocess.run(
        ["java", "-jar", str(SPMF_JAR), "run", algorithm,
         str(dat_path), str(out_path), threshold],
        capture_output=True, text=True,
    )
    runtime_ms = int((time.perf_counter() - t0) * 1000)

    if not out_path.exists() or out_path.stat().st_size == 0:
        stderr = result.stderr.strip()
        raise RuntimeError(
            f"SPMF produced no output for algorithm '{algorithm}' "
            f"(exit={result.returncode}).\n{stderr}"
        )

    return runtime_ms

# ── FIM sweep ─────────────────────────────────────────────────────────────────

def run_fim_sweep(sweep: dict, csv_path: Path, first_write: bool) -> bool:
    print(f"\n── FIM dim: {sweep['dim']} ──")
    base_cfg_path = GENERATOR_DIR / "config_fim.json"
    threshold_arg = f"{int(FIM_THETA * 100)}%"   # SPMF expects percentage, e.g. "10%"

    for v in sweep["values"]:
        label   = f"{sweep['dim']}_{str(v).replace('.', '_')}"
        out_dir = ROOT / "datasets" / "fim" / label
        cfg     = patch_config(base_cfg_path, {sweep["param"]: v},
                               remove_keys=sweep.get("remove_keys"))

        print(f"  generating {label} …")
        generate_dataset(cfg, out_dir, mode="fim")

        dat_path = out_dir / f"{label}.dat"
        gt_path  = out_dir / f"{label}_groundtruth.json"

        for algo in sweep["algorithms"]:
            with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tf:
                spmf_out = Path(tf.name)
            try:
                runtime_ms = run_spmf(algo, dat_path, spmf_out, threshold_arg)
                mined = parse_spmf_output(spmf_out)
                row   = compute_metrics(mined, gt_path, algo, FIM_THETA, runtime_ms)
                write_csv_row(row, csv_path, FIM_FIELDNAMES, overwrite=first_write)
                first_write = False
                print(f"    {algo}: mined={row['num_mined']}  "
                      f"recall={row['recall']}  {runtime_ms}ms")
            finally:
                spmf_out.unlink(missing_ok=True)

    return first_write


def run_fim(overwrite: bool) -> None:
    first_write = overwrite
    for sweep in FIM_SWEEPS:
        first_write = run_fim_sweep(sweep, FIM_CSV, first_write)
    print(f"\nFIM metrics → {FIM_CSV}")

# ── HUIM sweep ─────────────────────────────────────────────────────────────────

def run_huim_sweep(sweep: dict, csv_path: Path, first_write: bool) -> bool:
    print(f"\n── HUIM dim: {sweep['dim']} ──")
    base_cfg_path = GENERATOR_DIR / "config_huim.json"

    for v in sweep["values"]:
        label   = f"{sweep['dim']}_{str(v).replace('.', '_')}"
        out_dir = ROOT / "datasets" / "huim" / label
        cfg     = patch_config(base_cfg_path, {sweep["param"]: v})

        print(f"  generating {label} …")
        generate_dataset(cfg, out_dir, mode="huim")

        dat_path = out_dir / f"{label}.dat"
        gt_path  = out_dir / f"{label}_groundtruth.json"

        # Use the delta that was actually applied (may differ from v if auto-calibrated).
        with open(gt_path) as f:
            gt_data = json.load(f)
        delta_used = (gt_data.get("ground_truth", {})
                             .get("decoupling_table", {})
                             .get("delta_used", v))

        for algo in sweep["algorithms"]:
            with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tf:
                spmf_out = Path(tf.name)
            try:
                runtime_ms = run_spmf(algo, dat_path, spmf_out, str(int(delta_used)))
                mined = parse_spmf_huim_output(spmf_out)
                row   = compute_huim_metrics(mined, gt_path, algo, delta_used, runtime_ms)
                write_csv_row(row, csv_path, HUIM_FIELDNAMES, overwrite=first_write)
                first_write = False
                print(f"    {algo}: mined={row['num_mined']}  "
                      f"hui_recall={row['hui_recall']}  "
                      f"cell_B={row['cell_B_count']} cell_C={row['cell_C_count']}  "
                      f"{runtime_ms}ms")
            finally:
                spmf_out.unlink(missing_ok=True)

    return first_write


def run_huim(overwrite: bool) -> None:
    first_write = overwrite
    for sweep in HUIM_SWEEPS:
        first_write = run_huim_sweep(sweep, HUIM_CSV, first_write)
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
