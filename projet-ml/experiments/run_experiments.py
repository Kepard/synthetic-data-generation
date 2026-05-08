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
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
GENERATOR_DIR = ROOT / "generator"
SPMF_JAR = ROOT / "spmf" / "spmf.jar"

sys.path.insert(0, str(GENERATOR_DIR))
sys.path.insert(0, str(Path(__file__).parent))

from statistical_engine import FIMGenerator, HUIMGenerator
from collect_metrics import (
    FIM_FIELDNAMES,
    HUIM_FIELDNAMES,
    compute_huim_metrics,
    compute_metrics,
    parse_spmf_huim_output,
    parse_spmf_output,
    write_csv_row,
)


def _value_label(value) -> str:
    if isinstance(value, list):
        return str(value[-1])
    return str(value).replace(".", "_")


def _mode_from_dataset(dataset_dir: Path) -> str:
    rel = dataset_dir.resolve().relative_to(ROOT)
    if len(rel.parts) < 3 or rel.parts[0] != "datasets" or rel.parts[1] not in {"fim", "huim"}:
        raise ValueError("Select an existing dataset under datasets/fim/<name> or datasets/huim/<name>.")
    return rel.parts[1]


def _load_selected_dataset(dataset_dir: Path) -> tuple[str, dict, dict, dict]:
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_dir}. Generate this dataset first.")
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset path is not a directory: {dataset_dir}. Generate this dataset first.")

    mode = _mode_from_dataset(dataset_dir)
    gt_files = sorted(dataset_dir.glob("*_groundtruth.json"))
    if not gt_files:
        raise FileNotFoundError(
            f"No *_groundtruth.json in {dataset_dir}. Generate this dataset again before running OFAT."
        )

    with open(gt_files[0]) as f:
        payload = json.load(f)

    config = payload.get("config_snapshot")
    catalog = payload.get("catalog")
    affinity = payload.get("affinity")
    if not config or not catalog or affinity is None:
        raise ValueError(
            f"{gt_files[0]} is missing config_snapshot/catalog/affinity. Generate this dataset again."
        )

    catalog = {int(k): v for k, v in catalog.items()}
    affinity = {
        int(k): {int(kk): float(vv) for kk, vv in row.items()}
        for k, row in affinity.items()
    }
    return mode, config, catalog, affinity


def _subset_catalog(catalog: dict, affinity: dict, n: int) -> tuple[dict, dict]:
    if n > len(catalog):
        raise ValueError(
            f"OFAT requested num_items={n}, but selected dataset catalog has {len(catalog)} items. "
            "Generate a dataset with a larger vocabulary first."
        )
    sub_cat = {k: v for k, v in catalog.items() if k <= n}
    sub_aff = {k: {kk: vv for kk, vv in row.items() if kk <= n}
               for k, row in affinity.items() if k <= n}
    return sub_cat, sub_aff


def _patch_config(base: dict, patches: dict[str, Any]) -> dict:
    cfg = copy.deepcopy(base)
    for key_path, value in patches.items():
        obj = cfg
        keys = key_path.split(".")
        for key in keys[:-1]:
            obj = obj.setdefault(key, {})
        obj[keys[-1]] = value
    return cfg


def _generate_dataset_point(generator_cls, save_fn, cfg: dict, out_dir: Path,
                            catalog: dict, affinity: dict) -> tuple[Path, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    name = out_dir.name
    cfg["output_dir"] = str(out_dir.relative_to(ROOT))

    generator = generator_cls(config=cfg, catalog=catalog, affinity=affinity)
    data, ground_truth = generator.generate()

    dat_path = out_dir / f"{name}.dat"
    save_fn(data, dat_path)
    generator.save_ground_truth(ground_truth, out_dir / f"{name}_groundtruth.json")
    with open(out_dir / f"{name}_catalog.json", "w") as f:
        json.dump({str(k): v for k, v in sorted(catalog.items())}, f, indent=2)
    return dat_path, ground_truth


def _run_spmf(algorithm: str, dat_path: Path, out_path: Path, threshold: str,
              max_output_mb: float) -> int | None:
    t0 = time.perf_counter()
    result = subprocess.run(
        ["java", "-Xmx1g", "-jar", str(SPMF_JAR), "run", algorithm,
         str(dat_path), str(out_path), threshold],
        capture_output=True,
        text=True,
    )
    runtime_ms = int((time.perf_counter() - t0) * 1000)
    if not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError(
            f"SPMF produced no output for {algorithm} (exit={result.returncode}).\n"
            f"{result.stderr.strip()}"
        )
    size_mb = out_path.stat().st_size / (1024 * 1024)
    if size_mb > max_output_mb:
        print(f"    WARN: {algorithm} output {size_mb:.1f} MB > {max_output_mb} MB; skipped.")
        return None
    return runtime_ms


def _run_fim_sweep(sweep: dict, base_cfg: dict, catalog: dict, affinity: dict,
                   ofat_dir: Path, csv_path: Path, max_output_mb: float) -> None:
    print(f"\n-- FIM dim: {sweep['dim']} --")
    fim_theta = float(base_cfg["fim_theta"])
    threshold_arg = f"{int(fim_theta * 100)}%"

    for value in sweep["values"]:
        label = f"{sweep['dim']}_{_value_label(value)}"
        patch_value = value * base_cfg["num_items"] if sweep.get("value_is_density") else value
        cfg = _patch_config(base_cfg, {sweep["param"]: patch_value, **sweep.get("base_patches", {})})
        sw_catalog, sw_affinity = _subset_catalog(catalog, affinity, int(cfg["num_items"]))
        out_dir = ofat_dir / label

        print(f"  generating {label}")
        dat_path, _ = _generate_dataset_point(
            FIMGenerator, FIMGenerator.save_spmf, cfg, out_dir, sw_catalog, sw_affinity
        )
        gt_path = out_dir / f"{label}_groundtruth.json"

        for algo in sweep["algorithms"]:
            with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
                spmf_out = Path(tmp.name)
            try:
                runtime_ms = _run_spmf(algo, dat_path, spmf_out, threshold_arg, max_output_mb)
                if runtime_ms is None:
                    continue
                row = compute_metrics(parse_spmf_output(spmf_out), gt_path, algo, fim_theta, runtime_ms)
                row["dataset"] = label
                write_csv_row(row, csv_path, FIM_FIELDNAMES)
                print(f"    {algo}: mined={row['num_mined']} recall={row['recall']} {runtime_ms}ms")
            finally:
                spmf_out.unlink(missing_ok=True)


def _run_huim_sweep(sweep: dict, base_cfg: dict, catalog: dict, affinity: dict,
                    ofat_dir: Path, csv_path: Path, max_output_mb: float) -> None:
    print(f"\n-- HUIM dim: {sweep['dim']} --")
    jobs: list[tuple[str, Path, Path, int]] = []
    base_patches = sweep.get("base_patches", {})

    if sweep.get("share_dataset"):
        label = f"{sweep['dim']}_base"
        cfg = _patch_config(base_cfg, {**base_patches, sweep["param"]: 0})
        print(f"  generating {label}")
        dat_path, ground_truth = _generate_dataset_point(
            HUIMGenerator, HUIMGenerator.save_spmf_huim, cfg, ofat_dir / label, catalog, affinity
        )
        gt_path = ofat_dir / label / f"{label}_groundtruth.json"
        cal_delta = ground_truth["decoupling_table"]["delta_used"]
        for mult in sweep["values"]:
            jobs.append((f"{sweep['dim']}_{int(mult * 100)}pct", dat_path, gt_path, int(mult * cal_delta)))
    else:
        multiplier = float(sweep.get("delta_multiplier", 1.0))
        for value in sweep["values"]:
            label = f"{sweep['dim']}_{_value_label(value)}"
            cfg = _patch_config(base_cfg, {**base_patches, sweep["param"]: value})
            print(f"  generating {label}")
            dat_path, ground_truth = _generate_dataset_point(
                HUIMGenerator, HUIMGenerator.save_spmf_huim, cfg, ofat_dir / label, catalog, affinity
            )
            gt_path = ofat_dir / label / f"{label}_groundtruth.json"
            jobs.append((label, dat_path, gt_path,
                         int(multiplier * ground_truth["decoupling_table"]["delta_used"])))

    for label, dat_path, gt_path, delta_used in jobs:
        for algo in sweep["algorithms"]:
            with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
                spmf_out = Path(tmp.name)
            try:
                runtime_ms = _run_spmf(algo, dat_path, spmf_out, str(delta_used), max_output_mb)
                if runtime_ms is None:
                    continue
                row = compute_huim_metrics(parse_spmf_huim_output(spmf_out), gt_path, algo, delta_used, runtime_ms)
                row["dataset"] = label
                write_csv_row(row, csv_path, HUIM_FIELDNAMES)
                print(f"    {algo}: mined={row['num_mined']} recall={row['hui_recall']} {runtime_ms}ms")
            finally:
                spmf_out.unlink(missing_ok=True)


def run_dataset_ofat(dataset_dir: Path, config_path: Path, overwrite: bool) -> Path:
    mode, base_cfg, catalog, affinity = _load_selected_dataset(dataset_dir)
    if not config_path.exists():
        raise FileNotFoundError(f"OFAT config not found: {config_path}")
    with open(config_path) as f:
        ofat_cfg = json.load(f)

    sweeps = [s for s in ofat_cfg.get("dimensions", []) if s.get("enabled", True)]
    if not sweeps:
        raise ValueError("OFAT config has no enabled dimensions.")

    ofat_dir = dataset_dir / "ofat"
    csv_path = ofat_dir / f"{mode}_metrics.csv"
    if overwrite and ofat_dir.exists():
        shutil.rmtree(ofat_dir)
    ofat_dir.mkdir(parents=True, exist_ok=True)

    max_output_mb = float(ofat_cfg.get("spmf_max_output_mb", 50))
    for sweep in sweeps:
        if mode == "fim":
            _run_fim_sweep(sweep, base_cfg, catalog, affinity, ofat_dir, csv_path, max_output_mb)
        else:
            _run_huim_sweep(sweep, base_cfg, catalog, affinity, ofat_dir, csv_path, max_output_mb)
    print(f"\nmetrics -> {csv_path}")
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run dataset-scoped OFAT experiments")
    parser.add_argument("--dataset", required=True, help="Existing dataset folder under datasets/<mode>/<name>")
    parser.add_argument("--config", required=True, help="Dataset OFAT config JSON")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        run_dataset_ofat((ROOT / args.dataset).resolve(), (ROOT / args.config).resolve(), args.overwrite)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
