#!/usr/bin/env python3
"""
generate.py — CLI entry point for FIM / HUIM synthetic dataset generation.

Usage
-----
    # FIM (default)
    python generate.py --config config_fim.json

    # HUIM
    python generate.py --config config_huim.json --mode huim

    # Override output directory
    python generate.py --config config.json --mode fim --output-dir datasets/fim/my_experiment

    # Verbose logging
    python generate.py --config config.json -v

Environment
-----------
    GEMINI_API_KEY  Required

Output (inside output_dir/)
-----------
    FIM:
        <name>.dat                  SPMF transaction file
        <name>_groundtruth.json     Planted patterns + supports + catalog
        <name>_catalog.json         Item ID → name mapping

    HUIM:
        <name>.dat                  SPMF HUI-Miner format (items:TU:IU1 IU2 ...)
        <name>_groundtruth.json     Planted patterns + utilities + decoupling table
        <name>_catalog.json         Item ID → name mapping
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from llm_catalog import generate_catalog
from statistical_engine import FIMGenerator, HUIMGenerator




# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )


def _load_config(path: str) -> dict:
    with open(path) as f:
        cfg = json.load(f)

    # Strip JSON comments (keys starting with _)
    return {k: v for k, v in cfg.items() if not k.startswith("_")}


def _resolve_output_dir(config: dict, override: str | None) -> Path:
    if override:
        return Path(override)
    return Path(config.get("output_dir"))


def _print_summary(dat_path: Path, ground_truth: dict) -> None:
    stats = ground_truth["dataset_stats"]
    patterns = ground_truth["planted_patterns"]

    print()
    print("━" * 62)
    print(f"  Dataset  : {dat_path}")
    print(f"  n        : {stats['num_transactions']}")
    print(f"  |I|      : {stats['num_items']}")
    print(f"  avg len  : {stats['avg_transaction_length']}")
    print(f"  density  : {stats['density']:.4f}")
    print()
    if patterns:
        print("  Planted patterns:")
        for p in patterns:
            flag = "✓" if p["within_tolerance"] else "✗"
            print(
                f"    {flag} {str(p['itemset']):<30s}  "
                f"target={p['target_support']:.3f}  "
                f"measured={p['measured_support']:.3f}  "
                f"err={p['support_error']:.3f}"
            )
    else:
        print("  No ground-truth patterns configured.")
    print("━" * 62)
    print()


def _print_summary_huim(dat_path: Path, ground_truth: dict) -> None:
    stats = ground_truth["dataset_stats"]
    patterns = ground_truth["planted_patterns"]
    dt = ground_truth.get("decoupling_table", {})

    print()
    print("━" * 62)
    print(f"  Dataset  : {dat_path}")
    print(f"  n        : {stats['num_transactions']}")
    print(f"  |I|      : {stats['num_items']}")
    print(f"  avg len  : {stats['avg_transaction_length']}")
    print(f"  density  : {stats['density']:.4f}")
    print(f"  DB util  : {stats.get('total_db_utility', '?')}")
    print(f"  avg u(t) : {stats.get('avg_transaction_utility', '?')}")
    print()
    delta_used = dt.get("delta_used", "?")
    delta_cfg  = dt.get("delta_configured", delta_used)
    delta_str  = f"{delta_used}" if delta_used == delta_cfg else f"{delta_used}  (configured: {delta_cfg}, auto-calibrated)"
    print(f"  δ (min utility threshold) : {delta_str}")
    print(f"  θ (support threshold)     : {dt.get('theta_used', '?')}")
    print()
    if patterns:
        print("  Planted patterns:")
        for p in patterns:
            sflag = "✓" if p["within_tolerance"] else "✗"
            uflag = "✓" if p.get("is_hui") else "✗"
            ptype = p.get("pattern_type", "?")
            print(
                f"    s{sflag}u{uflag} {str(p['itemset']):<26s}  "
                f"sup={p['measured_support']:.3f}  "
                f"util={p.get('measured_utility', '?'):<8}  "
                f"[{ptype}]"
            )
    print()
    if dt:
        print("  Decoupling table (support vs utility):")
        print(f"               | Frequent (≥θ) | Rare (<θ)")
        print(f"    HUI (≥δ)   | A={dt['cell_A_count']:<6}        | B={dt['cell_B_count']}")
        print(f"    Not HUI    | C={dt['cell_C_count']:<6}        | D={dt['cell_D_count']}")
        if dt["cell_B_count"] == 0:
            print("  ✗ WARNING: cell_B is empty — decoupling test FAILED!")
        else:
            print(
                f"  ✓ Decoupling OK  (cell_B={dt['cell_B_count']}, cell_C={dt['cell_C_count']})"
            )
    print("━" * 62)
    print()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="FIM / HUIM synthetic dataset generator (LLM + statistical engine)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--config", required=True, help="Path to JSON config file")
    parser.add_argument(
        "--mode", choices=["fim", "huim"], default="fim",
        help="Generation mode: 'fim' (default) or 'huim'",
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="Override output directory from config",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable DEBUG logging"
    )
    args = parser.parse_args()

    _setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    # ── Load config ──────────────────────────────────────────────────────────
    config = _load_config(args.config)
    logger.info("Config loaded from %s", args.config)

    # ── Resolve paths ────────────────────────────────────────────────────────
    output_dir = _resolve_output_dir(config, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_name = output_dir.name
    dat_path = output_dir / f"{dataset_name}.dat"
    gt_path  = output_dir / f"{dataset_name}_groundtruth.json"
    cat_path = output_dir / f"{dataset_name}_catalog.json"

    logger.info("Output → %s", output_dir)

    # ── Step 1: Item catalog (LLM) ────────────────────────────────────────────
    context = config.get(
        "context",
        "A generic transactional dataset for pattern mining research.",
    )
    model_name = config.get("gemini_model")

    logger.info("Requesting item catalog from Gemini (%s) …", model_name)
    catalog, affinity = generate_catalog(
        context=context,
        num_items=config["num_items"],
        ground_truth_patterns=[],
        model_name=model_name,
    )

    # ── Step 2: Statistical transaction generation ───────────────────────────
    if args.mode == "fim":
        generator = FIMGenerator(config=config, catalog=catalog, affinity=affinity)
        transactions, ground_truth = generator.generate()

        # ── Step 3: Save outputs ─────────────────────────────────────────────
        FIMGenerator.save_spmf(transactions, dat_path)
        generator.save_ground_truth(ground_truth, gt_path)

        with open(cat_path, "w") as f:
            json.dump({str(k): v for k, v in sorted(catalog.items())}, f, indent=2)
        logger.info("Catalog saved → %s", cat_path)

        _print_summary(dat_path, ground_truth)

    else:  # huim
        generator = HUIMGenerator(config=config, catalog=catalog, affinity=affinity)
        huim_txs, ground_truth = generator.generate()

        # ── Step 3: Save outputs ─────────────────────────────────────────────
        HUIMGenerator.save_spmf_huim(huim_txs, dat_path)
        generator.save_ground_truth(ground_truth, gt_path)

        with open(cat_path, "w") as f:
            json.dump({str(k): v for k, v in sorted(catalog.items())}, f, indent=2)
        logger.info("Catalog saved → %s", cat_path)

        _print_summary_huim(dat_path, ground_truth)


if __name__ == "__main__":
    main()
