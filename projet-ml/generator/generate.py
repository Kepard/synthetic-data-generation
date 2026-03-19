#!/usr/bin/env python3
"""
generate.py — CLI entry point for FIM synthetic dataset generation.

Usage
-----
    # Standard run (LLM catalog + statistical generation)
    python generate.py --config config_fim_example.json

    # Override output directory
    python generate.py --config config.json --output-dir datasets/fim/my_experiment

    # Skip LLM (generic item names, no affinities — fast, no API key needed)
    python generate.py --config config.json --no-llm

    # Verbose logging
    python generate.py --config config.json -v

Environment
-----------
    GEMINI_API_KEY  Required unless --no-llm is passed.

Output (inside output_dir/)
-----------
    <name>.dat                  SPMF-format transaction file
    <name>_groundtruth.json     Planted patterns + measured supports + catalog
    <name>_catalog.json         Item ID → name mapping (for reference)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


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
    return Path(config.get("output_dir", "datasets/fim/dataset"))


def _generic_catalog(num_items: int):
    """Fallback catalog when --no-llm is used."""
    catalog = {i: f"item_{i}" for i in range(1, num_items + 1)}
    affinity: dict = {}
    return catalog, affinity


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


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="FIM synthetic dataset generator (LLM + statistical engine)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--config", required=True, help="Path to JSON config file")
    parser.add_argument(
        "--output-dir", default=None,
        help="Override output directory from config",
    )
    parser.add_argument(
        "--no-llm", action="store_true",
        help="Skip Gemini call (generic item names, no affinities)",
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

    # ── Step 1: Item catalog (LLM or generic) ────────────────────────────────
    if args.no_llm:
        logger.info("--no-llm: using generic item names (no Gemini call).")
        catalog, affinity = _generic_catalog(config["num_items"])
    else:
        try:
            # Import inside branch so --no-llm works without google-genai installed
            from llm_catalog import generate_catalog
        except ImportError as e:
            logger.error(
                "google-genai is not installed. Either run `pip install google-genai` "
                "or use --no-llm. Details: %s", e
            )
            sys.exit(1)

        context = config.get(
            "context",
            "A generic transactional dataset for pattern mining research.",
        )
        model_name = config.get("gemini_model")

        logger.info("Requesting item catalog from Gemini (%s) …", model_name)
        catalog, affinity = generate_catalog(
            context=context,
            num_items=config["num_items"],
            ground_truth_patterns=config.get("ground_truth", []),
            model_name=model_name,
        )

    # ── Step 2: Statistical transaction generation ───────────────────────────
    # Import here so the module is always importable even without google-genai
    sys.path.insert(0, str(Path(__file__).parent))
    from statistical_engine import FIMGenerator

    generator = FIMGenerator(config=config, catalog=catalog, affinity=affinity)
    transactions, ground_truth = generator.generate()

    # ── Step 3: Save outputs ─────────────────────────────────────────────────
    FIMGenerator.save_spmf(transactions, dat_path)
    generator.save_ground_truth(ground_truth, gt_path)

    with open(cat_path, "w") as f:
        json.dump({str(k): v for k, v in sorted(catalog.items())}, f, indent=2)
    logger.info("Catalog saved → %s", cat_path)

    _print_summary(dat_path, ground_truth)


if __name__ == "__main__":
    main()
