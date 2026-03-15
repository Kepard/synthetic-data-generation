# llm_patterns.py
# ----------------------------------------------------------
# LLM Call 2 — Ground Truth Pattern Generation
#
# This script reads the item catalog produced by llm_catalog.py
# and asks the LLM to design realistic patterns for our dataset.
#
# For FIM: patterns are itemsets with a target support value.
# For HUIM: patterns also carry a target utility value and a flag
#           indicating whether the pattern should be frequent or not.
#           This is what creates the FIM/HUIM decoupling.
#
# The key creative task here:
#   - Rare + high utility patterns (cell B): Documentary + Long_Interviews
#   - Frequent + low utility patterns (cell C): Shorts + Memes
#
# Run: python llm_patterns.py
# ----------------------------------------------------------

import json
import os
from llm_client import ask_llm_for_json


def load_json(path):
    """Load any JSON file and return it as a Python object."""
    with open(path, "r") as f:
        return json.load(f)


def build_fim_prompt(catalog, config):
    """
    Build the prompt for FIM pattern generation.

    For FIM we only need itemsets and their target support.
    No utility information needed here.
    """

    num_patterns = len(config["ground_truth_patterns"]["patterns"])
    num_items    = config["structural_parameters"]["num_items"]

    # Summarize the catalog so the LLM knows what items exist
    # We only send name and ID to keep the prompt short
    catalog_summary = [
        {"id": item["id"], "name": item["name"]}
        for item in catalog["items"]
    ]

    prompt = f"""
You are designing ground truth patterns for a synthetic FIM (Frequent Itemset Mining) dataset
about YouTube watch sessions.

Item catalog ({num_items} categories):
{json.dumps(catalog_summary, indent=2)}

Design exactly {num_patterns} patterns that users would realistically watch together.

For each pattern output a JSON object with:
- "itemset": list of 2 to 3 item IDs from the catalog
- "target_support": float between 0.10 and 0.45 (fraction of sessions containing this pattern)
- "rationale": one short sentence explaining the viewing behavior

Rules:
1. Patterns should reflect real YouTube behavior (Gaming + Tech together, Cooking + Lifestyle together).
2. Vary the support values — some frequent (0.35+), some less frequent (0.10-0.20).
3. No two patterns should be identical.
4. All item IDs must exist in the catalog above.

Output a JSON array of {num_patterns} objects. Nothing else.
"""
    return prompt.strip()


def build_huim_prompt(catalog, config):
    """
    Build the prompt for HUIM pattern generation.

    This is more complex than FIM because we need to explicitly
    create patterns that decouple frequency from utility.

    The decouple_ratio from config tells us what fraction of
    patterns must be rare-but-profitable (cell B in the decoupling table).
    """

    huim_config    = config["huim_parameters"]
    decouple_ratio = huim_config["decouple_ratio"]
    min_utility    = huim_config["min_utility_threshold"]
    num_patterns   = 6  # We always ask for 6 to have enough variety

    # Identify which items have high watch times (high utility)
    # and which have low watch times (low utility)
    high_utility_items = [
        {"id": item["id"], "name": item["name"], "avg_watch_time_min": item["avg_watch_time_min"]}
        for item in catalog["items"]
        if item["avg_watch_time_min"] >= 30
    ]

    low_utility_items = [
        {"id": item["id"], "name": item["name"], "avg_watch_time_min": item["avg_watch_time_min"]}
        for item in catalog["items"]
        if item["avg_watch_time_min"] <= 5
    ]

    prompt = f"""
You are designing ground truth patterns for a synthetic HUIM (High Utility Itemset Mining) dataset
about YouTube watch sessions.

In this dataset:
- External utility p(i) = average watch time in minutes per video category
- Internal utility q(i,t) = number of videos of that category watched in one session
- A session's utility = sum of (videos_watched × avg_watch_time) for each category

High watch-time categories (these make HIGH utility patterns):
{json.dumps(high_utility_items, indent=2)}

Low watch-time categories (these make LOW utility patterns):
{json.dumps(low_utility_items, indent=2)}

Design exactly {num_patterns} patterns.

IMPORTANT REQUIREMENT — decouple_ratio = {decouple_ratio}:
- At least {int(decouple_ratio * num_patterns)} patterns must be RARE but HIGH utility
  (is_frequent = false, target_utility > {min_utility})
  → These are long-form content sessions: few users watch them but they spend hours
- At least 2 patterns must be FREQUENT but LOW utility
  (is_frequent = true, target_utility < 200)
  → These are short-form sessions: almost everyone watches Shorts but only 30 seconds each

For each pattern output a JSON object with:
- "itemset": list of 1 to 3 item IDs
- "target_support": float (0.05 to 0.15 if is_frequent=false, 0.25 to 0.45 if is_frequent=true)
- "target_utility": integer (total utility this pattern contributes across all sessions)
- "is_frequent": boolean
- "rationale": one sentence explaining the viewing behavior

Output a JSON array of {num_patterns} objects. Nothing else.
"""
    return prompt.strip()


def generate_fim_patterns(config_path, catalog_path, output_path):
    """
    Generate FIM patterns and save them to ground_truth_fim.json.
    """

    print("[llm_patterns] Loading files...")
    config  = load_json(config_path)
    catalog = load_json(catalog_path)

    print("[llm_patterns] Building FIM prompt...")
    prompt = build_fim_prompt(catalog, config)

    system_prompt = (
        "You are a data generation assistant for machine learning research. "
        "You design realistic patterns for synthetic transactional datasets. "
        "Always output only valid JSON."
    )

    print("[llm_patterns] Calling LLM for FIM patterns...")
    patterns = ask_llm_for_json(system_prompt, prompt, max_tokens=1000)

    if patterns is None:
        print("[llm_patterns] ERROR: LLM returned no valid JSON.")
        return None

    # Wrap in a result object with metadata
    result = {
        "_comment": "Generated by llm_patterns.py — LLM Call 2 (FIM)",
        "type": "FIM",
        "patterns": patterns
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"[llm_patterns] FIM patterns saved to: {output_path}")
    return result


def generate_huim_patterns(config_path, catalog_path, output_path):
    """
    Generate HUIM patterns and save them to ground_truth_huim.json.

    This is the more important call for Subject 2 because it creates
    the decoupled patterns that make the HUIM problem non-trivial.
    """

    print("[llm_patterns] Loading files...")
    config  = load_json(config_path)
    catalog = load_json(catalog_path)

    print("[llm_patterns] Building HUIM prompt...")
    prompt = build_huim_prompt(catalog, config)

    system_prompt = (
        "You are a data generation assistant for HUIM research. "
        "You design patterns where frequency and utility are deliberately decoupled. "
        "Always output only valid JSON."
    )

    print("[llm_patterns] Calling LLM for HUIM patterns...")
    patterns = ask_llm_for_json(system_prompt, prompt, max_tokens=1200)

    if patterns is None:
        print("[llm_patterns] ERROR: LLM returned no valid JSON.")
        return None

    # Count how many patterns are rare-but-profitable (cell B)
    # and how many are frequent-but-cheap (cell C)
    cell_b = [p for p in patterns if not p.get("is_frequent", True) and p.get("target_utility", 0) > 400]
    cell_c = [p for p in patterns if p.get("is_frequent", False) and p.get("target_utility", 999) < 200]

    print(f"[llm_patterns] Cell B (rare+profitable): {len(cell_b)} patterns")
    print(f"[llm_patterns] Cell C (frequent+cheap):  {len(cell_c)} patterns")

    if len(cell_b) == 0:
        print("[llm_patterns] WARNING: No rare-but-profitable patterns generated.")
        print("  The decoupling table will have an empty Cell B.")
        print("  Consider re-running or adjusting the prompt.")

    result = {
        "_comment": "Generated by llm_patterns.py — LLM Call 2 (HUIM)",
        "type": "HUIM",
        "cell_b_count": len(cell_b),
        "cell_c_count": len(cell_c),
        "patterns": patterns
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"[llm_patterns] HUIM patterns saved to: {output_path}")
    return result


# --- Run directly ---
if __name__ == "__main__":

    # File paths — adjust if your folder structure differs
    FIM_CONFIG_PATH   = "config_fim.json"
    HUIM_CONFIG_PATH  = "config_huim.json"
    CATALOG_PATH      = "item_catalog.json"
    FIM_OUTPUT_PATH   = "../datasets/fim/density_low/dataset_01_groundtruth.json"
    HUIM_OUTPUT_PATH  = "../datasets/huim/delta_low/dataset_01_groundtruth.json"

    # --- Step 1: Make sure the catalog exists ---
    if not os.path.exists(CATALOG_PATH):
        print("ERROR: item_catalog.json not found.")
        print("Run llm_catalog.py first to generate it.")
        exit(1)

    # --- Step 2: Generate FIM patterns ---
    print("\n=== Generating FIM patterns ===")
    fim_result = generate_fim_patterns(FIM_CONFIG_PATH, CATALOG_PATH, FIM_OUTPUT_PATH)

    if fim_result:
        print("\n--- FIM patterns preview ---")
        for p in fim_result["patterns"][:3]:
            print(f"  Items {p['itemset']} → support={p['target_support']} | {p['rationale']}")

    # --- Step 3: Generate HUIM patterns ---
    print("\n=== Generating HUIM patterns ===")
    huim_result = generate_huim_patterns(HUIM_CONFIG_PATH, CATALOG_PATH, HUIM_OUTPUT_PATH)

    if huim_result:
        print("\n--- HUIM patterns preview ---")
        for p in huim_result["patterns"][:4]:
            freq_label = "frequent" if p.get("is_frequent") else "RARE"
            print(f"  Items {p['itemset']} → {freq_label} | utility={p.get('target_utility')} | {p.get('rationale', '')}")
