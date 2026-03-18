# llm_patterns.py
# ----------------------------------------------------------
# LLM Call 2 — Ground Truth Pattern Generation (Hybrid)
#
# HYBRID DESIGN:
#   LLM role    → select which items form each pattern + write rationale
#   Python role → compute target_support from natural floors + delta
#
# Why: the LLM consistently assigns target_support values below the
# natural Zipf floor even when explicitly instructed not to.
# Support math is now computed declaratively after the LLM call,
# guaranteeing targets are always achievable.
# ----------------------------------------------------------

import json
import os
import numpy as np
from llm_client import ask_llm_for_json


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


# ── DECLARATIVE SUPPORT COMPUTATION ───────────────────────

def compute_natural_supports(catalog_items, zipf_exponent, avg_length, n_items):
    """
    Compute the probability each item appears in a transaction
    before any planting, based purely on Zipf weights.

    P(item i) = 1 - (1 - w_i)^avg_length
    """
    weights = np.array([1.0 / (i ** zipf_exponent) for i in range(1, n_items + 1)])
    weights /= weights.sum()

    supports = {}
    for i, item in enumerate(catalog_items):
        p = 1.0 - (1.0 - weights[i]) ** avg_length
        supports[item["id"]] = round(float(p), 3)
    return supports


def compute_pattern_natural_support(itemset, natural_supports, avg_length):
    """
    Estimate the natural co-occurrence support of an itemset.

    For independent items: P(A and B) ≈ P(A) × P(B)
    This is a lower bound — co-occurrence boosting makes it higher.
    We use this as a conservative floor.
    """
    p = 1.0
    for iid in itemset:
        p *= natural_supports.get(iid, 0.01)
    return round(p, 3)


def assign_target_support(itemset, natural_supports, avg_length, delta=0.10):
    """
    Compute a safe target_support declaratively.

    target = max(natural_floor, 0.05) + delta

    delta = how much ABOVE the natural floor we want to plant.
    Default 0.10 means we plant 10% more than what naturally occurs.

    This guarantees:
    1. target is always above the natural floor (no impossible targets)
    2. planting always has work to do (target > natural, so we add transactions)
    3. error stays predictable (we control the gap)
    """
    floor  = compute_pattern_natural_support(itemset, natural_supports, avg_length)
    target = round(min(floor + delta, 0.95), 2)
    return target, floor


# ── LLM: ITEMSET SELECTION ONLY ───────────────────────────

def build_fim_itemset_prompt(catalog, natural_supports, n_patterns):
    """
    Ask the LLM only to SELECT which items form each pattern.
    Support values are NOT requested from the LLM — we compute those.
    """
    # Show the LLM which items are controllable (low natural support)
    safe_items = [
        {"id": item["id"], "name": item["name"],
         "natural_support": natural_supports[item["id"]]}
        for item in catalog["items"]
        if natural_supports[item["id"]] < 0.25
    ]
    popular_items = [
        {"id": item["id"], "name": item["name"],
         "natural_support": natural_supports[item["id"]]}
        for item in catalog["items"]
        if natural_supports[item["id"]] >= 0.25
    ]

    prompt = f"""
You are selecting item combinations for a synthetic YouTube watch session dataset.

SAFE items (low natural frequency — good for precise pattern control):
{json.dumps(safe_items, indent=2)}

POPULAR items (already appear frequently — avoid for precise pattern control):
{json.dumps(popular_items, indent=2)}

Select exactly {n_patterns} patterns. PREFER items from the SAFE list.
Each pattern should reflect real YouTube co-viewing behavior.

For each pattern output:
- "itemset": list of 2 to 3 item IDs (prefer SAFE items)
- "rationale": one sentence explaining the viewing behavior

Do NOT include any support or frequency values — those will be computed separately.

Output a JSON array of {n_patterns} objects. Nothing else.
"""
    return prompt.strip()


def build_huim_itemset_prompt(catalog, natural_supports, n_patterns, decouple_ratio):
    """
    Ask the LLM to select itemsets for HUIM patterns.
    Specifically request rare-but-profitable and frequent-but-cheap groups.
    Support values computed declaratively after.
    """
    rare_high_utility = [
        {"id": item["id"], "name": item["name"],
         "avg_watch_time_min": item["avg_watch_time_min"],
         "natural_support": natural_supports[item["id"]]}
        for item in catalog["items"]
        if item["avg_watch_time_min"] >= 30 and natural_supports[item["id"]] < 0.15
    ]
    frequent_low_utility = [
        {"id": item["id"], "name": item["name"],
         "avg_watch_time_min": item["avg_watch_time_min"],
         "natural_support": natural_supports[item["id"]]}
        for item in catalog["items"]
        if item["avg_watch_time_min"] <= 8 and natural_supports[item["id"]] > 0.30
    ]
    n_rare     = max(1, round(decouple_ratio * n_patterns))
    n_frequent = max(1, n_patterns - n_rare)

    prompt = f"""
You are selecting item combinations for a HUIM (High Utility Itemset Mining) dataset
about YouTube watch sessions where utility = watch time.

Select {n_rare} RARE+HIGH-UTILITY patterns from these long-form categories:
{json.dumps(rare_high_utility, indent=2)}

Select {n_frequent} FREQUENT+LOW-UTILITY patterns from these short-form categories:
{json.dumps(frequent_low_utility, indent=2)}

For each pattern output:
- "itemset": list of 1 to 2 item IDs
- "is_frequent": true for frequent+low-utility, false for rare+high-utility
- "rationale": one sentence

Do NOT include support or utility numbers — computed separately.

Output a JSON array of {n_patterns} objects. Nothing else.
"""
    return prompt.strip()


# ── GENERATION FUNCTIONS ──────────────────────────────────

def generate_fim_patterns(config_path, catalog_path, output_path):
    """
    Generate FIM patterns — hybrid approach.
    LLM selects itemsets, Python computes supports.
    """
    print("[llm_patterns] Loading files...")
    config  = load_json(config_path)
    catalog = load_json(catalog_path)

    dist   = config["distribution_parameters"]
    struct = config["structural_parameters"]

    natural_supports = compute_natural_supports(
        catalog["items"], dist["zipf_exponent"],
        struct["avg_length"], struct["num_items"]
    )

    print("[llm_patterns] Natural support per item:")
    for item in catalog["items"]:
        ns  = natural_supports[item["id"]]
        bar = "#" * int(ns * 20)
        print(f"  {item['id']:2d} {item['name']:<26} ns={ns:.3f}  {bar}")

    n_patterns = len(config["ground_truth_patterns"]["patterns"])

    print(f"\n[llm_patterns] Calling LLM for {n_patterns} FIM itemsets...")
    prompt  = build_fim_itemset_prompt(catalog, natural_supports, n_patterns)
    raw_pats = ask_llm_for_json(
        "You are a data generation assistant. Output only valid JSON.",
        prompt, max_tokens=800
    )

    if raw_pats is None:
        print("[llm_patterns] ERROR: LLM returned no valid JSON.")
        return None

    # Assign target supports declaratively
    patterns = []
    print("\n[llm_patterns] Assigning target supports declaratively:")
    for p in raw_pats:
        target, floor = assign_target_support(
            p["itemset"], natural_supports, struct["avg_length"], delta=0.10
        )
        patterns.append({
            "itemset":        p["itemset"],
            "target_support": target,
            "natural_floor":  floor,
            "rationale":      p.get("rationale", "")
        })
        print(f"  {p['itemset']} → floor={floor:.3f} + 0.10 = target={target:.2f}")

    result = {
        "_comment":        "Generated by llm_patterns.py — Hybrid (LLM itemsets + declarative supports)",
        "type":            "FIM",
        "natural_supports": natural_supports,
        "patterns":        patterns
    }

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"[llm_patterns] FIM patterns saved to: {output_path}")
    return result


def generate_huim_patterns(config_path, catalog_path, output_path):
    """
    Generate HUIM patterns — hybrid approach.
    LLM selects itemsets + is_frequent flag, Python computes supports and utility.
    """
    print("[llm_patterns] Loading files...")
    config  = load_json(config_path)
    catalog = load_json(catalog_path)

    dist   = config["distribution_parameters"]
    struct = config["structural_parameters"]
    huim   = config["huim_parameters"]

    natural_supports = compute_natural_supports(
        catalog["items"], dist["zipf_exponent"],
        struct["avg_length"], struct["num_items"]
    )

    n_patterns     = 6
    decouple_ratio = huim["decouple_ratio"]
    min_utility    = huim["min_utility_threshold"]

    print(f"\n[llm_patterns] Calling LLM for {n_patterns} HUIM itemsets...")
    prompt   = build_huim_itemset_prompt(catalog, natural_supports, n_patterns, decouple_ratio)
    raw_pats = ask_llm_for_json(
        "You are a HUIM data generation assistant. Output only valid JSON.",
        prompt, max_tokens=900
    )

    if raw_pats is None:
        print("[llm_patterns] ERROR: LLM returned no valid JSON.")
        return None

    # Build profit lookup from catalog
    raw    = catalog["profit_table_spmf"].split()
    profit = {int(raw[i]): int(raw[i+1]) for i in range(0, len(raw), 2)}

    # Assign supports and utility declaratively
    patterns = []
    print("\n[llm_patterns] Assigning supports and utilities declaratively:")
    for p in raw_pats:
        is_freq = p.get("is_frequent", True)

        # Use larger delta for frequent patterns, smaller for rare
        delta  = 0.15 if is_freq else 0.05
        target, floor = assign_target_support(
            p["itemset"], natural_supports, struct["avg_length"], delta=delta
        )

        # Estimate utility: avg_q=3, sum of profits for items in pattern × 200 × target
        avg_q           = 3
        pattern_profit  = sum(profit.get(iid, 1) for iid in p["itemset"])
        target_utility  = round(pattern_profit * avg_q * struct["num_transactions"] * target)

        patterns.append({
            "itemset":        p["itemset"],
            "target_support": target,
            "natural_floor":  floor,
            "target_utility": target_utility,
            "is_frequent":    is_freq,
            "rationale":      p.get("rationale", "")
        })
        print(f"  {p['itemset']} freq={is_freq} → "
              f"floor={floor:.3f} target={target:.2f} utility={target_utility}")

    cell_b = [p for p in patterns if not p["is_frequent"]]
    cell_c = [p for p in patterns if p["is_frequent"]]
    print(f"\n[llm_patterns] Cell B (rare+profitable): {len(cell_b)}")
    print(f"[llm_patterns] Cell C (frequent+cheap):  {len(cell_c)}")

    result = {
        "_comment":         "Generated by llm_patterns.py — Hybrid (LLM itemsets + declarative math)",
        "type":             "HUIM",
        "natural_supports": natural_supports,
        "cell_b_count":     len(cell_b),
        "cell_c_count":     len(cell_c),
        "patterns":         patterns
    }

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"[llm_patterns] HUIM patterns saved to: {output_path}")
    return result


if __name__ == "__main__":
    FIM_CONFIG  = "config_fim.json"
    HUIM_CONFIG = "config_huim.json"
    CATALOG     = "item_catalog.json"
    FIM_OUT     = "../datasets/fim/density_low/dataset_01_groundtruth.json"
    HUIM_OUT    = "../datasets/huim/delta_low/dataset_01_groundtruth.json"

    if not os.path.exists(CATALOG):
        print("ERROR: item_catalog.json not found. Run llm_catalog.py first.")
        exit(1)

    print("\n=== FIM patterns ===")
    fim = generate_fim_patterns(FIM_CONFIG, CATALOG, FIM_OUT)
    if fim:
        for p in fim["patterns"]:
            print(f"  {p['itemset']} → target={p['target_support']} | {p['rationale']}")

    print("\n=== HUIM patterns ===")
    huim = generate_huim_patterns(HUIM_CONFIG, CATALOG, HUIM_OUT)
    if huim:
        for p in huim["patterns"]:
            label = "frequent" if p["is_frequent"] else "RARE"
            print(f"  {p['itemset']} {label} → target={p['target_support']} "
                  f"utility={p['target_utility']}")
