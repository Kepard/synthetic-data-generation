# llm_catalog.py
# ----------------------------------------------------------
# LLM Call 1 — Item Catalog Generation (Hybrid approach)
#
# HYBRID DESIGN:
#   LLM role    → generate item names only (one-shot prompt)
#   Python role → assign watch times from fixed tiers
#                 build co-occurrences within same-tier items
#
# Why hybrid:
#   The LLM hallucinated watch times (seconds instead of minutes)
#   and created co-occurrence chains causing Zipf cascades.
#   Both are now computed declaratively for full reproducibility.
# ----------------------------------------------------------

import json
import os
import numpy as np
from llm_client import ask_llm_for_json


def load_config(config_path):
    with open(config_path, "r") as f:
        return json.load(f)


# ── DECLARATIVE WATCH TIME ASSIGNMENT ─────────────────────

WATCH_TIME_TIERS = [
    (0.15, (1,  3)),    # 15% of items: Shorts (1-3 min)
    (0.20, (3,  8)),    # 20% of items: Music/Comedy (3-8 min)
    (0.30, (8,  25)),   # 30% of items: Gaming/Tech (8-25 min)
    (0.20, (25, 55)),   # 20% of items: Travel/Vlogs (25-55 min)
    (0.15, (55, 100)),  # 15% of items: Docs/Interviews (55-100 min)
]


def assign_watch_times(n_items, seed=42):
    """
    Assign avg_watch_time_min from fixed tiers.
    Lower-ranked (more popular) items get shorter watch times,
    matching real YouTube where Shorts dominate view counts.
    """
    rng   = np.random.default_rng(seed)
    times = []
    for fraction, (low, high) in WATCH_TIME_TIERS:
        count = round(fraction * n_items)
        times.extend(rng.integers(low, high + 1, size=count).tolist())
    while len(times) < n_items:
        times.append(int(rng.integers(8, 25)))
    return times[:n_items]


def assign_cooccurrences(n_items, seed=42):
    """
    Build co-occurrence hints within fixed tiers only.
    Restricting boosts to same-tier items prevents cross-tier
    Zipf cascades that inflate transaction lengths.
    """
    rng       = np.random.default_rng(seed + 1)
    tier1_end = max(1, round(n_items * 0.20))
    tier2_end = max(tier1_end + 1, round(n_items * 0.60))

    tiers = {
        "short": list(range(1, tier1_end + 1)),
        "mid":   list(range(tier1_end + 1, tier2_end + 1)),
        "long":  list(range(tier2_end + 1, n_items + 1)),
    }

    cooc = {}
    for tier_items in tiers.values():
        for item_id in tier_items:
            same_tier = [i for i in tier_items if i != item_id]
            if not same_tier:
                cooc[item_id] = []
                continue
            n_cooc = min(2, len(same_tier))
            cooc[item_id] = rng.choice(same_tier, size=n_cooc, replace=False).tolist()
    return cooc


# ── LLM: ONE-SHOT NAME GENERATION ─────────────────────────

def build_names_prompt(n_items, domain, description):
    """
    Single prompt requesting all item names at once.
    No numbers requested — only names.
    Works reliably for up to ~30 items with Qwen3.5-4B.
    """
    tier1_end = max(1, round(n_items * 0.20))
    tier2_end = max(tier1_end + 1, round(n_items * 0.60))

    prompt = f"""
You are naming video categories for a synthetic YouTube dataset.
Domain: {domain}
Description: {description}

Generate names for exactly {n_items} video categories.

Category ranges by content type:
- IDs 1 to {tier1_end}: SHORT-FORM content (Shorts, clips, music videos, memes)
- IDs {tier1_end + 1} to {tier2_end}: MID-FORM content (Gaming, Tech reviews, Cooking, Vlogs)
- IDs {tier2_end + 1} to {n_items}: LONG-FORM content (Documentaries, Interviews, Podcasts, History)

For each category output:
- "id": integer from 1 to {n_items}
- "name": short descriptive name using underscores (e.g. "Gaming_Highlights", "Nature_Docs")

Rules:
1. IDs must be exactly 1 to {n_items}, no duplicates.
2. Names must reflect the content type for their ID range.
3. No numbers, watch times, or co-occurrences — names only.

Output a JSON array of exactly {n_items} objects. Nothing else.
"""
    return prompt.strip()


# ── PROFIT NORMALIZATION ───────────────────────────────────

def normalize_profits(catalog_items):
    """
    Scale avg_watch_time_min to [1, 100] using squared normalization.
    Squared scaling enforces the 80/20 property:
    long-form items dominate profit, short-form items stay near 1.
    """
    times      = [item["avg_watch_time_min"] for item in catalog_items]
    max_time   = max(times)
    min_time   = min(times)
    time_range = max_time - min_time if max_time != min_time else 1

    profits = []
    for item in catalog_items:
        linear  = (item["avg_watch_time_min"] - min_time) / time_range
        squared = linear ** 2
        profits.append(round(squared * 99) + 1)
    return profits


def compute_profit_table(catalog_items, profits):
    return " ".join(f"{item['id']} {p}"
                    for item, p in zip(catalog_items, profits))


# ── MAIN ──────────────────────────────────────────────────

def generate_catalog(config_path, output_path):
    """
    One-shot hybrid catalog generation.

    Phase 1 (LLM):    One prompt → all item names
    Phase 2 (Python): Assign watch times from tier distribution
    Phase 3 (Python): Build co-occurrences within tiers
    Phase 4 (Python): Normalize profits
    """

    print("[llm_catalog] Loading config...")
    config    = load_config(config_path)
    n_items   = config["structural_parameters"]["num_items"]
    domain    = config["context"]["domain"]
    description = config["context"]["description"]
    seed      = config.get("random_seed", 42)

    # Phase 1 — LLM generates names
    print(f"[llm_catalog] Phase 1: LLM generating {n_items} names (one-shot)...")
    prompt = build_names_prompt(n_items, domain, description)

    name_items = ask_llm_for_json(
        "You are a data modeling assistant. Output only valid JSON.",
        prompt,
        max_tokens=n_items * 25  # ~25 tokens per item is enough for names only
    )

    if name_items is None or not isinstance(name_items, list):
        print("[llm_catalog] ERROR: LLM returned no valid JSON.")
        return None

    # Fix any ID drift from the LLM
    for i, item in enumerate(name_items):
        item["id"] = i + 1

    print(f"[llm_catalog] Phase 1 done: {len(name_items)} names received.")

    # Phase 2 — assign watch times
    print("[llm_catalog] Phase 2: Assigning watch times from tier distribution...")
    watch_times = assign_watch_times(n_items, seed=seed)

    # Phase 3 — build co-occurrences
    print("[llm_catalog] Phase 3: Building co-occurrences within tiers...")
    cooc_map = assign_cooccurrences(n_items, seed=seed)

    # Merge
    catalog_items = []
    for item_data, wt in zip(name_items, watch_times):
        iid = item_data["id"]
        catalog_items.append({
            "id":                      iid,
            "name":                    item_data.get("name", f"Category_{iid}"),
            "avg_watch_time_min":      wt,
            "frequently_watched_with": cooc_map.get(iid, [])
        })

    # Phase 4 — normalize profits
    print("[llm_catalog] Phase 4: Normalizing profits...")
    profits      = normalize_profits(catalog_items)
    profit_table = compute_profit_table(catalog_items, profits)

    # Print distribution check
    print("\n[llm_catalog] Profit distribution check:")
    for item, profit in zip(catalog_items, profits):
        bar = "#" * (profit // 5)
        print(f"  {item['id']:3d} {item['name']:<26} "
              f"{item['avg_watch_time_min']:4d} min → profit={profit:3d}  {bar}")

    catalog = {
        "_comment":   "Generated by llm_catalog.py — Hybrid (LLM names + declarative math)",
        "_llm_model": "Qwen3.5-4B (names only, one-shot)",
        "_approach":  (
            "LLM generates item names only. "
            "Watch times from fixed tiers. "
            "Co-occurrences within same-tier items only."
        ),
        "items":              catalog_items,
        "profit_table_spmf":  profit_table,
        "_profit_table_note": "Profits normalized [1,100] using squared scaling."
    }

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(catalog, f, indent=2)

    print(f"\n[llm_catalog] Catalog saved to: {output_path}")
    return catalog


if __name__ == "__main__":
    CONFIG = "config_huim.json" if os.path.exists("config_huim.json") else "config_fim.json"
    print(f"Using config: {CONFIG}")
    generate_catalog(CONFIG, "item_catalog.json")
