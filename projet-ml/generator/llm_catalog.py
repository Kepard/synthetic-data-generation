# llm_catalog.py
# ----------------------------------------------------------
# LLM Call 1 — Item Catalog Generation
#
# This script reads the config file, asks the LLM to generate
# a realistic YouTube video category catalog, and saves the
# result as item_catalog.json.
#
# Run: python llm_catalog.py
# ----------------------------------------------------------

import json
import os
from llm_client import ask_llm_for_json


def load_config(config_path):
    """Load the JSON config file and return it as a dictionary."""
    with open(config_path, "r") as f:
        return json.load(f)


def build_catalog_prompt(config):
    """
    Build the prompt we send to the LLM.
    We inject key values from config so the LLM knows exactly what we need.
    """

    num_items   = config["structural_parameters"]["num_items"]
    domain      = config["context"]["domain"]
    description = config["context"]["description"]

    prompt = f"""
You are generating a synthetic dataset for a research project on pattern mining.

Domain: {domain}
Description: {description}

Generate a catalog of exactly {num_items} video categories.

For each category output a JSON object with these exact fields:
- "id": integer from 1 to {num_items}
- "name": short string using underscores (e.g. "Tech_Reviews", "Short_Clips")
- "avg_watch_time_min": realistic average video duration IN MINUTES as an integer.
  Use realistic YouTube durations:
  * Short clips / Shorts: 1-3 minutes
  * Music videos: 3-5 minutes
  * Comedy skits: 5-10 minutes
  * Gaming / Tech reviews: 15-25 minutes
  * Documentaries / Interviews: 45-90 minutes
  Do NOT use values above 120.
- "frequently_watched_with": list of 1 to 3 other item IDs watched together

Rules:
1. Mix short-form (< 5 min) and long-form (> 30 min) content realistically.
2. Co-occurrences should reflect real YouTube behavior.
3. All IDs must be unique integers from 1 to {num_items}.

Output a JSON array of {num_items} objects. Nothing else.
"""
    return prompt.strip()


def normalize_profits(catalog_items):
    """
    Scale avg_watch_time_min into SPMF profit range [1, 100].

    Uses squared normalization to enforce the 80/20 property:
    linear scaling spreads profits too evenly (top 10% gets ~38%),
    squaring amplifies differences so long-form content dominates profit.

      linear = (watch_time - min) / (max - min)  -> [0, 1]
      profit = round(linear^2 * 99) + 1           -> [1, 100]

    Short items (linear~0.01) -> ~1, long items (linear~1.0) -> 100.
    """

    watch_times = [item["avg_watch_time_min"] for item in catalog_items]
    max_time    = max(watch_times)
    min_time    = min(watch_times)
    time_range  = max_time - min_time if max_time != min_time else 1

    normalized = []
    for item in catalog_items:
        linear = (item["avg_watch_time_min"] - min_time) / time_range
        squared = linear ** 2
        scaled = round(squared * 99) + 1
        normalized.append(scaled)

    return normalized


def compute_profit_table(catalog_items):
    """
    Build the SPMF-formatted profit table string.

    Format: "id1 profit1 id2 profit2 ..."
    Profits are normalized to [1, 100] to preserve power-law shape.
    """

    profits = normalize_profits(catalog_items)

    profit_parts = []
    for item, profit in zip(catalog_items, profits):
        profit_parts.append(f"{item['id']} {profit}")

    return " ".join(profit_parts)


def generate_catalog(config_path, output_path):
    """
    Main function: loads config, calls LLM, saves the catalog.
    """

    print("[llm_catalog] Loading config...")
    config = load_config(config_path)

    print("[llm_catalog] Building prompt...")
    prompt = build_catalog_prompt(config)

    system_prompt = (
        "You are a data modeling assistant for a machine learning research project. "
        "You generate realistic synthetic dataset configurations. "
        "Always output only valid JSON with no extra text."
    )

    print("[llm_catalog] Calling LLM...")
    catalog_items = ask_llm_for_json(system_prompt, prompt, max_tokens=1500)

    if catalog_items is None:
        print("[llm_catalog] ERROR: LLM returned no valid JSON. Check server.")
        return None

    if not isinstance(catalog_items, list):
        print(f"[llm_catalog] ERROR: Expected a JSON array, got {type(catalog_items)}.")
        return None

    print(f"[llm_catalog] Received {len(catalog_items)} items from LLM.")

    # Normalize profits to [1, 100] preserving power-law ordering
    profits = normalize_profits(catalog_items)
    profit_table = compute_profit_table(catalog_items)

    # Print a quick summary so we can verify the distribution looks right
    print("\n[llm_catalog] Profit distribution check (should be spread, not all = 100):")
    for item, profit in zip(catalog_items, profits):
        bar = "#" * (profit // 5)  # simple bar chart
        print(f"  {item['id']:2d} {item['name']:<22} {item['avg_watch_time_min']:4d} min → profit={profit:3d}  {bar}")

    catalog = {
        "_comment": "Generated by llm_catalog.py — LLM Call 1",
        "_llm_model": "Qwen3.5-4B via llama.cpp server port 8081",
        "items": catalog_items,
        "profit_table_spmf": profit_table,
        "_profit_table_note": (
            "Profits normalized to [1, 100] from avg_watch_time_min. "
            "Normalization preserves power-law shape. "
            "Used in SPMF HUIM dataset header."
        )
    }

    # Save to disk — only call makedirs when there's an actual directory
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(catalog, f, indent=2)

    print(f"\n[llm_catalog] Catalog saved to: {output_path}")
    return catalog


# --- Run directly ---
if __name__ == "__main__":

    CONFIG_PATH = "config_huim.json"
    OUTPUT_PATH = "item_catalog.json"

    catalog = generate_catalog(CONFIG_PATH, OUTPUT_PATH)

    if catalog:
        print("\n--- Sample of generated catalog ---")
        for item in catalog["items"][:3]:
            print(f"  ID {item['id']:2d}: {item['name']:<20} "
                  f"avg={item['avg_watch_time_min']} min  "
                  f"co-occurs with: {item['frequently_watched_with']}")
