# generate.py
# ----------------------------------------------------------
# Statistical Generator — Core of the Hybrid Pipeline
# ----------------------------------------------------------

import json
import os
import argparse
import struct
import numpy as np


# ── 1. LOAD FILES ─────────────────────────────────────────

def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def load_inputs(config_path):
    """Load config, catalog, and ground truth patterns."""
    config  = load_json(config_path)
    catalog = load_json(config["item_catalog"]["catalog_file"])
    is_huim = "huim_parameters" in config

    if is_huim:
        gt_file = "../datasets/huim/delta_low/dataset_01_groundtruth.json"
    else:
        gt_file = "../datasets/fim/density_low/dataset_01_groundtruth.json"

    ground_truth = load_json(gt_file)
    return config, catalog, ground_truth, is_huim


# ── 2. BUILD ITEM WEIGHTS ─────────────────────────────────

def build_item_weights(catalog_items, zipf_exponent, n_items):
    """
    Zipf (power-law) weights: item i has weight 1/i^alpha.
    Items with lower IDs appear more frequently.
    Normalized to sum to 1.0 for use with np.random.choice.
    """
    weights = np.array([1.0 / (i ** zipf_exponent) for i in range(1, n_items + 1)])
    return weights / weights.sum()


def build_cooccurrence_boost(catalog_items, n_items):
    """
    Build co-occurrence lookup from LLM catalog.
    Maps 0-indexed item → list of 0-indexed co-occurring items.
    """
    cooc = {}
    for item in catalog_items:
        idx = item["id"] - 1
        cooc[idx] = [c - 1 for c in item.get("frequently_watched_with", [])
                     if 0 <= c - 1 < n_items]
    return cooc


# ── 3. GENERATE ONE TRANSACTION ───────────────────────────

def generate_transaction(item_weights, cooc_map, len_n, len_p, n_items):
    """
    Generate one user watch session.

    Length: sampled from negative binomial (right-skewed, skewness > 1).
    Items:  sampled using Zipf weights with co-occurrence boosting.
    """

    # Negative binomial length — right-skewed as required by project doc
    length = max(1, min(np.random.negative_binomial(len_n, len_p), n_items))

    selected  = []
    available = list(range(n_items))
    weights   = item_weights.copy()

    for _ in range(length):
        if not available:
            break

        avail_w = weights[available]
        total   = avail_w.sum()
        if total == 0:
            break

        chosen_pos = np.random.choice(len(available), p=avail_w / total)
        chosen_idx = available[chosen_pos]
        selected.append(chosen_idx)
        available.pop(chosen_pos)

        # Boost co-occurring items so they are more likely next
        for cooc_idx in cooc_map.get(chosen_idx, []):
            weights[cooc_idx] *= 1.3

    return sorted([idx + 1 for idx in selected])


# ── 4. PLANT GROUND TRUTH PATTERNS ────────────────────────

def plant_patterns(transactions, patterns, n_transactions, max_length=10):
    """
    Plant patterns at exactly their target support.

    - Counts natural co-occurrences before planting to avoid overshoot.
    - Respects max_length cap to prevent transaction length inflation.
      Items are only added if the transaction has not yet reached max_length.
    """

    for pattern in patterns:
        itemset        = set(pattern["itemset"])
        target_support = pattern.get("target_support", 0.20)
        n_target       = round(target_support * n_transactions)

        # Count transactions that already contain this pattern
        already_contain = [i for i, tx in enumerate(transactions)
                           if itemset.issubset(set(tx))]
        n_already = len(already_contain)

        # How many more do we need to plant?
        n_still_needed = n_target - n_already

        if n_still_needed <= 0:
            print(f"[generate]   pattern {pattern['itemset']}: "
                  f"already at {n_already}/{n_transactions} "
                  f"(target={n_target}) — no planting needed")
            continue

        # Find transactions that do NOT yet contain the pattern
        candidates = [i for i in range(n_transactions)
                      if i not in set(already_contain)]

        n_plant = min(n_still_needed, len(candidates))
        chosen  = np.random.choice(candidates, size=n_plant, replace=False)

        for idx in chosen:
            for item in pattern["itemset"]:
                # Only add if not already present AND length cap not reached
                if item not in transactions[idx] and len(transactions[idx]) < max_length:
                    transactions[idx].append(item)
            transactions[idx].sort()

    return transactions


# ── 5. GENERATE HUIM UTILITY VALUES ───────────────────────

def generate_utilities(transactions, profit_table, quantity_range):
    """
    Add utility values to each transaction.

    q(i,t) = number of videos of category i watched in session t
             sampled uniformly from quantity_range
    p(i)   = profit (average watch time) from profit table
    u(t)   = sum of q(i,t) x p(i) for all i in transaction
    """

    q_min, q_max = quantity_range
    enriched = []

    for items in transactions:
        quantities    = []
        total_utility = 0

        for item in items:
            q = np.random.randint(q_min, q_max + 1)
            quantities.append(q)
            p = profit_table.get(str(item), 1)
            total_utility += q * p

        enriched.append({
            "items":               items,
            "quantities":          quantities,
            "transaction_utility": total_utility
        })

    return enriched


# ── 6. WRITE OUTPUT FILES ─────────────────────────────────

def write_fim_output(transactions, output_path):
    """Write plain SPMF FIM format. One line per transaction."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        for items in transactions:
            f.write(" ".join(str(i) for i in items) + "\n")
    print(f"[generate] FIM dataset written: {output_path}")


def write_huim_output(enriched, profit_table, dat_path, profits_path):
    """
    Write SPMF HUIM format.
    Line format: items:transaction_utility:quantities
    Example:     1 3 7:136:3 2 4
    """
    os.makedirs(os.path.dirname(dat_path), exist_ok=True)

    with open(dat_path, "w") as f:
        for tx in enriched:
            items_str = " ".join(str(i) for i in tx["items"])
            util_str  = str(tx["transaction_utility"])
            qty_str   = " ".join(str(q) for q in tx["quantities"])
            f.write(f"{items_str}:{util_str}:{qty_str}\n")

    with open(profits_path, "w") as f:
        parts = [f"{iid} {p}" for iid, p in profit_table.items()]
        f.write(" ".join(parts) + "\n")

    print(f"[generate] HUIM dataset written: {dat_path}")
    print(f"[generate] Profit table written: {profits_path}")


def write_groundtruth(transactions, patterns, measured_counts, output_path, is_huim=False):
    """Write ground truth JSON with target and measured support per pattern."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    n = len(transactions)
    gt_entries = []
    for pattern, count in zip(patterns, measured_counts):
        entry = {
            "itemset":          pattern["itemset"],
            "target_support":   pattern.get("target_support", 0),
            "measured_support": round(count / n, 4),
            "count":            int(count)
        }
        if is_huim:
            entry["is_frequent"]    = pattern.get("is_frequent", True)
            entry["target_utility"] = pattern.get("target_utility", 0)
        gt_entries.append(entry)

    with open(output_path, "w") as f:
        json.dump({
            "_comment":       "Ground truth with measured support",
            "n_transactions": n,
            "patterns":       gt_entries
        }, f, indent=2)

    print(f"[generate] Ground truth written: {output_path}")


# ── 7. MEASURE ACTUAL SUPPORT ─────────────────────────────

def measure_support(transactions, patterns):
    """Count how many transactions contain each pattern."""
    return [
        sum(1 for tx in transactions if set(p["itemset"]).issubset(set(tx)))
        for p in patterns
    ]


# ── 8. MAIN PIPELINE ──────────────────────────────────────

def generate(config_path):
    """Full generation pipeline."""

    print(f"\n[generate] Loading inputs from {config_path}...")
    config, catalog, ground_truth, is_huim = load_inputs(config_path)

    struct   = config["structural_parameters"]
    dist     = config["distribution_parameters"]
    n_tx     = struct["num_transactions"]
    n_items  = struct["num_items"]
    avg_len  = struct["avg_length"]
    noise    = struct["noise_ratio"]
    zipf_exp = dist["zipf_exponent"]
    len_n    = dist["length_n"]
    len_p    = dist["length_p"]

    # Max transaction length: 1.5x the target average gives headroom
    # without allowing runaway inflation from co-occurrence cascades
    max_length = struct["max_length"]

    print(f"[generate] Config: {n_tx} transactions, {n_items} items, "
      f"noise={noise}, zipf={zipf_exp}, len_n={len_n}, len_p={len_p}, "
      f"max_length={max_length}")

    # Set random seed for reproducibility
    seed = config.get("random_seed", 42)
    np.random.seed(seed)
    print(f"[generate] Random seed: {seed}")

    # Build weights
    item_weights = build_item_weights(catalog["items"], zipf_exp, n_items)
    cooc_map     = build_cooccurrence_boost(catalog["items"], n_items)

    # Generate raw transactions
    print(f"[generate] Generating {n_tx} transactions...")
    transactions = [
        generate_transaction(item_weights, cooc_map, len_n, len_p, n_items)
        for _ in range(n_tx)
    ]

    # Mark noise transactions — these will not receive planted patterns
    n_noise    = round(noise * n_tx)
    noise_idxs = set(np.random.choice(n_tx, size=n_noise, replace=False))
    non_noise  = [i for i in range(n_tx) if i not in noise_idxs]
    print(f"[generate] {n_noise} noise transactions, {len(non_noise)} pattern transactions.")

    # Plant patterns into non-noise transactions only
    patterns      = ground_truth["patterns"]
    non_noise_txs = [transactions[i] for i in non_noise]
    non_noise_txs = plant_patterns(non_noise_txs, patterns, len(non_noise),
                                   max_length=max_length)
    for i, idx in enumerate(non_noise):
        transactions[idx] = non_noise_txs[i]

    # Measure and report actual support
    measured_counts = measure_support(transactions, patterns)
    print(f"\n[generate] Support accuracy (target vs measured):")
    for p, count in zip(patterns, measured_counts):
        measured = count / n_tx
        error    = abs(measured - p.get("target_support", 0))
        status   = "✓" if error <= 0.05 else "✗ OVER TOLERANCE"
        print(f"[generate]   {p['itemset']}: "
              f"target={p.get('target_support','?'):.2f} "
              f"measured={measured:.3f} "
              f"error={error:.3f} {status}")

    # Write outputs
    out_file = config.get("output_file",       "../datasets/fim/density_low/dataset_01.dat")
    gt_file  = config.get("groundtruth_output","../datasets/fim/density_low/dataset_01_groundtruth.json")

    if is_huim:
        raw      = catalog["profit_table_spmf"].split()
        ptable   = {raw[j]: int(raw[j+1]) for j in range(0, len(raw), 2)}
        q_range  = config["huim_parameters"]["quantity_range"]
        profits_file = config.get("profits_output",
                                  "../datasets/huim/delta_low/dataset_01_profits.txt")
        enriched = generate_utilities(transactions, ptable, q_range)
        write_huim_output(enriched, ptable, out_file, profits_file)
        write_groundtruth(transactions, patterns, measured_counts, gt_file, is_huim=True)
    else:
        write_fim_output(transactions, out_file)
        write_groundtruth(transactions, patterns, measured_counts, gt_file)

    print(f"\n[generate] Done.")
    return transactions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Synthetic dataset generator")
    parser.add_argument("--config", type=str, default="config_fim.json")
    args = parser.parse_args()
    generate(args.config)
