# validate.py
# ----------------------------------------------------------
# Validation Script — 4 Steps from the Project Document
#
# Step 1 — Structural: |D|, |I|, avg_length, density within tolerance
# Step 2 — Statistical: power-law alpha in [1.5, 3.0], right-skewed lengths
# Step 3 — Ground truth: recall >= 0.80, support error < 0.05
# Step 4 — (HUIM) Decoupling: cells B and C both non-zero
#
# Run: python validate.py --dataset datasets/fim/density_low/dataset_01.dat
#      python validate.py --dataset datasets/huim/delta_low/dataset_01.dat --huim
# ----------------------------------------------------------

import json
import os
import argparse
import numpy as np
from scipy import stats


# ── HELPERS ───────────────────────────────────────────────

def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def read_fim_dataset(path):
    """
    Read a plain SPMF FIM file.
    Returns a list of sets, one per transaction.
    """
    transactions = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                items = set(int(x) for x in line.split())
                transactions.append(items)
    return transactions


def read_huim_dataset(path):
    """
    Read a SPMF HUIM file.
    Format: items:transaction_utility:quantities

    Returns:
        transactions (list of sets): item sets only (for FIM-style checks)
        enriched (list of dicts):    full utility data
    """
    transactions = []
    enriched     = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts      = line.split(":")
            items      = set(int(x) for x in parts[0].split())
            utility    = int(parts[1])
            quantities = list(map(int, parts[2].split()))
            transactions.append(items)
            enriched.append({
                "items":               items,
                "transaction_utility": utility,
                "quantities":          quantities
            })
    return transactions, enriched


# ── STEP 1: STRUCTURAL VALIDATION ─────────────────────────

def validate_structural(transactions, config):
    """
    Check that the generated dataset matches the requested parameters.
    Tolerances from project document:
        |D|: < 1%, |I|: < 5%, avg_length: < 10%, density: < 15%
    """

    print("\n── Step 1: Structural Validation ──────────────────────")

    struct      = config["structural_parameters"]
    target_n    = struct["num_transactions"]
    target_i    = struct["num_items"]
    target_len  = struct["avg_length"]
    target_dens = struct["density"]

    actual_n    = len(transactions)
    all_items   = set(item for tx in transactions for item in tx)
    actual_i    = len(all_items)
    actual_len  = np.mean([len(tx) for tx in transactions])
    actual_dens = sum(len(tx) for tx in transactions) / (actual_n * target_i)

    checks = {
        "|D| (transactions)": (actual_n,    target_n,    abs(actual_n - target_n) / target_n,        0.01),
        "|I| (vocabulary)":   (actual_i,    target_i,    abs(actual_i - target_i) / target_i,        0.05),
        "avg_length":         (actual_len,  target_len,  abs(actual_len - target_len) / target_len,  0.10),
        "density":            (actual_dens, target_dens, abs(actual_dens - target_dens) / max(target_dens, 0.001), 0.15),
    }

    all_passed = True
    for name, (actual, target, rel_error, tolerance) in checks.items():
        passed = rel_error <= tolerance
        status = "✓" if passed else "✗"
        print(f"  {status} {name:<22} target={target:.4f}  actual={actual:.4f}  "
              f"error={rel_error*100:.1f}%  (tolerance={tolerance*100:.0f}%)")
        if not passed:
            all_passed = False

    return all_passed


# ── STEP 2: STATISTICAL VALIDATION ────────────────────────

def fit_power_law(values):
    """
    Fit a power-law f(x) ∝ x^(-alpha) to a list of count values.
    Uses log-log linear regression (standard method for discrete power-laws).

    Returns alpha (the exponent). Target: alpha in [1.5, 3.0].
    """
    counts = np.array(sorted(values, reverse=True))
    counts = counts[counts > 0]
    ranks  = np.arange(1, len(counts) + 1)

    # Linear regression on log-log scale: log(count) = -alpha * log(rank) + c
    slope, intercept, r_value, p_value, _ = stats.linregress(np.log(ranks), np.log(counts))
    return -slope  # alpha is the negative slope


def validate_statistical(transactions, config, profits_path=None):
    """
    Check that the dataset has realistic statistical properties.

    Check 1: Item support follows a power-law (alpha in [1.5, 3.0]).
             A bell-shaped distribution is a red flag (Zheng et al. 2001).

    Check 2: Transaction lengths are right-skewed (skewness > 1).
             Poisson-distributed lengths are unrealistic.

    Check 3 (HUIM only): Top 10% of items account for > 60% of total utility.
                          Verifies 80/20 principle.
    """

    print("\n── Step 2: Statistical Validation ─────────────────────")

    # --- Item support distribution ---
    item_counts = {}
    for tx in transactions:
        for item in tx:
            item_counts[item] = item_counts.get(item, 0) + 1

    support_values = list(item_counts.values())
    alpha = fit_power_law(support_values)
    alpha_ok = 1.5 <= alpha <= 3.0
    print(f"  {'✓' if alpha_ok else '✗'} Power-law alpha = {alpha:.3f}  "
          f"(required: 1.5 – 3.0)")

    # --- Transaction length skewness ---
    lengths     = [len(tx) for tx in transactions]
    skewness    = stats.skew(lengths)
    skewness_ok = skewness > 1.0
    print(f"  {'✓' if skewness_ok else '✗'} Length skewness = {skewness:.3f}  "
          f"(required: > 1.0)")
    print(f"     min={min(lengths)}  max={max(lengths)}  "
          f"mean={np.mean(lengths):.2f}  std={np.std(lengths):.2f}")

    # --- HUIM profit distribution (80/20 check) ---
    utility_ok = True
    if profits_path and os.path.exists(profits_path):
        raw    = open(profits_path).read().split()
        profits = {int(raw[i]): int(raw[i+1]) for i in range(0, len(raw), 2)}
        sorted_p = sorted(profits.values(), reverse=True)
        total_p  = sum(sorted_p)
        top10_n  = max(1, round(len(sorted_p) * 0.10))
        top10_share = sum(sorted_p[:top10_n]) / total_p if total_p > 0 else 0
        utility_ok  = top10_share >= 0.60
        print(f"  {'✓' if utility_ok else '✗'} Top 10% items utility share = "
              f"{top10_share*100:.1f}%  (required: >= 60%)")

    return alpha_ok and skewness_ok and utility_ok


# ── STEP 3: GROUND TRUTH VALIDATION ───────────────────────

def validate_ground_truth(transactions, gt_path):
    """
    Check that planted patterns are recoverable.

    For each pattern:
      - Support accuracy: |measured - target| < 0.05
      - Recall@P: fraction of patterns present in dataset >= 0.80
    """

    print("\n── Step 3: Ground Truth Validation ────────────────────")

    gt   = load_json(gt_path)
    n    = len(transactions)
    pats = gt["patterns"]

    total    = len(pats)
    recalled = 0
    acc_ok   = True

    for p in pats:
        itemset  = set(p["itemset"])
        measured = sum(1 for tx in transactions if itemset.issubset(tx)) / n
        error    = abs(measured - p["target_support"])
        found    = measured >= (p["target_support"] - 0.05)

        if found:
            recalled += 1
        if error > 0.05:
            acc_ok = False

        status = "✓" if (found and error <= 0.05) else "✗"
        print(f"  {status} {str(p['itemset']):<12} "
              f"target={p['target_support']:.2f}  "
              f"measured={measured:.3f}  "
              f"error={error:.3f}")

    recall = recalled / total
    recall_ok = recall >= 0.80
    print(f"\n  Recall@P = {recalled}/{total} = {recall:.2f}  "
          f"({'✓' if recall_ok else '✗'} required: >= 0.80)")

    return recall_ok and acc_ok


# ── STEP 4: HUIM DECOUPLING VALIDATION ────────────────────

def validate_decoupling(transactions, gt_path, freq_threshold=0.10, utility_threshold=500):
    """
    Verify that the HUIM dataset has genuine decoupling.

    Produces a 2x2 contingency table:
        Cell A: frequent AND high utility     (both FIM and HUIM would find these)
        Cell B: NOT frequent but high utility (rare-but-profitable — HUIM specific)
        Cell C: frequent but low utility      (frequent-but-cheap — FIM would find these)
        Cell D: neither frequent nor high utility

    A good dataset has non-zero cells B and C.
    """

    print("\n── Step 4: HUIM Decoupling Validation ─────────────────")

    gt   = load_json(gt_path)
    n    = len(transactions)
    pats = gt["patterns"]

    cell_A = cell_B = cell_C = cell_D = 0

    for p in pats:
        itemset     = set(p["itemset"])
        support     = sum(1 for tx in transactions if itemset.issubset(tx)) / n
        is_frequent = support >= freq_threshold
        is_hui      = p.get("target_utility", 0) >= utility_threshold

        if is_frequent and is_hui:
            cell_A += 1
        elif not is_frequent and is_hui:
            cell_B += 1
        elif is_frequent and not is_hui:
            cell_C += 1
        else:
            cell_D += 1

    print(f"\n  Decoupling table (threshold θ={freq_threshold}, δ={utility_threshold}):")
    print(f"  ┌─────────────────────┬──────────┬──────────────┐")
    print(f"  │                     │ Frequent │ Not frequent │")
    print(f"  ├─────────────────────┼──────────┼──────────────┤")
    print(f"  │ HUI (≥ δ)           │ A = {cell_A:3d}  │ B = {cell_B:3d}      │  ← Cell B: rare+profitable")
    print(f"  │ Not HUI (< δ)       │ C = {cell_C:3d}  │ D = {cell_D:3d}      │  ← Cell C: frequent+cheap")
    print(f"  └─────────────────────┴──────────┴──────────────┘")

    b_ok = cell_B > 0
    c_ok = cell_C > 0
    print(f"\n  Cell B non-zero: {'✓' if b_ok else '✗ FAIL — no rare-but-profitable patterns'}")
    print(f"  Cell C non-zero: {'✓' if c_ok else '✗ FAIL — no frequent-but-cheap patterns'}")

    return b_ok and c_ok


# ── MAIN ──────────────────────────────────────────────────

def validate(dataset_path, config_path, gt_path, is_huim=False, profits_path=None):
    """Run all validation steps and print a summary."""

    print(f"\n{'='*55}")
    print(f"Validating: {dataset_path}")
    print(f"{'='*55}")

    config = load_json(config_path)

    if is_huim:
        transactions, _ = read_huim_dataset(dataset_path)
    else:
        transactions = read_fim_dataset(dataset_path)

    print(f"[validate] Loaded {len(transactions)} transactions.")

    s1 = validate_structural(transactions, config)
    s2 = validate_statistical(transactions, config, profits_path)
    s3 = validate_ground_truth(transactions, gt_path)
    s4 = validate_decoupling(transactions, gt_path) if is_huim else True

    # --- Summary ---
    all_ok = s1 and s2 and s3 and s4
    print(f"\n{'='*55}")
    print(f"  Step 1 Structural:  {'PASS ✓' if s1 else 'FAIL ✗'}")
    print(f"  Step 2 Statistical: {'PASS ✓' if s2 else 'FAIL ✗'}")
    print(f"  Step 3 Ground truth:{'PASS ✓' if s3 else 'FAIL ✗'}")
    if is_huim:
        print(f"  Step 4 Decoupling:  {'PASS ✓' if s4 else 'FAIL ✗'}")
    print(f"{'='*55}")
    print(f"  Overall: {'ALL CHECKS PASSED ✓' if all_ok else 'SOME CHECKS FAILED ✗'}")
    print(f"{'='*55}\n")

    # Write a machine-readable report for llm_correct.py
    # Include actual measured values so llm_correct.py can build
    # a useful correction prompt with specific numbers.
    report = {
        "passed":   all_ok,
        "failures": {}
    }
    if not s1:
        report["failures"]["avg_length"] = {
            "measured": round(float(np.mean([len(tx) for tx in transactions])), 2),
            "required": f"within 10% of {config['structural_parameters']['avg_length']}",
            "problem":  "transaction lengths too long — co-occurrence cascade or max_length too high"
        }
        report["failures"]["density"] = {
            "measured": round(sum(len(tx) for tx in transactions) /
                             (len(transactions) * config["structural_parameters"]["num_items"]), 3),
            "required": f"within 15% of {config['structural_parameters']['density']}",
            "problem":  "density out of range"
        }
    if not s2:
        item_counts = {}
        for tx in transactions:
            for item in tx:
                item_counts[item] = item_counts.get(item, 0) + 1
        from scipy import stats as _stats
        counts = list(item_counts.values())
        ranks  = list(range(1, len(counts) + 1))
        slope, *_ = _stats.linregress(
            [__import__("math").log(r) for r in ranks],
            [__import__("math").log(c) for c in sorted(counts, reverse=True)]
        )
        lengths  = [len(tx) for tx in transactions]
        skewness = float(_stats.skew(lengths))
        report["failures"]["power_law_alpha"] = {
            "measured": round(-slope, 3),
            "required": "between 1.5 and 3.0",
            "problem":  "item support distribution not steep enough — try increasing zipf_exponent"
        }
        report["failures"]["length_skewness"] = {
            "measured": round(skewness, 3),
            "required": "greater than 1.0",
            "problem":  "transaction lengths not right-skewed enough — try decreasing length_p"
        }
    if not s3:
        report["failures"]["ground_truth_recall"] = {
            "measured": "< 0.80",
            "required": "recall >= 0.80",
            "problem":  "planted patterns not recoverable — targets may be below natural support floor"
        }

    report_path = dataset_path.replace(".dat", "_validation_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[validate] Report saved to: {report_path}")

    return all_ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dataset validator")
    parser.add_argument("--dataset", type=str,
                        default="../datasets/fim/density_low/dataset_01.dat")
    parser.add_argument("--config",  type=str, default="config_fim.json")
    parser.add_argument("--gt",      type=str,
                        default="../datasets/fim/density_low/dataset_01_groundtruth.json")
    parser.add_argument("--huim",    action="store_true",
                        help="Enable HUIM-specific checks (step 4)")
    parser.add_argument("--profits", type=str, default=None,
                        help="Path to profits.txt (HUIM only)")
    args = parser.parse_args()

    validate(args.dataset, args.config, args.gt, args.huim, args.profits)
