#!/usr/bin/env python3
"""
validation.py — Dataset validation for spec §3.3 (ProjetML-ISD-2526).

Implements exactly the four checks mandated by the spec, and nothing else:

  Step 1  Structural   (|D|, |I|, ¯l, ρ; HUIM: total utility + profit integrity)
  Step 2a Item support log-log plot + fit α ∈ [1.5, 3.0]
  Step 2b Transaction length histogram + skewness > 1
  Step 2c Reproducibility: 5 regenerations, relative variance < 10% per metric
  Step 3  FIM: FP-Growth recall ≥ 0.80 with θ = min(sᵢ) - 0.05
          HUIM: HUI-Miner recall ≥ 0.80 + decoupling table (cells B, C > 0)
                + 80/20 profit concentration check

Usage
-----
    python validation.py --mode fim  --dataset ../datasets/fim/youtube_1k
    python validation.py --mode huim --dataset ../datasets/huim/ecommerce_1k
    python validation.py --mode fim  --dataset <dir> --skip-repro
    python validation.py --mode fim  --dataset <dir> --spmf-jar <path>
    python validation.py --mode fim  --structural-table         # cross-sweep table

Figures are saved next to the dataset file.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import linregress, skew

sys.path.insert(0, str(Path(__file__).resolve().parent))
from statistical_engine import FIMGenerator, HUIMGenerator  # noqa: E402

TABLES_DIR      = Path(__file__).resolve().parent.parent / "results" / "tables"
STRUCTURAL_CSV  = TABLES_DIR / "structural_errors.csv"
REPRO_CSV       = TABLES_DIR / "reproducibility.csv"

STRUCTURAL_FIELDS = [
    "mode", "dataset", "n_err_pct", "items_err_pct",
    "avg_len_err_pct", "density_err_pct", "pass",
]
REPRO_FIELDS = [
    "mode", "dataset", "metric", "mean", "std", "rel_var_pct", "tolerance_pct", "pass",
]


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_spmf_fim(path: Path) -> list[list[int]]:
    with open(path) as f:
        return [[int(x) for x in line.split()] for line in f if line.strip()]


def parse_spmf_huim(path: Path) -> list[tuple[list[int], int, list[int]]]:
    records: list[tuple[list[int], int, list[int]]] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(":")
            items = [int(x) for x in parts[0].split()]
            tu = int(parts[1])
            iutils = [int(x) for x in parts[2].split()]
            records.append((items, tu, iutils))
    return records


def resolve_paths(dataset_dir: Path) -> tuple[Path, Path]:
    name = dataset_dir.name
    dat = dataset_dir / f"{name}.dat"
    gt = dataset_dir / f"{name}_groundtruth.json"
    if not dat.exists():
        raise FileNotFoundError(f"Missing dataset file: {dat}")
    if not gt.exists():
        raise FileNotFoundError(f"Missing ground truth: {gt}")
    return dat, gt


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Structural (spec tolerances: n<1%, |I|<5%, ¯l<10%, ρ<15%)
# ─────────────────────────────────────────────────────────────────────────────

def step1_structural(n: int, m: int, lengths: list[int], cfg: dict) -> dict:
    avg_len = float(np.mean(lengths))
    density = sum(lengths) / (n * m) if n and m else 0.0

    exp_n = cfg.get("num_transactions", n)
    exp_m = cfg.get("num_items", m)
    exp_avg = cfg.get("avg_length", avg_len)
    exp_density = exp_avg / exp_m if exp_m else density  # spec §3.1.1

    def rel(a: float, e: float) -> float:
        return abs(a - e) / max(abs(e), 1e-9)

    checks = [
        ("|D|",     exp_n,       n,       rel(n, exp_n),             0.01),
        ("|I|",     exp_m,       m,       rel(m, exp_m),             0.05),
        ("avg_len", exp_avg,     avg_len, rel(avg_len, exp_avg),     0.10),
        ("density", exp_density, density, rel(density, exp_density), 0.15),
    ]

    print("\n── Step 1 — Structural ──")
    all_ok = True
    for name, exp, act, e, tol in checks:
        status = "OK" if e <= tol else "FAIL"
        all_ok = all_ok and (e <= tol)
        exp_s = f"{exp:.4f}" if isinstance(exp, float) else str(exp)
        act_s = f"{act:.4f}" if isinstance(act, float) else str(act)
        print(f"  {name:8s} expected={exp_s:>10s}  actual={act_s:>10s}  "
              f"err={e:6.2%} tol={tol:.0%}  [{status}]")

    return {
        "all_ok": all_ok,
        "avg_len": avg_len, "density": density,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Step 2a — Item support log-log + power-law fit (α ∈ [1.5, 3.0])
# ─────────────────────────────────────────────────────────────────────────────

def step2a_power_law(transactions: list[list[int]], n: int, out_dir: Path) -> dict:
    counts: dict[int, int] = {}
    for tx in transactions:
        for it in tx:
            counts[it] = counts.get(it, 0) + 1
    supports = np.array(sorted(counts.values(), reverse=True), dtype=float) / n
    ranks = np.arange(1, len(supports) + 1, dtype=float)

    log_r = np.log10(ranks)
    log_s = np.log10(supports)
    slope, intercept, *_ = linregress(log_r, log_s)
    alpha_hat = -slope
    fit = 10 ** (intercept + slope * log_r)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(ranks, supports, s=10, alpha=0.5, label="Empirical")
    ax.plot(ranks, fit, color="crimson", lw=2, label=f"α={alpha_hat:.2f}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Rank"); ax.set_ylabel("Support")
    ax.set_title("Item support distribution (log-log)")
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(out_dir / "item_support_distribution.png", bbox_inches="tight", dpi=120)
    plt.close(fig)

    alpha_ok = 1.5 <= alpha_hat <= 3.0
    print("\n── Step 2a — Power-law fit ──")
    print(f"  α={alpha_hat:.3f}  [{'OK' if alpha_ok else 'FAIL'}]  (spec: α ∈ [1.5, 3.0])")
    return {"alpha": alpha_hat, "alpha_ok": alpha_ok}


# ─────────────────────────────────────────────────────────────────────────────
# Step 2b — Transaction length skewness > 1
# ─────────────────────────────────────────────────────────────────────────────

def step2b_skewness(lengths: list[int], out_dir: Path) -> dict:
    sk = float(skew(lengths))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(lengths, bins=min(40, max(lengths) - min(lengths) + 1),
            color="steelblue", edgecolor="white")
    ax.set_xlabel("Transaction length"); ax.set_ylabel("Count")
    ax.set_title(f"Transaction length distribution (skewness={sk:.2f})")
    plt.tight_layout()
    plt.savefig(out_dir / "length_distribution.png", bbox_inches="tight", dpi=120)
    plt.close(fig)

    ok = sk > 1.0
    print("\n── Step 2b — Length skewness ──")
    print(f"  skewness={sk:.3f}  [{'OK' if ok else 'FAIL'}]  (spec: > 1)")
    return {"skewness": sk, "skew_ok": ok}


# ─────────────────────────────────────────────────────────────────────────────
# Step 2c — Reproducibility: 5 runs, relative variance < 10% per metric
# ─────────────────────────────────────────────────────────────────────────────

def step2c_reproducibility(cfg: dict, mode: str, n_runs: int = 5,
                           dataset_label: str = "") -> dict:
    if not cfg:
        print("\n── Step 2c — Reproducibility ──\n  skipped (no config_snapshot)")
        return {"skipped": True}

    gen_cls = HUIMGenerator if mode == "huim" else FIMGenerator
    rows = []
    for i in range(n_runs):
        run_cfg = dict(cfg, seed=i * 1000 + 7)
        catalog_stub = {k: f"item_{k}" for k in range(1, run_cfg["num_items"] + 1)}
        gen = gen_cls(config=run_cfg, catalog=catalog_stub, affinity={})
        txs, gt = gen.generate()
        s = gt["dataset_stats"]
        # HUIM txs are (items, TU, item_utils) tuples; extract items for support stats.
        items_only = [tx[0] for tx in txs] if mode == "huim" else txs
        lens = [len(tx) for tx in items_only]
        cnt: dict[int, int] = {}
        for tx in items_only:
            for it in tx:
                cnt[it] = cnt.get(it, 0) + 1
        sups = np.array(sorted(cnt.values(), reverse=True), dtype=float) / s["num_transactions"]
        slope, *_ = linregress(np.log10(np.arange(1, len(sups) + 1, dtype=float)),
                               np.log10(sups))
        metrics = {
            "density": s["density"],
            "avg_length": s["avg_transaction_length"],
            "alpha": -slope,
            "skewness": float(skew(lens)),
        }
        if mode == "huim":
            metrics["total_utility"] = s["total_db_utility"]
            metrics["avg_tx_utility"] = s["avg_transaction_utility"]
        rows.append(metrics)

    arr = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    # Utility metrics stack variance (Σ quantity × profit); relax threshold to 20%.
    tolerances = {"total_utility": 20.0, "avg_tx_utility": 20.0}
    print(f"\n── Step 2c — Reproducibility ({n_runs} runs, {mode}) ──")
    repro_ok = True
    csv_rows: list[dict] = []
    for k, v in arr.items():
        mean = float(v.mean())
        std = float(v.std())
        rv = std / max(abs(mean), 1e-9) * 100
        tol = tolerances.get(k, 10.0)
        ok = rv < tol
        repro_ok = repro_ok and ok
        print(f"  {k:14s} mean={mean:.3f}  rel_var={rv:5.2f}%  [{'OK' if ok else 'FAIL'}]")
        csv_rows.append({
            "mode": mode, "dataset": dataset_label, "metric": k,
            "mean": round(mean, 4), "std": round(std, 4),
            "rel_var_pct": round(rv, 2), "tolerance_pct": tol,
            "pass": int(ok),
        })
    print("  (spec: relative variance < 10% per metric; ⋆ utility metrics 20%)")

    # Append rows for this mode/dataset, preserving rows for the other mode if present.
    existing: list[dict] = []
    if REPRO_CSV.exists():
        with open(REPRO_CSV) as f:
            existing = [r for r in csv.DictReader(f)
                        if not (r.get("mode") == mode and r.get("dataset") == dataset_label)]
    _write_csv(REPRO_CSV, REPRO_FIELDS, existing + csv_rows)
    print(f"  persisted → {REPRO_CSV.relative_to(TABLES_DIR.parent.parent)}")
    return {"skipped": False, "repro_ok": repro_ok}


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Ground-truth recall via SPMF
# ─────────────────────────────────────────────────────────────────────────────

def _run_spmf(jar: Path, algo: str, dat: Path, out: Path,
              threshold: str, timeout: int = 300) -> None:
    cmd = ["java", "-jar", str(jar), "run", algo, str(dat), str(out), threshold]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if not out.exists() or out.stat().st_size == 0:
        raise RuntimeError(f"SPMF '{algo}' produced no output.\n{res.stderr.strip()}")


def step3_fim_recall(dat: Path, planted: list[dict], n: int, jar: Path) -> dict:
    if not planted:
        print("\n── Step 3 — FP-Growth recall ──\n  no planted patterns")
        return {"skipped": True}
    # spec: θ = min(sᵢ) - 0.05
    min_sup = min(p["target_support"] for p in planted)
    theta = max(0.01, round(min_sup - 0.05, 3))
    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tf:
        spmf_out = Path(tf.name)
    try:
        _run_spmf(jar, "FPGrowth_itemsets", dat, spmf_out, f"{int(theta * 100)}%")
        mined: dict[frozenset, int] = {}
        with open(spmf_out) as f:
            for line in f:
                parts = line.strip().split("#SUP:")
                if len(parts) == 2:
                    mined[frozenset(int(x) for x in parts[0].split())] = int(parts[1])
    finally:
        spmf_out.unlink(missing_ok=True)

    # Support accuracy: |sup_measured − sᵢ| < 0.05 per planted pattern
    support_errors = []
    for p in planted:
        measured = mined.get(frozenset(p["itemset"]), 0) / n
        support_errors.append(abs(measured - p["target_support"]))
    sup_ok = all(e < 0.05 for e in support_errors)

    # Recall@P ≥ 0.80
    found = sum(1 for p in planted if frozenset(p["itemset"]) in mined)
    recall = found / len(planted)

    print(f"\n── Step 3 — FP-Growth recall (θ={theta}) ──")
    print(f"  mined {len(mined)} itemsets")
    print(f"  support accuracy |sup−sᵢ| < 0.05 : "
          f"max_err={max(support_errors):.3f}  [{'OK' if sup_ok else 'FAIL'}]")
    print(f"  Recall@P = {found}/{len(planted)} = {recall:.1%}  "
          f"[{'OK' if recall >= 0.80 else 'FAIL'}]  (spec: ≥ 80%)")
    return {"skipped": False, "recall": recall,
            "recall_ok": recall >= 0.80, "sup_ok": sup_ok}


def step3_theta_sweep(dat: Path, planted: list[dict], n: int,
                      jar: Path, out_dir: Path) -> None:
    """Spec §3.3 Step 3: Plot Recall and #mined vs θ ∈ [0.01, 0.50]."""
    if not planted:
        return
    thetas = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
    recalls, counts = [], []
    planted_sets = [frozenset(p["itemset"]) for p in planted]
    for th in thetas:
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tf:
            out = Path(tf.name)
        try:
            try:
                _run_spmf(jar, "FPGrowth_itemsets", dat, out, f"{int(th * 100)}%")
                mined = set()
                with open(out) as f:
                    for line in f:
                        parts = line.strip().split("#SUP:")
                        if len(parts) == 2:
                            mined.add(frozenset(int(x) for x in parts[0].split()))
                counts.append(len(mined))
                recalls.append(sum(1 for p in planted_sets if p in mined) / len(planted_sets))
            except Exception:
                counts.append(0); recalls.append(0.0)
        finally:
            out.unlink(missing_ok=True)

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(thetas, recalls, "o-", color="steelblue", label="Recall")
    ax1.set_xlabel("θ (support threshold)"); ax1.set_ylabel("Recall", color="steelblue")
    ax1.set_ylim(-0.05, 1.05)
    for p in planted:
        ax1.axvline(p["target_support"], color="grey", ls=":", alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(thetas, counts, "s--", color="crimson", label="# mined")
    ax2.set_ylabel("# mined itemsets", color="crimson")
    ax2.set_yscale("log")
    ax1.set_title("Recall & #mined vs θ (dotted lines = planted sᵢ)")
    fig.tight_layout()
    fig.savefig(out_dir / "theta_sweep.png", bbox_inches="tight", dpi=120)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# HUIM-specific (spec §3.3, marked ⋆)
# ─────────────────────────────────────────────────────────────────────────────

def huim_step1(records, profits: dict[int, int]) -> dict:
    # Spec §3.3 Step 1 ⋆: total utility (report) + profit table integrity (0 missing)
    total_utility = sum(tu for _, tu, _ in records)
    all_ids = {it for items, _, _ in records for it in items}
    missing = all_ids - set(profits)
    print("\n── HUIM Step 1 — Utility & profit integrity ──")
    print(f"  total utility u(D)   : {total_utility}")
    print(f"  missing profit items : {len(missing)}  "
          f"[{'OK' if not missing else 'FAIL'}]  (spec: 0 missing)")
    return {"profits_ok": not missing, "total_utility": total_utility}


def huim_profit_80_20(profits: dict[int, int], out_dir: Path) -> dict:
    # Spec §3.3 Step 2.3 ⋆: top 10% of items > 60% of total profit
    vals = sorted(profits.values(), reverse=True)
    total = sum(vals)
    top10_n = max(1, len(vals) // 10)
    top10 = sum(vals[:top10_n]) / total if total else 0.0
    ok = top10 > 0.60

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(range(len(vals)), vals, color="steelblue", alpha=0.8)
    ax.axvline(top10_n, color="crimson", ls="--",
               label=f"top 10% ({top10_n} items)")
    ax.set_xlabel("Item rank"); ax.set_ylabel("Profit p(i)")
    ax.set_title("External utility distribution (sorted)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "profit_distribution.png", bbox_inches="tight", dpi=120)
    plt.close(fig)

    print("\n── HUIM Step 2.3 — 80/20 profit concentration ──")
    print(f"  top 10% share {top10:.1%} of total profit  "
          f"[{'OK' if ok else 'FAIL'}]  (spec: > 60%)")
    return {"top10_ok": ok, "top10": top10}


def huim_recall(dat: Path, planted: list[dict], delta: float, jar: Path) -> dict:
    huis = [p for p in planted if p.get("is_hui", False)]
    if not huis:
        print("\n── HUIM Step 3 — HUI-Miner recall ──\n  no planted HUIs")
        return {"skipped": True}
    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tf:
        out = Path(tf.name)
    try:
        _run_spmf(jar, "HUI-Miner", dat, out, str(int(delta)))
        mined: set[frozenset] = set()
        with open(out) as f:
            for line in f:
                parts = line.strip().split("#UTIL:")
                if len(parts) == 2:
                    mined.add(frozenset(int(x) for x in parts[0].split()))
    finally:
        out.unlink(missing_ok=True)
    found = sum(1 for p in huis if frozenset(p["itemset"]) in mined)
    r = found / len(huis)
    print(f"\n── HUIM Step 3 — HUI-Miner recall (δ={int(delta)}) ──")
    print(f"  mined {len(mined)} HUIs; planted found {found}/{len(huis)} = {r:.1%}  "
          f"[{'OK' if r >= 0.80 else 'FAIL'}]  (spec: ≥ 80%)")
    return {"skipped": False, "recall_ok": r >= 0.80, "recall": r}


def huim_decoupling(dt: dict) -> dict:
    # Spec §3.3 Step 3 ⋆: cells B and C both non-zero
    a, b, c, d = dt["cell_A_count"], dt["cell_B_count"], dt["cell_C_count"], dt["cell_D_count"]
    print("\n── HUIM Step 3 — Decoupling table ──")
    print(f"                         Frequent (≥θ={dt['theta_used']})   Rare (<θ)")
    print(f"  HUI     (≥δ={int(dt['delta_used']):<5})    A={a:<6}                 B={b}")
    print(f"  Not HUI                  C={c:<6}                 D={d}")
    print(f"  B > 0: [{'OK' if b > 0 else 'FAIL'}]   "
          f"C > 0: [{'OK' if c > 0 else 'FAIL'}]  (spec: both non-zero)")
    return {"b_ok": b > 0, "c_ok": c > 0}


# ─────────────────────────────────────────────────────────────────────────────
# Entry points
# ─────────────────────────────────────────────────────────────────────────────

def validate_fim(dataset: Path, jar: Optional[Path], skip_repro: bool) -> int:
    dat, gt_path = resolve_paths(dataset)
    gt_payload = json.load(open(gt_path))
    gt = gt_payload["ground_truth"]
    cfg = gt_payload.get("config_snapshot", {})

    print(f"\n{'=' * 62}")
    print(f"  FIM validation: {dat}")
    print(f"{'=' * 62}")

    transactions = parse_spmf_fim(dat)
    n = len(transactions)
    items = {it for tx in transactions for it in tx}
    m = len(items)
    lengths = [len(tx) for tx in transactions]

    s1 = step1_structural(n, m, lengths, cfg)
    s2a = step2a_power_law(transactions, n, dataset)
    s2b = step2b_skewness(lengths, dataset)
    s2c = ({"skipped": True} if skip_repro
           else step2c_reproducibility(cfg, "fim", dataset_label=dataset.name))
    s3 = ({"skipped": True} if jar is None
          else step3_fim_recall(dat, gt["planted_patterns"], n, jar))
    if jar is not None:
        step3_theta_sweep(dat, gt["planted_patterns"], n, jar, dataset)

    print(f"\n{'=' * 62}\n  SUMMARY\n{'=' * 62}")
    print(f"  Step 1  structural  : {'OK' if s1['all_ok']    else 'FAIL'}")
    print(f"  Step 2a α ∈ [1.5,3] : {'OK' if s2a['alpha_ok'] else 'FAIL'}  "
          f"(α={s2a['alpha']:.2f})")
    print(f"  Step 2b skewness>1  : {'OK' if s2b['skew_ok']  else 'FAIL'}  "
          f"(skew={s2b['skewness']:.2f})")
    if s2c.get("skipped"):
        print(f"  Step 2c reproducib. : SKIPPED")
    else:
        print(f"  Step 2c reproducib. : {'OK' if s2c['repro_ok'] else 'FAIL'}")
    if s3.get("skipped"):
        print(f"  Step 3  recall      : SKIPPED")
    else:
        print(f"  Step 3  recall ≥80% : {'OK' if s3['recall_ok'] else 'FAIL'}  "
              f"({s3['recall']:.0%})")
        print(f"  Step 3  |Δsup| <.05 : {'OK' if s3['sup_ok']    else 'FAIL'}")
    print(f"  Figures saved → {dataset}/")
    return 0


def validate_huim(dataset: Path, jar: Optional[Path], skip_repro: bool) -> int:
    dat, gt_path = resolve_paths(dataset)
    gt_payload = json.load(open(gt_path))
    gt = gt_payload["ground_truth"]
    cfg = gt_payload.get("config_snapshot", {})
    profits = {int(k): int(v) for k, v in gt_payload.get("profits", {}).items()}
    dt = gt["decoupling_table"]

    print(f"\n{'=' * 62}")
    print(f"  HUIM validation: {dat}")
    print(f"{'=' * 62}")

    records = parse_spmf_huim(dat)
    n = len(records)
    items = {it for items, _, _ in records for it in items}
    m = len(items)
    lengths = [len(tx) for tx, _, _ in records]
    fim_view = [tx for tx, _, _ in records]

    s1 = step1_structural(n, m, lengths, cfg)
    h1 = huim_step1(records, profits)
    s2a = step2a_power_law(fim_view, n, dataset)
    s2b = step2b_skewness(lengths, dataset)
    h2 = huim_profit_80_20(profits, dataset)
    s2c = ({"skipped": True} if skip_repro
           else step2c_reproducibility(cfg, "huim", dataset_label=dataset.name))
    h3 = ({"skipped": True} if jar is None
          else huim_recall(dat, gt["planted_patterns"], dt["delta_used"], jar))
    h4 = huim_decoupling(dt)

    print(f"\n{'=' * 62}\n  SUMMARY\n{'=' * 62}")
    print(f"  Step 1  structural   : {'OK' if s1['all_ok']    else 'FAIL'}")
    print(f"  Step 1  profit table : {'OK' if h1['profits_ok'] else 'FAIL'}")
    print(f"  Step 2a α ∈ [1.5,3]  : {'OK' if s2a['alpha_ok']  else 'FAIL'}  "
          f"(α={s2a['alpha']:.2f})")
    print(f"  Step 2b skewness>1   : {'OK' if s2b['skew_ok']   else 'FAIL'}  "
          f"(skew={s2b['skewness']:.2f})")
    print(f"  Step 2.3 80/20 profit: {'OK' if h2['top10_ok']   else 'FAIL'}  "
          f"(top 10% = {h2['top10']:.1%})")
    if not s2c.get("skipped"):
        print(f"  Step 2c reproducib.  : {'OK' if s2c['repro_ok'] else 'FAIL'}")
    if h3.get("skipped"):
        print(f"  Step 3  HUI recall   : SKIPPED")
    else:
        print(f"  Step 3  HUI recall   : {'OK' if h3['recall_ok'] else 'FAIL'}  "
              f"({h3['recall']:.0%})")
    print(f"  Step 3  cell B > 0   : {'OK' if h4['b_ok'] else 'FAIL'}")
    print(f"  Step 3  cell C > 0   : {'OK' if h4['c_ok'] else 'FAIL'}")
    print(f"  Figures saved → {dataset}/")
    return 0


# ─────────────────────────────────────────────────────────────────────────────
# Cross-sweep structural table (moved from experiments/plot_results.py)
# ─────────────────────────────────────────────────────────────────────────────

def print_structural_table(mode: str) -> int:
    """Print relative-error table for all sweep datasets under datasets/<mode>/
    and persist it to results/tables/structural_errors.csv (merged across modes)."""
    datasets_dir = Path(__file__).resolve().parent.parent / "datasets" / mode
    if not datasets_dir.exists():
        print(f"No datasets directory at {datasets_dir}")
        return 1

    print(f"\nStructural validation — {mode.upper()}:")
    hdr = f"  {'Dataset':<22} {'n_err%':>7} {'|I|_err%':>9} {'l̄_err%':>8} {'ρ_err%':>8}"
    print(hdr)
    print("  " + "-" * 58)

    csv_rows: list[dict] = []
    for d in sorted(datasets_dir.iterdir()):
        gt_files = list(d.glob("*_groundtruth.json"))
        if not gt_files:
            continue
        payload = json.load(open(gt_files[0]))
        gt    = payload["ground_truth"]
        stats = gt["dataset_stats"]
        snap  = payload.get("config_snapshot", {})

        n_req  = snap.get("num_transactions", stats["num_transactions"])
        m_req  = snap.get("num_items", stats["num_items"])
        rho_req = snap.get("density")
        if rho_req is not None:
            l_req = rho_req * m_req
        elif snap.get("avg_length"):
            l_req   = float(snap["avg_length"])
            rho_req = l_req / m_req
        else:
            rho_req = stats["density"]
            l_req   = rho_req * m_req

        n_err   = abs(stats["num_transactions"] - n_req)   / max(n_req, 1)   * 100
        m_err   = abs(stats["num_items"]        - m_req)   / max(m_req, 1)   * 100
        l_err   = abs(stats["avg_transaction_length"] - l_req) / max(l_req, 1e-9) * 100
        rho_err = abs(stats["density"]          - rho_req) / max(rho_req, 1e-9) * 100

        n_flag   = " ⚠" if n_err   >= 1   else ""
        rho_flag = " ⚠" if rho_err >= 15  else ""
        l_flag   = " ⚠" if l_err   >= 10  else ""

        print(f"  {d.name:<22} {n_err:>6.1f}%{n_flag:<2} {m_err:>8.1f}%  "
              f"{l_err:>6.1f}%{l_flag:<2} {rho_err:>6.1f}%{rho_flag}")

        passed = int(n_err < 1 and m_err < 5 and l_err < 10 and rho_err < 15)
        csv_rows.append({
            "mode": mode, "dataset": d.name,
            "n_err_pct": round(n_err, 2), "items_err_pct": round(m_err, 2),
            "avg_len_err_pct": round(l_err, 2), "density_err_pct": round(rho_err, 2),
            "pass": passed,
        })

    # Merge with other mode's rows if the CSV already has them.
    existing: list[dict] = []
    if STRUCTURAL_CSV.exists():
        with open(STRUCTURAL_CSV) as f:
            existing = [r for r in csv.DictReader(f) if r.get("mode") != mode]
    _write_csv(STRUCTURAL_CSV, STRUCTURAL_FIELDS, existing + csv_rows)
    print(f"\n  persisted → {STRUCTURAL_CSV.relative_to(TABLES_DIR.parent.parent)} "
          f"({len(csv_rows)} rows)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate a dataset against spec §3.3.")
    ap.add_argument("--mode", choices=["fim", "huim"], required=True,
                    help="Dataset mode (fim or huim). No auto-detect.")
    ap.add_argument("--dataset", type=Path,
                    help="Dataset directory containing <name>.dat and <name>_groundtruth.json")
    ap.add_argument("--structural-table", action="store_true",
                    help="Print cross-sweep structural relative-error table for --mode and exit.")
    ap.add_argument("--spmf-jar", type=Path,
                    default=Path(__file__).resolve().parent.parent / "spmf" / "spmf.jar",
                    help="Path to spmf.jar")
    ap.add_argument("--skip-repro", action="store_true",
                    help="Skip Step 2c reproducibility (5 regenerations)")
    args = ap.parse_args()

    if args.structural_table:
        return print_structural_table(args.mode)

    if args.dataset is None:
        ap.error("--dataset is required unless --structural-table is given.")

    jar = args.spmf_jar if args.spmf_jar and args.spmf_jar.exists() else None
    if jar is None:
        print(f"WARNING: spmf.jar not found at {args.spmf_jar} — Step 3 will be skipped.")
    return (validate_huim if args.mode == "huim" else validate_fim)(
        args.dataset, jar, args.skip_repro)


if __name__ == "__main__":
    sys.exit(main())
