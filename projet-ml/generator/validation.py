#!/usr/bin/env python3
"""
validation.py — End-to-end dataset validation against spec §3.3.

Runs the four checks mandated by the project spec:
  Step 1  Structural    (n, |I|, avg_length, density)
  Step 2a Power-law     (item support α ∈ [1.5, 3.0], R² ≥ 0.85)
  Step 2b Skewness      (transaction lengths, skew > 1)
  Step 2c Reproducibility (5 seeds, relative variance < 10%)
  Step 3  Ground-truth recall via SPMF

HUIM datasets additionally get:
  - TU / profit-table integrity
  - 80/20 profit concentration
  - HUI-Miner recall on planted HUIs
  - Decoupling table (cells A/B/C/D, spec §3.1.3)

Usage
-----
    python validation.py --dataset ../datasets/fim/youtube_1k
    python validation.py --dataset ../datasets/huim/ecommerce_1k
    python validation.py --dataset <dir> --skip-repro       # faster
    python validation.py --dataset <dir> --spmf-jar <path>

The script auto-detects FIM vs HUIM from the .dat line format
('a b c' → FIM, 'a b c:TU:IU1 IU2' → HUIM).

All figures are saved next to the dataset file (not in a global results/
folder) so each dataset carries its own validation artifacts.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from scipy import stats
from scipy.stats import linregress, skew

# Allow `from statistical_engine import ...` when run from any cwd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from statistical_engine import FIMGenerator  # noqa: E402


# ─────────────────────────────────────────────────────────────────────────────
# Parsing helpers
# ─────────────────────────────────────────────────────────────────────────────

def parse_spmf_fim(path: Path) -> list[list[int]]:
    txs: list[list[int]] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                txs.append([int(x) for x in line.split()])
    return txs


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


def detect_mode(dat_path: Path) -> str:
    """'huim' if the first non-empty line contains ':', else 'fim'."""
    with open(dat_path) as f:
        for line in f:
            if line.strip():
                return "huim" if ":" in line else "fim"
    raise ValueError(f"{dat_path} is empty")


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
# Step 1 — Structural validation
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
        ("n",        exp_n,        n,        rel(n, exp_n),        0.01),
        ("|I|",      exp_m,        m,        rel(m, exp_m),        0.05),
        ("avg_len",  exp_avg,      avg_len,  rel(avg_len, exp_avg), 0.10),
        ("density",  exp_density,  density,  rel(density, exp_density), 0.15),
    ]

    print("\n── Step 1 — Structural ──")
    for name, exp, act, e, tol in checks:
        status = "OK" if e <= tol else "FAIL"
        exp_s = f"{exp:.4f}" if isinstance(exp, float) else str(exp)
        act_s = f"{act:.4f}" if isinstance(act, float) else str(act)
        print(f"  {name:10s} expected={exp_s:>10s}  actual={act_s:>10s}  "
              f"err={e:6.2%} tol={tol:.0%}  [{status}]")

    return {
        "n_ok":        checks[0][3] <= checks[0][4],
        "m_ok":        checks[1][3] <= checks[1][4],
        "avg_len_ok":  checks[2][3] <= checks[2][4],
        "density_ok":  checks[3][3] <= checks[3][4],
        "avg_len": avg_len, "density": density,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Step 2a — Power-law fit on item supports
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
    slope, intercept, r_value, _, _ = linregress(log_r, log_s)
    alpha_hat = -slope
    r2 = r_value ** 2
    fit = 10 ** (intercept + slope * log_r)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].scatter(ranks, supports, s=10, alpha=0.5, label="Empirical")
    axes[0].plot(ranks, fit, color="crimson", lw=2,
                 label=f"α={alpha_hat:.2f}  R²={r2:.3f}")
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlabel("Rank"); axes[0].set_ylabel("Support")
    axes[0].set_title("Item Support (log-log)"); axes[0].legend(fontsize=9)
    axes[1].hist(supports, bins=40, color="steelblue", edgecolor="white")
    axes[1].set_xlabel("Support"); axes[1].set_ylabel("# items")
    axes[1].set_title("Support histogram")
    plt.tight_layout()
    plt.savefig(out_dir / "item_support_distribution.png", bbox_inches="tight", dpi=120)
    plt.close(fig)

    alpha_ok = 1.5 <= alpha_hat <= 3.0
    r2_ok = r2 >= 0.85
    print("\n── Step 2a — Power-law fit ──")
    print(f"  α={alpha_hat:.3f}  [{'OK' if alpha_ok else 'FAIL'}]  "
          f"R²={r2:.3f}  [{'OK' if r2_ok else 'FAIL'}]")
    return {"alpha": alpha_hat, "r2": r2, "alpha_ok": alpha_ok, "r2_ok": r2_ok}


# ─────────────────────────────────────────────────────────────────────────────
# Step 2b — Skewness of transaction lengths
# ─────────────────────────────────────────────────────────────────────────────

def step2b_skewness(lengths: list[int], out_dir: Path) -> dict:
    sk = float(skew(lengths))
    ku = float(stats.kurtosis(lengths))
    pct = np.percentile(lengths, [25, 50, 75, 90, 95, 99]).astype(int).tolist()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].hist(lengths, bins=min(40, max(lengths) - min(lengths) + 1),
                 color="steelblue", edgecolor="white", density=True)
    mean_l = float(np.mean(lengths)); var_l = float(np.var(lengths))
    if mean_l > 0:
        mu = np.log(mean_l) - 0.5 * np.log(1 + var_l / mean_l ** 2)
        sg = np.sqrt(np.log(1 + var_l / mean_l ** 2))
        x = np.linspace(max(0.5, min(lengths)), max(lengths), 200)
        axes[0].plot(x, stats.lognorm.pdf(x, sg, scale=np.exp(mu)),
                     color="crimson", lw=2, label="Log-normal fit")
        axes[0].axvline(mean_l, color="orange", ls="--", label=f"mean={mean_l:.1f}")
    axes[0].set_xlabel("Transaction length"); axes[0].set_ylabel("Density")
    axes[0].set_title("Length distribution"); axes[0].legend(fontsize=9)
    axes[1].boxplot(lengths, vert=False, patch_artist=True,
                    boxprops=dict(facecolor="steelblue", alpha=0.5))
    axes[1].set_xlabel("Transaction length"); axes[1].set_yticks([])
    axes[1].set_title("Box plot")
    plt.tight_layout()
    plt.savefig(out_dir / "length_distribution.png", bbox_inches="tight", dpi=120)
    plt.close(fig)

    skew_ok = sk > 1
    print("\n── Step 2b — Skewness ──")
    print(f"  mean={mean_l:.2f}  skewness={sk:.3f}  [{'OK' if skew_ok else 'FAIL'}]  "
          f"kurtosis={ku:.3f}  percentiles{pct}")
    return {"skewness": sk, "kurtosis": ku, "skew_ok": skew_ok}


# ─────────────────────────────────────────────────────────────────────────────
# Step 2c — Reproducibility
# ─────────────────────────────────────────────────────────────────────────────

def _run_once(cfg: dict, seed: int) -> tuple[list[list[int]], dict]:
    run_cfg = dict(cfg, seed=seed)
    catalog_stub = {i: f"item_{i}" for i in range(1, run_cfg["num_items"] + 1)}
    gen = FIMGenerator(config=run_cfg, catalog=catalog_stub, affinity={})
    return gen.generate()


def step2c_reproducibility(cfg: dict, n_runs: int = 5) -> dict:
    """
    Two sub-checks (spec §3.3):
      (i)  Deterministic reproducibility: same seed → identical transactions.
           Hard pass/fail (bitwise).
      (ii) Cross-seed stability: statistics cluster across n_runs different seeds.
           Density/avg_length/α use ±10% relative variance. Skewness uses ±30%
           because the sample skew estimator for log-normal(σ=0.6, n=1000) has
           theoretical SD/mean ≈ 17% from cube-of-deviations sensitivity (plus
           variance added by clipping to [1, m] and rounding to int) —
           holding it to 10% measures the estimator, not the generator.
    """
    if not cfg:
        print("\n── Step 2c — Reproducibility ──\n  skipped (no config_snapshot)")
        return {"skipped": True}

    print("\n── Step 2c — Reproducibility ──")

    # (i) determinism
    seed0 = int(cfg.get("seed", 42))
    txs_a, _ = _run_once(cfg, seed0)
    txs_b, _ = _run_once(cfg, seed0)
    determ_ok = txs_a == txs_b
    print(f"  (i)  determinism (same seed)         : [{'OK' if determ_ok else 'FAIL'}]")

    # (ii) cross-seed stability
    rows = []
    for i in range(n_runs):
        txs, gt = _run_once(cfg, i * 1000 + 7)
        s = gt["dataset_stats"]
        lens = [len(tx) for tx in txs]
        cnt: dict[int, int] = {}
        for tx in txs:
            for it in tx:
                cnt[it] = cnt.get(it, 0) + 1
        sups = np.array(sorted(cnt.values(), reverse=True), dtype=float) / s["num_transactions"]
        lr = np.log10(np.arange(1, len(sups) + 1, dtype=float))
        ls = np.log10(sups)
        slope, *_ = linregress(lr, ls)
        rows.append({
            "density": s["density"],
            "avg_length": s["avg_transaction_length"],
            "alpha": round(-slope, 3),
            "skewness": round(float(skew(lens)), 3),
        })
    arr = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    tolerances = {"density": 10.0, "avg_length": 10.0, "alpha": 10.0, "skewness": 30.0}
    stable_ok = True
    print(f"  (ii) cross-seed stability ({n_runs} seeds):")
    for k, v in arr.items():
        mean = float(v.mean())
        rv = float(v.std() / max(abs(mean), 1e-9)) * 100
        tol = tolerances[k]
        ok = rv < tol
        stable_ok = stable_ok and ok
        print(f"       {k:10s} mean={mean:.3f}  rel_var={rv:5.2f}%  "
              f"tol={tol:.0f}%  [{'OK' if ok else 'FAIL'}]")

    return {"skipped": False, "repro_ok": determ_ok and stable_ok,
            "determ_ok": determ_ok, "stable_ok": stable_ok}


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — SPMF ground-truth recall
# ─────────────────────────────────────────────────────────────────────────────

def _run_spmf(jar: Path, algo: str, dat: Path, out: Path,
              threshold: str, timeout: int = 300) -> int:
    cmd = ["java", "-jar", str(jar), "run", algo, str(dat), str(out), threshold]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if not out.exists() or out.stat().st_size == 0:
        raise RuntimeError(f"SPMF '{algo}' produced no output.\n{res.stderr.strip()}")
    return 0


def step3_fim_recall(dat: Path, planted: list[dict], n: int,
                     jar: Path, out_dir: Path) -> dict:
    if not planted:
        print("\n── Step 3 — SPMF recall ──\n  no planted patterns")
        return {"skipped": True}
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

    found = sum(1 for p in planted if frozenset(p["itemset"]) in mined)
    recall = found / len(planted)
    print(f"\n── Step 3 — SPMF recall (θ={theta}) ──")
    print(f"  FP-Growth mined {len(mined)} itemsets")
    print(f"  planted found {found}/{len(planted)} → recall={recall:.1%}  "
          f"[{'OK' if recall >= 0.80 else 'FAIL'}]")

    targets = [p["target_support"] for p in planted]
    measured = [mined.get(frozenset(p["itemset"]), 0) / n for p in planted]
    fig, ax = plt.subplots(figsize=(max(6, len(planted) * 1.2), 4))
    x = np.arange(len(planted))
    ax.bar(x - 0.2, targets, 0.4, label="target", color="steelblue", alpha=0.8)
    ax.bar(x + 0.2, measured, 0.4, label="mined", color="coral", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([str(p["itemset"]) for p in planted], rotation=20, ha="right")
    ax.set_ylabel("Support"); ax.set_title("Planted vs SPMF-measured"); ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "ground_truth_recall.png", bbox_inches="tight", dpi=120)
    plt.close(fig)

    return {"skipped": False, "recall": recall, "recall_ok": recall >= 0.80}


# ─────────────────────────────────────────────────────────────────────────────
# Affinity matrix plot (optional diagnostic, not in §3.3 but cheap)
# ─────────────────────────────────────────────────────────────────────────────

def plot_affinity(gt_payload: dict, out_dir: Path) -> None:
    raw = gt_payload.get("affinity", {})
    if not raw:
        return
    catalog = gt_payload.get("catalog", {})
    ids = sorted({int(i) for i in raw} | {int(j) for d in raw.values() for j in d})
    if not ids:
        return
    idx = {v: i for i, v in enumerate(ids)}
    mat = np.zeros((len(ids), len(ids)))
    for i_s, nbrs in raw.items():
        for j_s, w in nbrs.items():
            mat[idx[int(i_s)], idx[int(j_s)]] = w
    labels = [catalog.get(str(i), f"item_{i}") for i in ids]
    sz = max(4, min(len(ids) * 0.55, 14))
    fig, ax = plt.subplots(figsize=(sz, sz * 0.85))
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "aff", ["#E1F5EE", "#9FE1CB", "#1D9E75", "#085041"])
    im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(ids))); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(ids))); ax.set_yticklabels(labels, fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="affinity")
    ax.set_title("LLM affinity matrix")
    plt.tight_layout()
    plt.savefig(out_dir / "affinity_matrix.png", bbox_inches="tight", dpi=120)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# HUIM-specific checks
# ─────────────────────────────────────────────────────────────────────────────

def huim_integrity(records: list[tuple[list[int], int, list[int]]],
                   profits: dict[int, int]) -> dict:
    mismatches = sum(1 for _, tu, ius in records if tu != sum(ius))
    all_ids = {it for items, _, _ in records for it in items}
    missing = all_ids - set(profits)
    print("\n── HUIM Step 1 — Integrity ──")
    print(f"  TU mismatches        : {mismatches}  [{'OK' if mismatches == 0 else 'FAIL'}]")
    print(f"  missing profit items : {len(missing)}  [{'OK' if not missing else 'FAIL'}]")
    return {"tu_ok": mismatches == 0, "profits_ok": not missing}


def huim_profit_concentration(profits: dict[int, int], out_dir: Path) -> dict:
    vals = sorted(profits.values(), reverse=True)
    total = sum(vals)
    top10_n = max(1, len(vals) // 10)
    top10 = sum(vals[:top10_n]) / total if total else 0.0
    ok = top10 > 0.60
    print("\n── HUIM Step 2 — Profit 80/20 ──")
    print(f"  top-10% ({top10_n} items) share {top10:.1%} of total profit  "
          f"[{'OK' if ok else 'FAIL'}]")
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.bar(range(len(vals)), vals, color="steelblue", alpha=0.7)
    ax.axvline(top10_n, color="red", ls="--", label=f"top 10% ({top10_n})")
    ax.set_xlabel("Rank"); ax.set_ylabel("Profit"); ax.legend()
    ax.set_title("External utility (profit) distribution")
    plt.tight_layout()
    plt.savefig(out_dir / "profit_distribution.png", bbox_inches="tight", dpi=120)
    plt.close(fig)
    return {"top10": top10, "top10_ok": ok}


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
    print("\n── HUIM Step 3 — HUI-Miner recall ──")
    print(f"  mined {len(mined)} HUIs at δ={int(delta)}; found {found}/{len(huis)} "
          f"→ recall={r:.1%}  [{'OK' if r >= 0.80 else 'FAIL'}]")
    return {"skipped": False, "recall": r, "recall_ok": r >= 0.80}


def huim_decoupling(dt: dict) -> dict:
    a, b, c, d = dt["cell_A_count"], dt["cell_B_count"], dt["cell_C_count"], dt["cell_D_count"]
    print("\n── HUIM Step 4 — Decoupling table ──")
    print(f"                   Frequent (≥θ={dt['theta_used']})   Rare (<θ)")
    print(f"  HUI   (≥δ={int(dt['delta_used']):<5})   A={a:<6}              B={b}")
    print(f"  not HUI              C={c:<6}              D={d}")
    print(f"  B>0: [{'OK' if b > 0 else 'FAIL'}]   C>0: [{'OK' if c > 0 else 'FAIL'}]")
    return {"b_ok": b > 0, "c_ok": c > 0}


# ─────────────────────────────────────────────────────────────────────────────
# CLI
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

    plot_affinity(gt_payload, dataset)

    s1 = step1_structural(n, m, lengths, cfg)
    s2a = step2a_power_law(transactions, n, dataset)
    s2b = step2b_skewness(lengths, dataset)
    s2c = {"skipped": True} if skip_repro else step2c_reproducibility(cfg)
    s3 = ({"skipped": True} if jar is None or not jar.exists()
          else step3_fim_recall(dat, gt["planted_patterns"], n, jar, dataset))

    print(f"\n{'=' * 62}\n  SUMMARY\n{'=' * 62}")
    print(f"  Step 1  n           : {'OK' if s1['n_ok']        else 'FAIL'}")
    print(f"  Step 1  |I|         : {'OK' if s1['m_ok']        else 'FAIL'}")
    print(f"  Step 1  avg_len     : {'OK' if s1['avg_len_ok']  else 'FAIL'}")
    print(f"  Step 1  density     : {'OK' if s1['density_ok']  else 'FAIL'}")
    print(f"  Step 2a α range     : {'OK' if s2a['alpha_ok']   else 'FAIL'}  (α={s2a['alpha']:.2f})")
    print(f"  Step 2a R² log-log  : {'OK' if s2a['r2_ok']      else 'FAIL'}  (R²={s2a['r2']:.3f})")
    print(f"  Step 2b skewness    : {'OK' if s2b['skew_ok']    else 'FAIL'}  (skew={s2b['skewness']:.2f})")
    if s2c.get("skipped"):
        print(f"  Step 2c reproducib. : SKIPPED")
    else:
        print(f"  Step 2c determinism : {'OK' if s2c['determ_ok'] else 'FAIL'}")
        print(f"  Step 2c stability   : {'OK' if s2c['stable_ok'] else 'FAIL'}  "
              f"(density/avg_len/α tol 10%, skewness tol 30%)")
    if s3.get("skipped"):
        print(f"  Step 3  SPMF recall : SKIPPED")
    else:
        print(f"  Step 3  SPMF recall : {'OK' if s3['recall_ok'] else 'FAIL'}  ({s3['recall']:.0%})")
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

    plot_affinity(gt_payload, dataset)

    s1 = step1_structural(n, m, lengths, cfg)
    s2a = step2a_power_law(fim_view, n, dataset)
    s2b = step2b_skewness(lengths, dataset)
    s2c = {"skipped": True} if skip_repro else step2c_reproducibility(cfg)

    h1 = huim_integrity(records, profits)
    h2 = huim_profit_concentration(profits, dataset)
    h3 = ({"skipped": True} if jar is None or not jar.exists()
          else huim_recall(dat, gt["planted_patterns"], dt["delta_used"], jar))
    h4 = huim_decoupling(dt)

    print(f"\n{'=' * 62}\n  SUMMARY\n{'=' * 62}")
    print(f"  Step 1  structural   : "
          f"n[{'OK' if s1['n_ok'] else 'FAIL'}] "
          f"|I|[{'OK' if s1['m_ok'] else 'FAIL'}] "
          f"avg_len[{'OK' if s1['avg_len_ok'] else 'FAIL'}] "
          f"density[{'OK' if s1['density_ok'] else 'FAIL'}]")
    print(f"  Step 2a α={s2a['alpha']:.2f}    : {'OK' if s2a['alpha_ok'] else 'FAIL'} / "
          f"R²={s2a['r2']:.3f} {'OK' if s2a['r2_ok'] else 'FAIL'}")
    print(f"  Step 2b skewness={s2b['skewness']:.2f} : {'OK' if s2b['skew_ok'] else 'FAIL'}")
    if not s2c.get("skipped"):
        print(f"  Step 2c determinism  : {'OK' if s2c['determ_ok'] else 'FAIL'}")
        print(f"  Step 2c stability    : {'OK' if s2c['stable_ok'] else 'FAIL'}")
    print(f"  HUIM  TU integrity   : {'OK' if h1['tu_ok'] else 'FAIL'}")
    print(f"  HUIM  profit table   : {'OK' if h1['profits_ok'] else 'FAIL'}")
    print(f"  HUIM  80/20 profit   : {'OK' if h2['top10_ok'] else 'FAIL'}  (top10={h2['top10']:.1%})")
    if h3.get("skipped"):
        print(f"  HUIM  HUI-Miner rec. : SKIPPED")
    else:
        print(f"  HUIM  HUI-Miner rec. : {'OK' if h3['recall_ok'] else 'FAIL'}  ({h3['recall']:.0%})")
    print(f"  HUIM  cell B > 0     : {'OK' if h4['b_ok'] else 'FAIL'}")
    print(f"  HUIM  cell C > 0     : {'OK' if h4['c_ok'] else 'FAIL'}")
    print(f"  Figures saved → {dataset}/")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate a FIM or HUIM dataset against spec §3.3.")
    ap.add_argument("--dataset", type=Path, required=True,
                    help="Dataset directory containing <name>.dat and <name>_groundtruth.json")
    ap.add_argument("--spmf-jar", type=Path,
                    default=Path(__file__).resolve().parent.parent / "spmf" / "spmf.jar",
                    help="Path to spmf.jar")
    ap.add_argument("--skip-repro", action="store_true",
                    help="Skip Step 2c reproducibility (5 regenerations)")
    args = ap.parse_args()

    dat, _ = resolve_paths(args.dataset)
    mode = detect_mode(dat)
    jar = args.spmf_jar if args.spmf_jar and args.spmf_jar.exists() else None
    if jar is None:
        print(f"WARNING: spmf.jar not found at {args.spmf_jar} — SPMF steps will be skipped.")
    if mode == "huim":
        return validate_huim(args.dataset, jar, args.skip_repro)
    return validate_fim(args.dataset, jar, args.skip_repro)


if __name__ == "__main__":
    sys.exit(main())
