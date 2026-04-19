#!/usr/bin/env python3
"""
plot_results.py — Generate OFAT trend-curve figures from fim_metrics.csv / huim_metrics.csv.

Produces one PNG per sweep dimension, saved to results/figures/.
Also prints a structural validation table (relative errors per dataset).

Usage (from projet-ml/):
    python experiments/plot_results.py          # FIM + HUIM
    python experiments/plot_results.py --mode fim
    python experiments/plot_results.py --mode huim
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT        = Path(__file__).resolve().parent.parent
FIGURES_DIR = ROOT / "results" / "figures"
FIM_CSV     = ROOT / "results" / "tables" / "fim_metrics.csv"
HUIM_CSV    = ROOT / "results" / "tables" / "huim_metrics.csv"

# ── Dimension metadata ─────────────────────────────────────────────────────────
# Maps dim-name → (x-axis label, value type)
FIM_DIMS: dict[str, tuple[str, type]] = {
    "density":    ("Global density ρ",                       float),
    "size":       ("Database size |D|",                      int),
    "avg_length": ("Avg. transaction length $\\bar{l}$",     float),
    "noise":      ("Noise ratio η",                          float),
    "vocab":      ("Vocabulary size |I|",                    int),
    "patterns":   ("Number of planted patterns P",           int),
}

HUIM_DIMS: dict[str, tuple[str, type]] = {
    "delta":          ("δ multiplier (× calibrated δ)",         float),
    "decouple_ratio": ("HUI/frequent decoupling ratio $r_u$",  float),
    "profit_dist":    ("Profit distribution",                  str),
    "qmax":           ("Max quantity $Q_{max}$",               int),
}

# ── CSV loading ────────────────────────────────────────────────────────────────

def _load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))

# ── Parsing ────────────────────────────────────────────────────────────────────

def _parse_x(remainder: str, dtype: type):
    """Convert the suffix of a dataset name to the appropriate type."""
    if dtype is str:
        return remainder.replace("_", " ")
    # Strip trailing 'pct' suffix (used by delta sweep: e.g. '70pct' → 0.70)
    if remainder.endswith("pct"):
        try:
            return dtype(float(remainder[:-3]) / 100)
        except ValueError:
            pass
    # Try plain conversion first, then underscore→dot for floats like "0_01"
    for candidate in (remainder, remainder.replace("_", ".")):
        try:
            return dtype(float(candidate)) if dtype is not str else candidate
        except ValueError:
            pass
    return remainder


def _group_by_dim(
    rows: list[dict],
    dims: dict[str, tuple[str, type]],
) -> dict[str, list[tuple]]:
    """Group rows by dimension, returning {dim: [(x_val, algo, row)]}."""
    groups: dict[str, list] = {}
    for row in rows:
        dataset = row["dataset"]
        for dim, (_, dtype) in dims.items():
            prefix = dim + "_"
            if dataset.startswith(prefix):
                x_val = _parse_x(dataset[len(prefix):], dtype)
                groups.setdefault(dim, []).append((x_val, row["algorithm"], row))
                break
    return groups

# ── Plotting ───────────────────────────────────────────────────────────────────

def _plot_dim(
    dim: str,
    entries: list[tuple],
    xlabel: str,
    metrics: list[tuple[str, str]],
    out_path: Path,
    title: str,
) -> None:
    """
    One figure per dimension, one subplot per metric.
    metrics: [(csv_column, y_label), ...]
    """
    algos  = sorted({a for _, a, _ in entries})
    x_vals = sorted({x for x, _, _ in entries}, key=lambda v: (isinstance(v, str), v))
    is_cat = isinstance(x_vals[0], str) if x_vals else False

    n = len(metrics)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 3.8), squeeze=False)
    fig.suptitle(title, fontsize=10, y=1.01)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for col, (col_name, y_label) in enumerate(metrics):
        ax = axes[0, col]
        for ai, algo in enumerate(algos):
            xs, ys = [], []
            for xv in x_vals:
                match = [r for (x, a, r) in entries if x == xv and a == algo]
                if match:
                    raw = match[0].get(col_name, "")
                    try:
                        ys.append(float(raw))
                        xs.append(xv)
                    except (ValueError, TypeError):
                        pass
            if not xs:
                continue

            c = colors[ai % len(colors)]
            if is_cat:
                x_pos = [i + ai * 0.35 for i in range(len(xs))]
                ax.bar(x_pos, ys, width=0.3, label=algo, color=c)
                ax.set_xticks(range(len(x_vals)))
                ax.set_xticklabels([str(v) for v in x_vals], rotation=20, ha="right")
            else:
                ax.plot(xs, ys, marker="o", label=algo, color=c, linewidth=1.8)

        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel(y_label, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.25)

        # Use log scale for mined-count axes when range spans > 2 orders of magnitude
        all_y = [float(r.get(col_name, 0) or 0)
                 for (_, _, r) in entries if r.get(col_name, "")]
        if all_y and max(all_y) > 100 * max(min(y for y in all_y if y > 0), 1):
            try:
                ax.set_yscale("log")
            except Exception:
                pass

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved → {out_path.name}")

# ── FIM ────────────────────────────────────────────────────────────────────────

def plot_fim(rows: list[dict]) -> None:
    print("\nFIM OFAT figures:")
    groups = _group_by_dim(rows, FIM_DIMS)
    metrics = [
        ("num_mined",  "#Mined itemsets"),
        ("recall",     "Recall@P"),
        ("runtime_ms", "Runtime (ms)"),
    ]
    for dim, entries in groups.items():
        xlabel = FIM_DIMS[dim][0]
        _plot_dim(dim, entries, xlabel, metrics,
                  FIGURES_DIR / f"fim_ofat_{dim}.png",
                  f"FIM OFAT — {dim}")

# ── HUIM ───────────────────────────────────────────────────────────────────────

def plot_huim(rows: list[dict]) -> None:
    print("\nHUIM OFAT figures:")
    groups = _group_by_dim(rows, HUIM_DIMS)
    metrics = [
        ("num_mined",  "#Mined HUIs"),
        ("hui_recall", "HUI Recall"),
        ("runtime_ms", "Runtime (ms)"),
    ]
    for dim, entries in groups.items():
        xlabel = HUIM_DIMS[dim][0]
        _plot_dim(dim, entries, xlabel, metrics,
                  FIGURES_DIR / f"huim_ofat_{dim}.png",
                  f"HUIM OFAT — {dim}")

# ── Structural validation table ────────────────────────────────────────────────

def print_structural_table(rows: list[dict], mode: str) -> None:
    """Print relative-error table for all sweep datasets."""
    import json

    datasets_dir = ROOT / "datasets" / mode
    if not datasets_dir.exists():
        return

    print(f"\nStructural validation — {mode.upper()}:")
    hdr = f"  {'Dataset':<22} {'n_err%':>7} {'|I|_err%':>9} {'l̄_err%':>8} {'ρ_err%':>8}"
    print(hdr)
    print("  " + "-" * 58)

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
        # density takes precedence over avg_length (matches _resolve_avg_length logic)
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

# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Plot OFAT trend curves")
    parser.add_argument("--mode", choices=["fim", "huim", "both"], default="both")
    args = parser.parse_args()

    if args.mode in ("fim", "both"):
        rows = _load_csv(FIM_CSV)
        if rows:
            plot_fim(rows)
            print_structural_table(rows, "fim")
        else:
            print(f"No FIM data at {FIM_CSV}")

    if args.mode in ("huim", "both"):
        rows = _load_csv(HUIM_CSV)
        if rows:
            plot_huim(rows)
            print_structural_table(rows, "huim")
        else:
            print(f"No HUIM data at {HUIM_CSV}")


if __name__ == "__main__":
    main()
