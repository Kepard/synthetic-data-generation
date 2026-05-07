"""
helpers.py — Shared utilities for the Gradio frontend.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent.parent  # projet-ml/
GENERATOR_DIR = ROOT / "generator"
DATASETS_DIR = ROOT / "datasets"
RESULTS_DIR = ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
SPMF_JAR = ROOT / "spmf" / "spmf.jar"

THEME = gr.Theme.from_hub("Nymbo/Nymbo_Theme")


# ── Config I/O ────────────────────────────────────────────────────────────────

def load_config(mode: str) -> dict:
    path = GENERATOR_DIR / f"config_{mode}.json"
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def save_config(mode: str, cfg: dict) -> None:
    path = GENERATOR_DIR / f"config_{mode}.json"
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)
    f.close()


def build_config_from_ui(mode, context, llm_base_url, llm_model,
                         num_transactions, num_items, avg_length,
                         power_law_alpha, length_sigma,
                         num_planted_patterns,
                         pattern_size_min, pattern_size_max,
                         support_min, support_max,
                         overlap, noise_ratio,
                         output_name, seed,
                         fim_theta,
                         profit_dist, profit_pl_exp,
                         profit_min, profit_max,
                         qty_dist, qty_min, qty_max,
                         min_util_threshold, decouple_ratio,
                         support_threshold) -> dict:
    """Build a config dict from UI values."""
    cfg = {
        "context": context,
        "llm_base_url": llm_base_url,
        "llm_model": llm_model,
        "num_transactions": int(num_transactions),
        "num_items": int(num_items),
        "avg_length": float(avg_length),
        "power_law_alpha": float(power_law_alpha),
        "length_sigma": float(length_sigma),
        "num_planted_patterns": int(num_planted_patterns),
        "pattern_size_range": [int(pattern_size_min), int(pattern_size_max)],
        "support_range": [round(float(support_min), 3), round(float(support_max), 3)],
        "overlap": round(float(overlap), 2),
        "noise_ratio": round(float(noise_ratio), 2),
        "seed": int(seed) if seed else 42,
    }

    name = output_name.strip() if output_name and output_name.strip() else auto_dataset_name(mode)
    cfg["output_dir"] = f"datasets/{mode}/{name}"

    if mode == "fim":
        cfg["fim_theta"] = round(float(fim_theta), 3)
        cfg["output_format"] = "spmf"
    else:
        cfg["huim"] = {
            "profit_distribution": profit_dist,
            "profit_power_law_exponent": round(float(profit_pl_exp), 2),
            "profit_range": [int(profit_min), int(profit_max)],
            "quantity_distribution": qty_dist,
            "quantity_range": [int(qty_min), int(qty_max)],
            "min_utility_threshold": float(min_util_threshold),
            "decouple_ratio": round(float(decouple_ratio), 2),
            "support_threshold": round(float(support_threshold), 3),
        }
    return cfg


def auto_dataset_name(mode: str) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    return f"{mode}_{ts}"


# ── Validation helpers ────────────────────────────────────────────────────────

def validate_ranges(pattern_size_min, pattern_size_max,
                    support_min, support_max,
                    mode, profit_min=1, profit_max=100,
                    qty_min=1, qty_max=5) -> str | None:
    """Return error message if ranges invalid, else None."""
    if pattern_size_min > pattern_size_max:
        return "Pattern size min cannot exceed max."
    if support_min > support_max:
        return "Support range min cannot exceed max."
    if mode == "huim":
        if profit_min > profit_max:
            return "Profit range min cannot exceed max."
        if qty_min > qty_max:
            return "Quantity range min cannot exceed max."
    return None


# ── Dataset scanning ─────────────────────────────────────────────────────────

def scan_datasets() -> list[str]:
    """Return list of dataset directory paths relative to ROOT."""
    results = []
    for mode in ("fim", "huim"):
        mode_dir = DATASETS_DIR / mode
        if not mode_dir.exists():
            continue
        for d in sorted(mode_dir.iterdir()):
            if d.is_dir() and list(d.glob("*.dat")):
                results.append(str(d.relative_to(ROOT)))
    return results


def scan_datasets_for_mode(mode: str) -> list[str]:
    mode_dir = DATASETS_DIR / mode
    if not mode_dir.exists():
        return []
    results = []
    for d in sorted(mode_dir.iterdir()):
        if d.is_dir() and list(d.glob("*.dat")):
            results.append(str(d.relative_to(ROOT)))
    return results


# ── Dataset preview ──────────────────────────────────────────────────────────

def load_catalog(dataset_dir: Path) -> dict[int, str]:
    cat_files = list(dataset_dir.glob("*_catalog.json"))
    if not cat_files:
        gt_files = list(dataset_dir.glob("*_groundtruth.json"))
        if gt_files:
            with open(gt_files[0]) as f:
                data = json.load(f)
            cat = data.get("catalog", {})
            return {int(k): v for k, v in cat.items()}
        return {}
    with open(cat_files[0]) as f:
        cat = json.load(f)
    return {int(k): v for k, v in cat.items()}


def preview_fim_dataset(dat_path: Path, catalog: dict[int, str],
                        max_rows: int = 50) -> pd.DataFrame:
    rows = []
    with open(dat_path) as f:
        for i, line in enumerate(f):
            if i >= max_rows:
                break
            line = line.strip()
            if not line:
                continue
            item_ids = [int(x) for x in line.split()]
            item_names = [catalog.get(x, f"item_{x}") for x in item_ids]
            rows.append({
                "Tx #": i + 1,
                "# Items": len(item_ids),
                "Items": ", ".join(item_names),
            })
    return pd.DataFrame(rows)


def preview_huim_dataset(dat_path: Path, catalog: dict[int, str],
                         max_rows: int = 50) -> pd.DataFrame:
    rows = []
    with open(dat_path) as f:
        for i, line in enumerate(f):
            if i >= max_rows:
                break
            line = line.strip()
            if not line:
                continue
            parts = line.split(":")
            item_ids = [int(x) for x in parts[0].split()]
            tu = int(parts[1]) if len(parts) > 1 else 0
            iu_list = [int(x) for x in parts[2].split()] if len(parts) > 2 else []
            item_names = [catalog.get(x, f"item_{x}") for x in item_ids]
            iu_str = ", ".join(
                f"{catalog.get(item_ids[j], f'item_{item_ids[j]}')}={iu_list[j]}"
                for j in range(min(len(item_ids), len(iu_list)))
            )
            rows.append({
                "Tx #": i + 1,
                "# Items": len(item_ids),
                "Items": ", ".join(item_names),
                "Total Utility": tu,
                "Item Utilities": iu_str,
            })
    return pd.DataFrame(rows)


# ── Subprocess streaming ─────────────────────────────────────────────────────

def run_streaming(cmd: list[str], cwd: Path, env_extra: dict | None = None):
    """Generator that yields accumulated stdout as it streams."""
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    process = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        cwd=str(cwd), env=env, bufsize=1, text=True,
    )
    output = ""
    for line in iter(process.stdout.readline, ""):
        output += line
        yield output
    process.wait()
    if process.returncode != 0:
        output += f"\nWarning: Process exited with code {process.returncode}\n"
    else:
        output += "\nDone.\n"
    yield output


# ── Validation output parsing ────────────────────────────────────────────────

def parse_validation_highlights(text: str) -> list[tuple[str, str | None]]:
    """Parse validation output into HighlightedText tuples."""
    result = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            result.append(("\n", None))
        elif "[OK]" in stripped or ": OK" in stripped:
            result.append((line + "\n", "pass"))
        elif "[FAIL]" in stripped or ": FAIL" in stripped:
            result.append((line + "\n", "fail"))
        elif "SKIPPED" in stripped:
            result.append((line + "\n", "skip"))
        elif "WARNING" in stripped:
            result.append((line + "\n", "warning"))
        elif stripped.startswith("══") or stripped.startswith("──"):
            result.append((line + "\n", None))
        else:
            result.append((line + "\n", None))
    return result


# ── Plotly chart builders ─────────────────────────────────────────────────────

def make_item_support_plot(dat_path: Path, mode: str) -> go.Figure:
    """Plotly version of step2a power-law plot."""
    if mode == "huim":
        txs = []
        with open(dat_path) as f:
            for line in f:
                parts = line.strip().split(":")
                if parts:
                    txs.append([int(x) for x in parts[0].split()])
    else:
        txs = []
        with open(dat_path) as f:
            for line in f:
                if line.strip():
                    txs.append([int(x) for x in line.split()])

    n = len(txs)
    counts: dict[int, int] = {}
    for tx in txs:
        for it in tx:
            counts[it] = counts.get(it, 0) + 1
    supports = np.array(sorted(counts.values(), reverse=True), dtype=float) / n
    ranks = np.arange(1, len(supports) + 1, dtype=float)

    from scipy.stats import linregress
    slope, intercept, *_ = linregress(np.log10(ranks), np.log10(supports))
    alpha_hat = -slope
    fit = 10 ** (intercept + slope * np.log10(ranks))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ranks, y=supports, mode="markers",
                             marker=dict(size=4, opacity=0.5),
                             name="Empirical"))
    fig.add_trace(go.Scatter(x=ranks, y=fit, mode="lines",
                             line=dict(color="crimson", width=2),
                             name=f"α={alpha_hat:.2f}"))
    fig.update_xaxes(type="log", title="Rank")
    fig.update_yaxes(type="log", title="Support")
    fig.update_layout(title="Item Support Distribution (log-log)",
                      template="plotly_dark", height=400)
    return fig


def make_length_dist_plot(dat_path: Path, mode: str) -> go.Figure:
    """Plotly version of step2b length histogram."""
    if mode == "huim":
        lengths = []
        with open(dat_path) as f:
            for line in f:
                parts = line.strip().split(":")
                if parts:
                    lengths.append(len(parts[0].split()))
    else:
        lengths = []
        with open(dat_path) as f:
            for line in f:
                if line.strip():
                    lengths.append(len(line.split()))

    from scipy.stats import skew
    sk = float(skew(lengths))

    fig = go.Figure()
    fig.add_trace(go.Histogram(x=lengths, marker_color="steelblue",
                               marker_line_color="white", marker_line_width=1))
    fig.update_layout(title=f"Transaction Length Distribution (skewness={sk:.2f})",
                      xaxis_title="Transaction length", yaxis_title="Count",
                      template="plotly_dark", height=400)
    return fig


# ── OFAT Results charts ──────────────────────────────────────────────────────

def load_metrics_csv(mode: str) -> pd.DataFrame:
    path = TABLES_DIR / f"{mode}_metrics.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


FIM_DIMS = {
    "density": ("Global density ρ", float),
    "size": ("Database size |D|", int),
    "avg_length": ("Avg. transaction length", float),
    "noise": ("Noise ratio η", float),
    "vocab": ("Vocabulary size |I|", int),
    "patterns": ("Number of planted patterns P", int),
}

HUIM_DIMS = {
    "delta": ("δ multiplier (× calibrated δ)", float),
    "decouple_ratio": ("HUI/frequent decoupling ratio", float),
    "profit_dist": ("Profit distribution", str),
    "qmax": ("Max quantity Qmax", int),
}


def _parse_x(remainder: str, dtype):
    if remainder.endswith("pct"):
        try:
            return dtype(float(remainder[:-3]) / 100)
        except ValueError:
            pass
    for candidate in (remainder.replace("_", "."), remainder):
        try:
            if dtype is str:
                return candidate.replace("_", " ")
            return dtype(float(candidate))
        except ValueError:
            pass
    return remainder


def get_available_dims(mode: str, df: pd.DataFrame) -> list[str]:
    dims = FIM_DIMS if mode == "fim" else HUIM_DIMS
    available = []
    for dim in dims:
        prefix = dim + "_"
        if any(str(ds).startswith(prefix) for ds in df.get("dataset", [])):
            available.append(dim)
    return available


def make_ofat_chart(mode: str, dimension: str) -> go.Figure | None:
    df = load_metrics_csv(mode)
    if df.empty:
        return None
    dims = FIM_DIMS if mode == "fim" else HUIM_DIMS
    if dimension not in dims:
        return None

    xlabel, dtype = dims[dimension]
    prefix = dimension + "_"

    if mode == "fim":
        metrics = [("num_mined", "#Mined itemsets"),
                   ("recall", "Recall@P"),
                   ("runtime_ms", "Runtime (ms)")]
    else:
        metrics = [("num_mined", "#Mined HUIs"),
                   ("hui_recall", "HUI Recall"),
                   ("runtime_ms", "Runtime (ms)")]

    subset = df[df["dataset"].str.startswith(prefix)].copy()
    if subset.empty:
        return None

    subset["x_val"] = subset["dataset"].apply(
        lambda d: _parse_x(d[len(prefix):], dtype))

    fig = make_subplots(rows=1, cols=len(metrics),
                        subplot_titles=[m[1] for m in metrics])

    algos = sorted(subset["algorithm"].unique())
    colors = ["#11ba88", "#ff6b6b", "#4ecdc4", "#ffe66d", "#a8e6cf"]

    for col_idx, (col_name, y_label) in enumerate(metrics, 1):
        for ai, algo in enumerate(algos):
            algo_data = subset[subset["algorithm"] == algo].copy()
            algo_data = algo_data.sort_values("x_val")
            x_vals = algo_data["x_val"].tolist()
            y_vals = pd.to_numeric(algo_data[col_name], errors="coerce").tolist()

            if dtype is str:
                fig.add_trace(go.Bar(
                    x=[str(x) for x in x_vals], y=y_vals,
                    name=algo if col_idx == 1 else None,
                    marker_color=colors[ai % len(colors)],
                    showlegend=(col_idx == 1),
                    legendgroup=algo,
                ), row=1, col=col_idx)
            else:
                fig.add_trace(go.Scatter(
                    x=x_vals, y=y_vals, mode="lines+markers",
                    name=algo if col_idx == 1 else None,
                    line=dict(color=colors[ai % len(colors)], width=2),
                    showlegend=(col_idx == 1),
                    legendgroup=algo,
                ), row=1, col=col_idx)

        fig.update_xaxes(title_text=xlabel, row=1, col=col_idx)
        fig.update_yaxes(title_text=y_label, row=1, col=col_idx)

    fig.update_layout(
        title=f"{mode.upper()} OFAT — {dimension}",
        template="plotly_dark", height=420,
        legend=dict(orientation="h", yanchor="bottom", y=1.08),
    )
    return fig
