"""
helpers.py — Shared utilities for the Gradio frontend.
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent.parent  # projet-ml/
GENERATOR_DIR = ROOT / "generator"
DATASETS_DIR = ROOT / "datasets"
SPMF_JAR = ROOT / "spmf" / "spmf.jar"

# ── Ocean-aligned Plotly palette ──────────────────────────────────────────────

PLOT_COLORS = [
    "#06b6d4",
    "#0ea5e9",
    "#f97316",
    "#eab308",
    "#22c55e",
    "#a855f7",
    "#ec4899",
    "#71717a",
]

PLOT_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="#0f0f11",
    plot_bgcolor="#18181b",
    font=dict(family="IBM Plex Sans, sans-serif", color="#e0e0e0"),
    margin=dict(l=50, r=30, t=50, b=40),
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.05,
        bgcolor="rgba(0,0,0,0)",
        font=dict(size=11),
    ),
)


# ── Config I/O ────────────────────────────────────────────────────────────────


def load_config(mode: str) -> dict:
    """Load the JSON config for a given mode (fim/huim)."""
    path = GENERATOR_DIR / f"config_{mode}.json"
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def save_config(mode: str, cfg: dict) -> None:
    """Persist a config dict to disk."""
    path = GENERATOR_DIR / f"config_{mode}.json"
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)


def build_config_from_ui(
    mode,
    context,
    llm_base_url,
    llm_model,
    num_transactions,
    num_items,
    avg_length,
    power_law_alpha,
    length_sigma,
    num_planted_patterns,
    pattern_size_min,
    pattern_size_max,
    support_min,
    support_max,
    overlap,
    noise_ratio,
    output_name,
    seed,
    fim_theta,
    profit_dist,
    profit_pl_exp,
    profit_min,
    profit_max,
    qty_dist,
    qty_min,
    qty_max,
    min_util_threshold,
    decouple_ratio,
    support_threshold,
) -> dict:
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

    name = (
        output_name.strip()
        if output_name and output_name.strip()
        else auto_dataset_name(mode)
    )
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


def validate_ranges(
    pattern_size_min,
    pattern_size_max,
    support_min,
    support_max,
    mode,
    profit_min=1,
    profit_max=100,
    qty_min=1,
    qty_max=5,
) -> str | None:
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
    """Return list of dataset directory paths relative to ROOT.

    Always returns POSIX-style paths (with '/') so the UI is stable across OSes.
    """
    results = []
    for mode in ("fim", "huim"):
        mode_dir = DATASETS_DIR / mode
        if not mode_dir.exists():
            continue
        for d in sorted(mode_dir.iterdir()):
            if d.is_dir() and list(d.glob("*.dat")):
                results.append(d.relative_to(ROOT).as_posix())
    return results


def scan_datasets_for_mode(mode: str) -> list[str]:
    mode_dir = DATASETS_DIR / mode
    if not mode_dir.exists():
        return []
    results = []
    for d in sorted(mode_dir.iterdir()):
        if d.is_dir() and list(d.glob("*.dat")):
            results.append(d.relative_to(ROOT).as_posix())
    return results


# ── Dataset file listing ─────────────────────────────────────────────────────


def list_dataset_files(dataset_rel: str) -> list[tuple[str, str]]:
    """Return list of (display_name, relative_path) for .dat and .json files in a dataset dir."""
    if not dataset_rel:
        return []
    # Normalize potential Windows-style input to a stable, relative POSIX-ish form.
    dataset_rel = dataset_rel.replace("\\", "/")
    dataset_path = ROOT / Path(dataset_rel)
    if not dataset_path.is_dir():
        return []
    files = []
    for f in sorted(dataset_path.iterdir()):
        if f.is_file() and f.suffix.lower() in (".dat", ".json"):
            files.append((f.name, f.relative_to(ROOT).as_posix()))
    return files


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


def preview_fim_dataset(
    dat_path: Path, catalog: dict[int, str], max_rows: int = 50
) -> pd.DataFrame:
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
            rows.append(
                {
                    "Tx #": i + 1,
                    "# Items": len(item_ids),
                    "Items": ", ".join(item_names),
                }
            )
    return pd.DataFrame(rows)


def load_huim_profits(dataset_dir: Path) -> dict[int, int]:
    """Load a HUIM profit table from generated ground-truth metadata."""
    candidates = [
        *sorted(dataset_dir.glob("*_groundtruth.json")),
        dataset_dir / "gt.json",
    ]
    for path in candidates:
        if not path.exists():
            continue
        try:
            with open(path) as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue

        profits = data.get("profits") or data.get("ground_truth", {}).get("profits")
        if profits:
            return {int(k): int(v) for k, v in profits.items()}
    return {}


def _format_numeric_sequence(values: list[int | float | None]) -> str:
    formatted = []
    for value in values:
        if value is None:
            formatted.append("?")
        elif isinstance(value, float) and not value.is_integer():
            formatted.append(f"{value:.2f}")
        else:
            formatted.append(str(int(value)))
    return ", ".join(formatted)


def _parse_huim_transaction(line: str, profits: dict[int, int]) -> dict:
    """Parse one HUIM line and extract item quantities and utilities directly from SPMF format."""
    parts = [part.strip() for part in line.split(":")]
    item_ids = [int(x) for x in parts[0].split()] if parts and parts[0] else []
    total_utility = int(parts[1]) if len(parts) > 1 and parts[1] else 0
    item_utilities = (
        [int(x) for x in parts[2].split()] if len(parts) > 2 and parts[2] else []
    )

    # Limit to length of item_ids to avoid out-of-bounds or mismatches
    item_utilities = item_utilities[: len(item_ids)]
    known_profits = [profits.get(item_id) for item_id in item_ids]

    quantities: list[int | float | None] = []
    for item_id, util in zip(item_ids, item_utilities):
        profit = profits.get(item_id)
        if profit:
            qty = util / profit
            quantities.append(int(qty) if qty.is_integer() else qty)
        else:
            quantities.append(None)

    return {
        "item_ids": item_ids,
        "quantities": quantities,
        "profits": known_profits,
        "item_utilities": item_utilities,
        "total_quantity": sum(q for q in quantities if isinstance(q, (int, float))),
        "total_utility": total_utility,
    }


def preview_huim_dataset(
    dat_path: Path, catalog: dict[int, str], max_rows: int = 50
) -> pd.DataFrame:
    profits = load_huim_profits(dat_path.parent)
    rows = []
    with open(dat_path) as f:
        for i, line in enumerate(f):
            if i >= max_rows:
                break
            line = line.strip()
            if not line:
                continue
            parsed = _parse_huim_transaction(line, profits)
            item_ids = parsed["item_ids"]
            item_names = [
                catalog.get(item_id, f"item_{item_id}") for item_id in item_ids
            ]

            rows.append(
                {
                    "Tx #": i + 1,
                    "# Items": len(item_ids),
                    "Items": ", ".join(item_names),
                    "Item IDs": ", ".join(str(item_id) for item_id in item_ids),
                    "Quantities": _format_numeric_sequence(parsed["quantities"]),
                    "Unit Profits": _format_numeric_sequence(parsed["profits"]),
                    "Item Utilities": _format_numeric_sequence(
                        parsed["item_utilities"]
                    ),
                    "Total Quantity": parsed["total_quantity"],
                    "Total Utility": parsed["total_utility"],
                }
            )
    return pd.DataFrame(rows)


def read_file_content(file_rel: str) -> tuple[str, str | None]:
    """Read a dataset file and return (content, language) for gr.Code display."""
    if not file_rel:
        return "", None
    fpath = ROOT / file_rel
    if not fpath.exists():
        return f"File not found: {file_rel}", None

    suffix = fpath.suffix.lower()
    if suffix == ".json":
        lang = "json"
    else:
        lang = None

    try:
        content = fpath.read_text(errors="replace")
        # Limit preview to first 500 lines
        lines = content.split("\n")
        if len(lines) > 500:
            content = (
                "\n".join(lines[:500]) + f"\n\n... ({len(lines) - 500} more lines)"
            )
        return content, lang
    except Exception as e:
        return f"Error reading file: {e}", None


# ── Subprocess streaming ─────────────────────────────────────────────────────


def run_streaming(cmd: list[str], cwd: Path, env_extra: dict | None = None):
    """Generator that yields accumulated stdout as it streams."""
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        cwd=str(cwd),
        env=env,
        bufsize=1,
        text=True,
    )
    output = ""
    for line in iter(process.stdout.readline, ""):
        output += line
        yield output
    process.wait()
    if process.returncode != 0:
        output += f"\nProcess exited with code {process.returncode}\n"
    else:
        output += "\nDone.\n"
    yield output


def parse_validation_highlights(text: str) -> tuple[list[tuple[str, str | None]], str]:
    """Parse validation output into HighlightedText tuples and a summary string.

    Returns:
        (highlights, summary_md) where highlights is a list of (text, label)
        tuples for gr.HighlightedText and summary_md is a short Markdown string.
    """
    result: list[tuple[str, str | None]] = []
    pass_count = fail_count = skip_count = warn_count = 0

    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue

        if "[OK]" in stripped or ": OK" in stripped:
            result.append((stripped + "\n", "PASS"))
            pass_count += 1
        elif "[FAIL]" in stripped or ": FAIL" in stripped:
            result.append((stripped + "\n", "FAIL"))
            fail_count += 1
        elif "SKIPPED" in stripped:
            result.append((stripped + "\n", "SKIP"))
            skip_count += 1
        elif "WARNING" in stripped:
            result.append((stripped + "\n", "WARN"))
            warn_count += 1
        elif stripped.startswith(("==", "--", "──", "══")):
            # Section separators — show without label
            result.append((stripped + "\n", None))
        else:
            result.append((stripped + "\n", None))

    # Build summary
    total = pass_count + fail_count + skip_count
    parts = []
    if pass_count:
        parts.append(f"**{pass_count}** passed")
    if fail_count:
        parts.append(f"**{fail_count}** failed")
    if skip_count:
        parts.append(f"**{skip_count}** skipped")
    if warn_count:
        parts.append(f"**{warn_count}** warnings")

    if not parts:
        summary = "*Waiting for results...*"
    elif fail_count == 0 and total > 0:
        summary = f"All {pass_count} checks passed  |  " + "  |  ".join(parts)
    else:
        summary = "  |  ".join(parts)

    return result, summary


# ── Plotly chart builders ─────────────────────────────────────────────────────


def make_item_support_plot(dat_path: Path, mode: str) -> go.Figure:
    """Log-log scatter of item support distribution with power-law fit."""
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
    fig.add_trace(
        go.Scattergl(
            x=ranks,
            y=supports,
            mode="markers",
            marker=dict(size=4, opacity=0.5, color=PLOT_COLORS[0]),
            name="Empirical",
            hovertemplate="Rank: %{x}<br>Support: %{y:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ranks,
            y=fit,
            mode="lines",
            line=dict(color=PLOT_COLORS[1], width=2, dash="dash"),
            name=f"Fit (alpha={alpha_hat:.2f})",
            hovertemplate="Rank: %{x}<br>Fit: %{y:.4f}<extra></extra>",
        )
    )
    fig.update_xaxes(type="log", title="Rank", gridcolor="#1a2030")
    fig.update_yaxes(type="log", title="Support", gridcolor="#1a2030")
    fig.update_layout(
        title="Item Support Distribution (log-log)",
        height=380,
        **PLOT_LAYOUT,
    )
    return fig


def make_length_dist_plot(dat_path: Path, mode: str) -> go.Figure:
    """Histogram of transaction lengths."""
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
    avg = float(np.mean(lengths))

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=lengths,
            marker_color=PLOT_COLORS[2],
            marker_line_color=PLOT_COLORS[0],
            marker_line_width=1,
            opacity=0.85,
            hovertemplate="Length: %{x}<br>Count: %{y}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Transaction Length Distribution (avg={avg:.1f}, skew={sk:.2f})",
        xaxis_title="Transaction length",
        yaxis_title="Count",
        height=380,
        **PLOT_LAYOUT,
    )
    fig.update_yaxes(gridcolor="#1a2030")
    return fig


def make_profit_dist_plot(dataset_dir: Path) -> go.Figure | None:
    """Bar chart of sorted external utilities (profits)."""
    profits = load_huim_profits(dataset_dir)
    if not profits:
        return None

    vals = sorted(profits.values(), reverse=True)
    total = sum(vals)
    top10_n = max(1, len(vals) // 10)
    top10_pct = sum(vals[:top10_n]) / total if total else 0.0

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=list(range(len(vals))),
            y=vals,
            marker_color=PLOT_COLORS[0],
            opacity=0.8,
            name="Profit p(i)",
            hovertemplate="Rank: %{x}<br>Profit: %{y}<extra></extra>",
        )
    )
    fig.add_vline(
        x=top10_n,
        line_width=2,
        line_dash="dash",
        line_color=PLOT_COLORS[2],
        annotation_text=f"top 10% ({top10_n} items)",
        annotation_position="top right",
    )

    fig.update_layout(
        title=f"External Utility Distribution (top 10% share = {top10_pct:.1%})",
        xaxis_title="Item rank",
        yaxis_title="Profit p(i)",
        height=380,
        **PLOT_LAYOUT,
    )
    fig.update_xaxes(gridcolor="#1a2030")
    fig.update_yaxes(gridcolor="#1a2030")
    return fig


def make_theta_sweep_plot(dataset_dir: Path) -> go.Figure | None:
    """Plot Recall and #mined vs θ from theta_sweep.json."""
    json_path = dataset_dir / "theta_sweep.json"
    if not json_path.exists():
        return None

    with open(json_path) as f:
        data = json.load(f)

    thetas = data.get("thetas", [])
    recalls = data.get("recalls", [])
    counts = data.get("counts", [])
    planted_supports = data.get("planted_supports", [])

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Scatter(
            x=thetas,
            y=recalls,
            mode="lines+markers",
            name="Recall",
            line=dict(color=PLOT_COLORS[0], width=2),
            marker=dict(size=8),
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=thetas,
            y=counts,
            mode="lines+markers",
            name="# mined",
            line=dict(color=PLOT_COLORS[2], width=2, dash="dash"),
            marker=dict(symbol="square", size=8),
        ),
        secondary_y=True,
    )

    for p_sup in planted_supports:
        fig.add_vline(
            x=p_sup, line_width=1, line_dash="dot", line_color="#71717a", opacity=0.5
        )

    fig.update_layout(
        title="Recall & #mined vs θ (dotted lines = planted sᵢ)",
        xaxis_title="θ (support threshold)",
        height=420,
        **PLOT_LAYOUT,
    )
    fig.update_yaxes(
        title_text="Recall", range=[-0.05, 1.05], gridcolor="#1a2030", secondary_y=False
    )
    fig.update_yaxes(
        title_text="# mined itemsets", type="log", showgrid=False, secondary_y=True
    )
    return fig


# ── OFAT Results charts ──────────────────────────────────────────────────────


def load_metrics_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


FIM_DIMS = {
    "density": ("Global density", float),
    "size": ("Database size |D|", int),
    "avg_length": ("Avg. transaction length", float),
    "noise": ("Noise ratio", float),
    "vocab": ("Vocabulary size |I|", int),
    "patterns": ("Number of planted patterns P", int),
}

HUIM_DIMS = {
    "delta": ("Delta multiplier", float),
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


def make_ofat_chart(mode: str, dimension: str, csv_path: Path) -> go.Figure | None:
    """Build an OFAT subplot chart for a given mode and dimension."""
    df = load_metrics_csv(csv_path)
    if df.empty:
        return None
    dims = FIM_DIMS if mode == "fim" else HUIM_DIMS
    if dimension not in dims:
        return None

    xlabel, dtype = dims[dimension]
    prefix = dimension + "_"

    if mode == "fim":
        metrics = [
            ("num_mined", "#Mined itemsets"),
            ("recall", "Recall@P"),
            ("runtime_ms", "Runtime (ms)"),
        ]
    else:
        metrics = [
            ("num_mined", "#Mined HUIs"),
            ("hui_recall", "HUI Recall"),
            ("runtime_ms", "Runtime (ms)"),
        ]

    subset = df[df["dataset"].str.startswith(prefix)].copy()
    if subset.empty:
        return None

    subset["x_val"] = subset["dataset"].apply(
        lambda d: _parse_x(d[len(prefix) :], dtype)
    )

    fig = make_subplots(
        rows=1,
        cols=len(metrics),
        subplot_titles=[m[1] for m in metrics],
        horizontal_spacing=0.08,
    )

    algos = sorted(subset["algorithm"].unique())

    for col_idx, (col_name, y_label) in enumerate(metrics, 1):
        for ai, algo in enumerate(algos):
            algo_data = subset[subset["algorithm"] == algo].copy()
            algo_data = algo_data.sort_values("x_val")
            x_vals = algo_data["x_val"].tolist()
            y_vals = pd.to_numeric(algo_data[col_name], errors="coerce").tolist()
            color = PLOT_COLORS[ai % len(PLOT_COLORS)]

            hover = (
                f"<b>{algo}</b><br>{xlabel}: %{{x}}<br>{y_label}: %{{y}}<extra></extra>"
            )

            if dtype is str:
                fig.add_trace(
                    go.Bar(
                        x=[str(x) for x in x_vals],
                        y=y_vals,
                        name=algo if col_idx == 1 else None,
                        marker_color=color,
                        showlegend=(col_idx == 1),
                        legendgroup=algo,
                        hovertemplate=hover,
                    ),
                    row=1,
                    col=col_idx,
                )
            else:
                fig.add_trace(
                    go.Scatter(
                        x=x_vals,
                        y=y_vals,
                        mode="lines+markers",
                        name=algo if col_idx == 1 else None,
                        line=dict(color=color, width=2),
                        marker=dict(size=6),
                        showlegend=(col_idx == 1),
                        legendgroup=algo,
                        hovertemplate=hover,
                    ),
                    row=1,
                    col=col_idx,
                )

        fig.update_xaxes(title_text=xlabel, row=1, col=col_idx, gridcolor="#1a2030")
        fig.update_yaxes(title_text=y_label, row=1, col=col_idx, gridcolor="#1a2030")

    fig.update_layout(
        title=f"{mode.upper()} OFAT \u2014 {dimension}",
        height=420,
        **PLOT_LAYOUT,
    )
    return fig
