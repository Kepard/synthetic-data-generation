"""Experiments tab: dataset-scoped OFAT runner and result viewer."""
from __future__ import annotations

import json
from pathlib import Path

import gradio as gr
import pandas as pd

from frontend.helpers import (
    ROOT,
    scan_datasets,
    run_streaming,
    load_metrics_csv,
    get_available_dims,
    make_ofat_chart,
    FIM_DIMS,
    HUIM_DIMS,
)

FIM_ALGOS = ["FPGrowth_itemsets", "Eclat", "Apriori"]
HUIM_ALGOS = ["HUI-Miner", "FHM"]

FIM_FORMS = [
    ("density", "Density rho", "0.005, 0.01, 0.02, 0.04", "avg_length", True),
    ("size", "Database size |D|", "500, 2000, 5000, 10000", "num_transactions", False),
    ("avg_length", "Avg. transaction length", "3, 5, 8, 10, 15", "avg_length", False),
    ("noise", "Noise ratio", "0.0, 0.1, 0.3, 0.5", "noise_ratio", False),
    ("vocab", "Vocabulary size |I|", "20, 50, 100, 200", "num_items", False),
    ("patterns", "Planted patterns P", "3, 5, 10, 20", "num_planted_patterns", False),
]

HUIM_FORMS = [
    ("delta", "Delta multiplier", "0.8, 1.0, 1.2, 1.5, 2.0", "huim.min_utility_threshold", "mult", True),
    ("decouple_ratio", "Decoupling ratio", "0.1, 0.3, 0.5", "huim.decouple_ratio", "float", False),
    ("qmax", "Max quantity Qmax", "2, 5, 10, 20", "huim.quantity_range", "qmax", False),
]


def _mode_from_dataset(dataset_rel: str) -> str | None:
    parts = Path(dataset_rel).parts
    return parts[1] if len(parts) >= 2 and parts[1] in {"fim", "huim"} else None


def _config_path(dataset_rel: str) -> Path:
    return ROOT / dataset_rel / "ofat_config.json"


def _csv_path(dataset_rel: str) -> Path:
    mode = _mode_from_dataset(dataset_rel) or "fim"
    return ROOT / dataset_rel / "ofat" / f"{mode}_metrics.csv"


def _default_config(mode: str) -> dict:
    path = ROOT / "experiments" / f"ofat_{mode}_default.json"
    with open(path) as f:
        return json.load(f)


def _load_config(dataset_rel: str | None) -> dict:
    if not dataset_rel:
        return _default_config("fim")
    path = _config_path(dataset_rel)
    if path.exists():
        with open(path) as f:
            return json.load(f)
    mode = _mode_from_dataset(dataset_rel)
    return _default_config(mode or "fim")


def _dimension(cfg: dict, dim: str) -> dict:
    for item in cfg.get("dimensions", []):
        if item.get("dim") == dim:
            return item
    return {}


def _fmt_values(values) -> str:
    if not values:
        return ""
    if isinstance(values[0], list):
        return ", ".join(str(v[-1]) for v in values)
    return ", ".join(str(v) for v in values)


def _parse_values(text: str, kind: str):
    raw = [part.strip() for part in text.split(",") if part.strip()]
    if kind == "str":
        return raw
    if kind == "qmax":
        return [[1, int(float(v))] for v in raw]
    values = [float(v) for v in raw]
    if kind == "int":
        return [int(v) for v in values]
    return values


def _algorithms(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


def _save_config(dataset_rel: str, config: dict) -> Path:
    dataset_dir = ROOT / dataset_rel
    if not dataset_dir.exists():
        raise FileNotFoundError(f"{dataset_rel} does not exist. Generate this dataset first.")
    path = _config_path(dataset_rel)
    path.write_text(json.dumps(config, indent=2))
    return path


def _metrics_table_update(df: pd.DataFrame):
    return gr.Dataframe(
        value=df,
        headers=list(df.columns),
        column_count=len(df.columns),
        row_count=len(df),
        interactive=False,
        show_label=False,
        show_search="search",
        wrap=True,
    )


def _refresh_dims(dataset_rel):
    if not dataset_rel:
        return gr.Dropdown(choices=[], value=None)
    mode = _mode_from_dataset(dataset_rel)
    df = load_metrics_csv(_csv_path(dataset_rel))
    dims = get_available_dims(mode, df) if mode else []
    labels = FIM_DIMS if mode == "fim" else HUIM_DIMS
    choices = [(labels[d][0], d) for d in dims if d in labels]
    return gr.Dropdown(choices=choices, value=dims[0] if dims else None)


def _controls_from_config(dataset_rel: str | None):
    mode = _mode_from_dataset(dataset_rel or "") or "fim"
    cfg = _load_config(dataset_rel)
    outputs = [gr.Group(visible=mode == "fim"), gr.Group(visible=mode == "huim")]
    outputs.append(cfg.get("spmf_max_output_mb", 50))

    # OFAT: only one factor may be enabled at a time — pick the first enabled one.
    fim_picked = False
    for i, (dim, _label, fallback, _param, _density) in enumerate(FIM_FORMS):
        item = _dimension(cfg, dim)
        raw = bool(item.get("enabled", i == 0))
        enabled = raw and not fim_picked
        if enabled:
            fim_picked = True
        outputs.extend([
            enabled,
            _fmt_values(item.get("values")) or fallback,
            item.get("algorithms", FIM_ALGOS),
        ])

    huim_picked = False
    for i, (dim, _label, fallback, _param, _kind, _share) in enumerate(HUIM_FORMS):
        item = _dimension(cfg, dim)
        raw = bool(item.get("enabled", i == 0))
        enabled = raw and not huim_picked
        if enabled:
            huim_picked = True
        outputs.extend([
            enabled,
            _fmt_values(item.get("values")) or fallback,
            item.get("algorithms", HUIM_ALGOS),
        ])
    return outputs


def _build_config(max_mb, *values):
    idx = 0
    dimensions = []
    for dim, _label, _fallback, param, density in FIM_FORMS:
        enabled, value_text, algos = values[idx:idx + 3]
        idx += 3
        dimensions.append({
            "enabled": bool(enabled),
            "dim": dim,
            "param": param,
            "values": _parse_values(value_text, "float" if density else "int" if dim in {"size", "vocab", "patterns"} else "float"),
            "algorithms": _algorithms(algos),
            **({"value_is_density": True} if density else {}),
        })
    for dim, _label, _fallback, param, kind, share in HUIM_FORMS:
        enabled, value_text, algos = values[idx:idx + 3]
        idx += 3
        item = {
            "enabled": bool(enabled),
            "dim": dim,
            "param": param,
            "values": _parse_values(value_text, kind),
            "algorithms": _algorithms(algos),
        }
        if share:
            item["share_dataset"] = True
        if dim == "decouple_ratio":
            item["base_patches"] = {"huim.min_utility_threshold": 0}
            item["delta_multiplier"] = 2.0
        if dim == "qmax":
            item["base_patches"] = {"huim.min_utility_threshold": 0}
            item["delta_multiplier"] = 2.5
        dimensions.append(item)
    return {"spmf_max_output_mb": float(max_mb), "dimensions": dimensions}


def create_experiments_tab():
    gr.Markdown("### OFAT Experiments")

    with gr.Row():
        dataset = gr.Dropdown(choices=scan_datasets(), label="Dataset", interactive=True)
        refresh = gr.Button("Refresh")
        max_mb = gr.Number(value=50, label="SPMF max output MB", precision=0, minimum=1)

    fim_components = []
    huim_components = []
    fim_enabled_checks = []
    huim_enabled_checks = []

    with gr.Group(visible=True) as fim_group:
        for i, (dim, label, fallback, _param, _density) in enumerate(FIM_FORMS):
            with gr.Accordion(label, open=False):
                enabled = gr.Checkbox(value=(i == 0), label="Enabled")
                values = gr.Textbox(value=fallback, label="Values")
                algos = gr.CheckboxGroup(FIM_ALGOS, value=FIM_ALGOS, label="SPMF algorithms")
                fim_components.extend([enabled, values, algos])
                fim_enabled_checks.append(enabled)

    with gr.Group(visible=False) as huim_group:
        for i, (dim, label, fallback, _param, _kind, _share) in enumerate(HUIM_FORMS):
            with gr.Accordion(label, open=False):
                enabled = gr.Checkbox(value=(i == 0), label="Enabled")
                values = gr.Textbox(value=fallback, label="Values")
                algos = gr.CheckboxGroup(HUIM_ALGOS, value=HUIM_ALGOS, label="SPMF algorithms")
                huim_components.extend([enabled, values, algos])
                huim_enabled_checks.append(enabled)

    with gr.Row():
        run_btn = gr.Button("Run Experiments", variant="primary")
        results_refresh = gr.Button("Refresh Results")

    with gr.Accordion("Terminal Output", open=False):
        terminal = gr.Code(language="shell", interactive=False, show_label=False)

    gr.Markdown("### Results")
    dim = gr.Dropdown(choices=[], label="OFAT Dimension", interactive=True)
    chart = gr.Plot(show_label=False, container=False)
    with gr.Accordion("Raw Metrics Table", open=False):
        table = gr.Dataframe(interactive=False, show_label=False, show_search="search", wrap=True)

    config_outputs = [fim_group, huim_group, max_mb, *fim_components, *huim_components]

    def refresh_datasets():
        choices = scan_datasets()
        value = choices[0] if choices else None
        return [gr.Dropdown(choices=choices, value=value), *_controls_from_config(value)]

    def on_dataset_select(dataset_rel):
        df = load_metrics_csv(_csv_path(dataset_rel)) if dataset_rel else pd.DataFrame()
        return [*_controls_from_config(dataset_rel), _refresh_dims(dataset_rel),
                _metrics_table_update(df), None]

    def refresh_results(dataset_rel):
        df = load_metrics_csv(_csv_path(dataset_rel)) if dataset_rel else pd.DataFrame()
        return _refresh_dims(dataset_rel), _metrics_table_update(df), None

    def update_chart(dataset_rel, selected_dim):
        if not dataset_rel or not selected_dim:
            return None
        mode = _mode_from_dataset(dataset_rel)
        return make_ofat_chart(mode, selected_dim, _csv_path(dataset_rel)) if mode else None

    def run_experiments(dataset_rel, max_output_mb, *form_values):
        if not dataset_rel:
            yield "Select a dataset first.", gr.Dropdown(choices=[], value=None), _metrics_table_update(pd.DataFrame()), None
            return
        try:
            mode = _mode_from_dataset(dataset_rel)
            config = _build_config(max_output_mb, *form_values)
            if mode == "fim":
                config["dimensions"] = config["dimensions"][:len(FIM_FORMS)]
            else:
                config["dimensions"] = config["dimensions"][len(FIM_FORMS):]
            config_path = _save_config(dataset_rel, config)
        except Exception as exc:
            yield f"Config error: {exc}", gr.Dropdown(choices=[], value=None), _metrics_table_update(pd.DataFrame()), None
            return

        cmd = [
            "uv", "run", "python", "experiments/run_experiments.py",
            "--dataset", dataset_rel,
            "--config", str(config_path.relative_to(ROOT)),
            "--overwrite",
        ]
        output = f"$ {' '.join(cmd)}\n\n"
        yield output, gr.Dropdown(choices=[], value=None), _metrics_table_update(pd.DataFrame()), None
        for chunk in run_streaming(cmd, ROOT):
            output = f"$ {' '.join(cmd)}\n\n{chunk}"
            yield output, gr.Dropdown(choices=[], value=None), _metrics_table_update(pd.DataFrame()), None

        df = load_metrics_csv(_csv_path(dataset_rel))
        yield output, _refresh_dims(dataset_rel), _metrics_table_update(df), None
        gr.Info(f"OFAT complete: {dataset_rel}/ofat")

    # OFAT enforcement: when a factor is enabled, disable all others in the same group.
    def _make_exclusive_handler(n_others):
        def handler(val):
            if val:
                return [False] * n_others
            return [gr.update()] * n_others
        return handler

    for i, chk in enumerate(fim_enabled_checks):
        others = [c for j, c in enumerate(fim_enabled_checks) if j != i]
        chk.change(fn=_make_exclusive_handler(len(others)), inputs=[chk], outputs=others)

    for i, chk in enumerate(huim_enabled_checks):
        others = [c for j, c in enumerate(huim_enabled_checks) if j != i]
        chk.change(fn=_make_exclusive_handler(len(others)), inputs=[chk], outputs=others)

    refresh.click(fn=refresh_datasets, outputs=[dataset, *config_outputs])
    dataset.change(
        fn=on_dataset_select,
        inputs=dataset,
        outputs=[*config_outputs, dim, table, chart],
    )
    results_refresh.click(fn=refresh_results, inputs=dataset, outputs=[dim, table, chart])
    dim.change(fn=update_chart, inputs=[dataset, dim], outputs=chart)
    run_btn.click(
        fn=run_experiments,
        inputs=[dataset, max_mb, *fim_components, *huim_components],
        outputs=[terminal, dim, table, chart],
    )

    load_outputs = [dataset, *config_outputs]

    def on_load():
        choices = scan_datasets()
        value = choices[0] if choices else None
        return [gr.Dropdown(choices=choices, value=value), *_controls_from_config(value)]

    return on_load, load_outputs
