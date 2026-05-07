"""
tab_results.py — Results tab with interactive OFAT charts.
"""
from __future__ import annotations

import gradio as gr
import pandas as pd

from frontend.helpers import (
    load_metrics_csv, get_available_dims, make_ofat_chart,
    FIM_DIMS, HUIM_DIMS,
)


def create_results_tab():
    """Build the Results tab."""

    gr.Markdown("### OFAT Experiment Results")
    gr.Markdown("Interactive charts from `results/tables/fim_metrics.csv` and `huim_metrics.csv`.")

    with gr.Row():
        res_mode = gr.Radio(["fim", "huim"], value="fim", label="Mode")
        res_dim = gr.Dropdown(choices=[], label="OFAT Dimension", interactive=True)
        res_refresh = gr.Button("Refresh", size="sm")

    res_chart = gr.Plot(label="OFAT Trend Curves")

    gr.Markdown("### Raw Metrics Table")
    res_table = gr.Dataframe(label="Metrics CSV", interactive=False)

    # ── Events ────────────────────────────────────────────────────────────
    def refresh_dims(m):
        df = load_metrics_csv(m)
        dims = get_available_dims(m, df)
        dim_labels = FIM_DIMS if m == "fim" else HUIM_DIMS
        choices = [(dim_labels[d][0], d) for d in dims if d in dim_labels]
        return gr.update(choices=choices, value=dims[0] if dims else None)

    def update_chart(m, dim):
        if not dim:
            return None
        return make_ofat_chart(m, dim)

    def update_table(m):
        return load_metrics_csv(m)

    res_mode.change(fn=refresh_dims, inputs=res_mode, outputs=res_dim)
    res_mode.change(fn=update_table, inputs=res_mode, outputs=res_table)
    res_refresh.click(fn=refresh_dims, inputs=res_mode, outputs=res_dim)
    res_refresh.click(fn=update_table, inputs=res_mode, outputs=res_table)

    res_dim.change(fn=update_chart, inputs=[res_mode, res_dim], outputs=res_chart)

    # Load initial data
    demo_load_outputs = [res_dim, res_table]

    def on_load():
        df = load_metrics_csv("fim")
        dims = get_available_dims("fim", df)
        dim_labels = FIM_DIMS
        choices = [(dim_labels[d][0], d) for d in dims if d in dim_labels]
        return (
            gr.update(choices=choices, value=dims[0] if dims else None),
            df,
        )

    return on_load, demo_load_outputs
