"""
tab_validation.py — Validation tab.
"""
from __future__ import annotations

import gradio as gr

from frontend.helpers import (
    ROOT, DATASETS_DIR, SPMF_JAR,
    scan_datasets_for_mode, run_streaming, parse_validation_highlights,
    make_item_support_plot, make_length_dist_plot,
)


def create_validation_tab():
    """Build the Validation tab."""

    gr.Markdown("### Dataset Validation (spec §3.3)")
    gr.Markdown("Run structural, distributional, and recall checks on a generated dataset.")

    with gr.Row():
        val_mode = gr.Radio(["fim", "huim"], value="fim", label="Mode")
        val_dataset = gr.Dropdown(
            choices=scan_datasets_for_mode("fim"),
            label="Dataset", interactive=True)
        skip_repro = gr.Checkbox(label="Skip reproducibility check (faster)",
                                 value=True)
    with gr.Row():
        val_refresh = gr.Button("Refresh", size="sm")
        val_run = gr.Button("Run Validation", variant="primary")

    val_terminal = gr.Code(label="Terminal Output", language="shell",
                           interactive=False)

    gr.Markdown("### Validation Status")
    val_highlights = gr.HighlightedText(
        label="Validation Results",
        color_map={"pass": "#11ba88", "fail": "#ff4444",
                   "skip": "#ffaa00", "warning": "#ff8800"},
        show_legend=True,
    )

    gr.Markdown("### Diagnostic Plots")
    plot_support = gr.Plot(label="Item Support Distribution")
    plot_length = gr.Plot(label="Transaction Length Distribution")

    # ── Events ────────────────────────────────────────────────────────────
    def refresh_datasets(m):
        choices = scan_datasets_for_mode(m)
        return gr.update(choices=choices, value=choices[0] if choices else None)

    val_mode.change(fn=refresh_datasets, inputs=val_mode, outputs=val_dataset)
    val_refresh.click(fn=refresh_datasets, inputs=val_mode, outputs=val_dataset)

    def run_validation(m, dataset_rel, skip_r):
        if not dataset_rel:
            yield "No dataset selected.", [], None, None
            return

        dataset_path = ROOT / dataset_rel
        cmd = ["uv", "run", "python", "generator/validation.py",
               "--mode", m, "--dataset", str(dataset_path)]
        if skip_r:
            cmd.append("--skip-repro")
        if SPMF_JAR.exists():
            cmd.extend(["--spmf-jar", str(SPMF_JAR)])

        full_output = ""
        for output in run_streaming(cmd, ROOT):
            full_output = output
            highlights = parse_validation_highlights(output)
            yield output, highlights, None, None

        # After completion, build diagnostic plots
        dat_files = list(dataset_path.glob("*.dat"))
        fig_support, fig_length = None, None
        if dat_files:
            try:
                fig_support = make_item_support_plot(dat_files[0], m)
            except Exception:
                pass
            try:
                fig_length = make_length_dist_plot(dat_files[0], m)
            except Exception:
                pass

        highlights = parse_validation_highlights(full_output)
        yield full_output, highlights, fig_support, fig_length

    val_run.click(
        fn=run_validation,
        inputs=[val_mode, val_dataset, skip_repro],
        outputs=[val_terminal, val_highlights, plot_support, plot_length],
    )
