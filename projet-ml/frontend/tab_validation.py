"""
tab_validation.py — Validation tab.
"""
from __future__ import annotations

import gradio as gr

from frontend.helpers import (
    ROOT, SPMF_JAR,
    scan_datasets, run_streaming, parse_validation_highlights,
    make_item_support_plot, make_length_dist_plot,
    make_profit_dist_plot, make_theta_sweep_plot,
)


def _mode_from_dataset(dataset_rel: str) -> str | None:
    from pathlib import PurePosixPath, PureWindowsPath
    parts = list(PureWindowsPath(dataset_rel).parts)
    return parts[1] if len(parts) >= 2 and parts[1] in {"fim", "huim"} else None


def create_validation_tab():
    """Build the Validation tab."""

    gr.Markdown("### Dataset Validation")
    gr.Markdown("Run structural, distributional, and recall checks on a generated dataset.")

    with gr.Row():
        val_dataset = gr.Dropdown(
            choices=scan_datasets(),
            label="Dataset", interactive=True)
        skip_repro = gr.Checkbox(label="Skip reproducibility check (faster)",
                                 value=False)
    with gr.Row():
        val_run = gr.Button("Run Validation", variant="primary")
        val_refresh = gr.Button("Refresh")

    # ── Validation Summary ────────────────────────────────────────────────
    val_summary = gr.Markdown("*Run validation to see results.*")
    val_highlights = gr.HighlightedText(
        label="Check Details",
        color_map={
            "PASS": "#06b6d4",
            "FAIL": "#ff4444",
            "SKIP": "#ffaa00",
            "WARN": "#ff8800",
        },
        combine_adjacent=True,
        show_legend=True,
        show_inline_category=False,
    )

    with gr.Accordion("Terminal Output", open=False):
        val_terminal = gr.Code(language="shell", interactive=False,
                               show_label=False)

    # ── Diagnostic Plots (Plotly titles are built-in, no extra labels) ────
    with gr.Row():
        plot_support = gr.Plot(show_label=False, container=False)
        plot_length = gr.Plot(show_label=False, container=False)
    with gr.Row():
        plot_profit = gr.Plot(show_label=False, container=False)
        plot_theta = gr.Plot(show_label=False, container=False)

    # ── Events ────────────────────────────────────────────────────────────
    def refresh_datasets():
        choices = scan_datasets()
        return gr.Dropdown(choices=choices, value=choices[0] if choices else None)

    val_refresh.click(fn=refresh_datasets, outputs=val_dataset)

    def run_validation(dataset_rel, skip_r):
        if not dataset_rel:
            yield "", "*No dataset selected.*", [], None, None, None, None
            return
        mode = _mode_from_dataset(dataset_rel)
        if not mode:
            yield "", "*Could not infer dataset mode from path.*", [], None, None, None, None
            return

        dataset_path = ROOT / dataset_rel
        cmd = ["uv", "run", "python", "generator/validation.py",
               "--dataset", str(dataset_path)]
        if skip_r:
            cmd.append("--skip-repro")
        if SPMF_JAR.exists():
            cmd.extend(["--spmf-jar", str(SPMF_JAR)])

        full_output = ""
        for output in run_streaming(cmd, ROOT):
            full_output = output
            highlights, summary = parse_validation_highlights(output)
            yield output, summary, highlights, None, None, None, None

        # After completion, build diagnostic plots
        dat_files = list(dataset_path.glob("*.dat"))
        fig_support, fig_length, fig_profit, fig_theta = None, None, None, None
        if dat_files:
            try:
                fig_support = make_item_support_plot(dat_files[0], mode)
            except Exception:
                pass
            try:
                fig_length = make_length_dist_plot(dat_files[0], mode)
            except Exception:
                pass
            
            if mode == "huim":
                try:
                    fig_profit = make_profit_dist_plot(dataset_path)
                except Exception:
                    pass
            elif mode == "fim":
                try:
                    fig_theta = make_theta_sweep_plot(dataset_path)
                except Exception:
                    pass

        highlights, summary = parse_validation_highlights(full_output)
        yield full_output, summary, highlights, fig_support, fig_length, fig_profit, fig_theta
        gr.Info(f"Validation complete for {dataset_rel}")

    val_run.click(
        fn=run_validation,
        inputs=[val_dataset, skip_repro],
        outputs=[val_terminal, val_summary, val_highlights, plot_support, plot_length, plot_profit, plot_theta],
    )
