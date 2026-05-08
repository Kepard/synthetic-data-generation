"""
tab_datasets.py — Datasets browser tab.
"""
from __future__ import annotations

import json
from pathlib import Path

import gradio as gr
import pandas as pd

from frontend.helpers import (
    ROOT, DATASETS_DIR, scan_datasets, load_catalog,
    preview_fim_dataset, preview_huim_dataset,
    list_dataset_files, read_file_content,
)


def create_datasets_tab():
    """Build the Datasets tab with dataset browsing and file inspection."""

    gr.Markdown("### Browse and Preview Datasets")

    with gr.Row():
        # ── Left column: controls ─────────────────────────────────────────
        with gr.Column(scale=1):
            dataset_dropdown = gr.Dropdown(
                choices=scan_datasets(), label="Dataset",
                info="Select a dataset directory", interactive=True)
            refresh_btn = gr.Button("Refresh List")
            file_dropdown = gr.Dropdown(
                choices=[], label="Inspect file",
                info="Select any file to view its contents", interactive=True)

        # ── Right column: preview & file content ──────────────────────────
        with gr.Column(scale=3):
            preview_label = gr.Markdown("*Select a dataset to preview*")
            preview_df = gr.Dataframe(
                label="Transaction Preview",
                interactive=False,
                wrap=True,
                show_search="search",
            )
            # File inspector sits right below the preview — same column
            file_json = gr.JSON(show_label=False, visible=False)
            file_code = gr.Code(language=None, interactive=False,
                                show_label=False, visible=False)

    # ── Refresh ───────────────────────────────────────────────────────────
    def refresh():
        choices = scan_datasets()
        return gr.Dropdown(choices=choices)

    refresh_btn.click(fn=refresh, outputs=dataset_dropdown)

    # ── Select dataset -> preview + populate file list ────────────────────
    def on_dataset_select(dataset_rel):
        if not dataset_rel:
            return ("*Select a dataset*", _dataframe_update(pd.DataFrame()),
                    gr.Dropdown(choices=[], value=None),
                    gr.JSON(value=None, visible=False),
                    gr.Code(value="", visible=False))

        dataset_path = ROOT / dataset_rel
        info, df = _do_preview(dataset_path)
        files = list_dataset_files(dataset_rel)
        file_choices = [(name, path) for name, path in files]
        return (info, _dataframe_update(df),
                gr.Dropdown(choices=file_choices, value=None),
                gr.JSON(value=None, visible=False),
                gr.Code(value="", visible=False))

    dataset_dropdown.change(
        fn=on_dataset_select, inputs=dataset_dropdown,
        outputs=[preview_label, preview_df, file_dropdown, file_json, file_code],
    )

    # ── Inspect individual file ───────────────────────────────────────────
    def on_file_select(file_rel):
        if not file_rel:
            return (gr.JSON(value=None, visible=False),
                    gr.Code(value="", visible=False))

        fpath = ROOT / file_rel
        suffix = fpath.suffix.lower()

        if suffix == ".json":
            try:
                with open(fpath) as f:
                    data = json.load(f)
                return (gr.JSON(value=data, visible=True),
                        gr.Code(value="", visible=False))
            except Exception as e:
                return (gr.JSON(value=None, visible=False),
                        gr.Code(value=f"Error reading JSON: {e}", visible=True))
        else:
            content, _lang = read_file_content(file_rel)
            return (gr.JSON(value=None, visible=False),
                    gr.Code(value=content, visible=True))

    file_dropdown.change(
        fn=on_file_select, inputs=file_dropdown,
        outputs=[file_json, file_code],
    )


def _do_preview(dataset_dir: Path):
    """Load and preview a dataset directory."""
    dat_files = list(dataset_dir.glob("*.dat"))
    if not dat_files:
        return f"*No .dat file in `{dataset_dir.name}`*", pd.DataFrame()

    dat_path = dat_files[0]
    catalog = load_catalog(dataset_dir)

    rel = dataset_dir.relative_to(ROOT)
    parts = rel.parts
    mode = parts[1] if len(parts) >= 2 else "fim"

    if mode == "huim":
        df = preview_huim_dataset(dat_path, catalog)
        info = f"**{dataset_dir.name}** (HUIM) \u2014 showing first {len(df)} transactions"
    else:
        df = preview_fim_dataset(dat_path, catalog)
        info = f"**{dataset_dir.name}** (FIM) \u2014 showing first {len(df)} transactions"

    return info, df


def _dataframe_update(df: pd.DataFrame):
    """Return a Dataframe update with explicit headers for dynamic schemas."""
    return gr.Dataframe(
        value=df,
        headers=list(df.columns),
        column_count=len(df.columns),
        row_count=len(df),
        interactive=False,
        wrap=True,
        show_search="search",
    )
