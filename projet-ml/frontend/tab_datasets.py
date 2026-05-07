"""
tab_datasets.py — Datasets browser tab.
"""
from __future__ import annotations

from pathlib import Path

import gradio as gr
import pandas as pd

from frontend.helpers import (
    ROOT, DATASETS_DIR, scan_datasets, load_catalog,
    preview_fim_dataset, preview_huim_dataset,
)


def create_datasets_tab():
    """Build the Datasets tab with file explorer and preview."""

    gr.Markdown("### Browse & Preview Datasets")
    gr.Markdown("Select a `.dat` file to preview decoded transactions (first 50 rows).")

    with gr.Row():
        with gr.Column(scale=1):
            dataset_dropdown = gr.Dropdown(
                choices=scan_datasets(), label="Dataset",
                info="Select a dataset directory", interactive=True)
            refresh_btn = gr.Button("Refresh List", size="sm")

            file_explorer = gr.FileExplorer(
                root_dir=str(DATASETS_DIR),
                glob="**/*",
                file_count="single",
                label="File Explorer",
            )

        with gr.Column(scale=3):
            preview_label = gr.Markdown("*Select a dataset to preview*")
            preview_df = gr.Dataframe(
                label="Transaction Preview",
                interactive=False,
                row_count=(10, "dynamic"),
            )

    # ── Refresh ───────────────────────────────────────────────────────────
    def refresh():
        choices = scan_datasets()
        return gr.update(choices=choices)

    refresh_btn.click(fn=refresh, outputs=dataset_dropdown)

    # ── Preview from dropdown ─────────────────────────────────────────────
    def preview_from_dropdown(dataset_rel):
        if not dataset_rel:
            return "*Select a dataset*", pd.DataFrame()
        dataset_path = ROOT / dataset_rel
        return _do_preview(dataset_path)

    dataset_dropdown.change(fn=preview_from_dropdown, inputs=dataset_dropdown,
                            outputs=[preview_label, preview_df])

    # ── Preview from file explorer ────────────────────────────────────────
    def preview_from_explorer(selected_files):
        if not selected_files:
            return "*Select a .dat file*", pd.DataFrame()
        # FileExplorer returns relative paths
        sel = selected_files if isinstance(selected_files, str) else selected_files[0]
        full_path = DATASETS_DIR / sel
        if full_path.suffix != ".dat":
            return f"*Selected: `{sel}` — only `.dat` files can be previewed*", pd.DataFrame()
        dataset_dir = full_path.parent
        return _do_preview(dataset_dir)

    file_explorer.change(fn=preview_from_explorer, inputs=file_explorer,
                         outputs=[preview_label, preview_df])

def _do_preview(dataset_dir: Path):
    """Load and preview a dataset directory."""
    dat_files = list(dataset_dir.glob("*.dat"))
    if not dat_files:
        return f"*No .dat file in `{dataset_dir.name}`*", pd.DataFrame()

    dat_path = dat_files[0]
    catalog = load_catalog(dataset_dir)

    # Determine mode from path
    rel = dataset_dir.relative_to(ROOT)
    parts = rel.parts  # ('datasets', 'fim'|'huim', ...)
    mode = parts[1] if len(parts) >= 2 else "fim"

    if mode == "huim":
        df = preview_huim_dataset(dat_path, catalog)
        info = f"**{dataset_dir.name}** (HUIM) — showing first {len(df)} transactions"
    else:
        df = preview_fim_dataset(dat_path, catalog)
        info = f"**{dataset_dir.name}** (FIM) — showing first {len(df)} transactions"

    return info, df
