#!/usr/bin/env python3
"""
app.py — Gradio frontend for the Pattern Mining Dataset Generator.

Usage (from projet-ml/):
    uv run gradio app.py
"""
from __future__ import annotations

import gradio as gr

from frontend.tab_generate import create_generate_tab
from frontend.tab_datasets import create_datasets_tab
from frontend.tab_validation import create_validation_tab
from frontend.tab_experiments import create_experiments_tab

with gr.Blocks(title="Pattern Mining Dataset Generator", fill_width=False) as demo:
    gr.Markdown("# Pattern Mining Dataset Generator\n")

    with gr.Tab("Generate"):
        create_generate_tab()

    with gr.Tab("Datasets"):
        create_datasets_tab()

    with gr.Tab("Validation"):
        create_validation_tab()

    with gr.Tab("Experiments"):
        on_load, load_outputs = create_experiments_tab()

    demo.load(fn=on_load, outputs=load_outputs)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        theme=gr.themes.Ocean(),
    )
