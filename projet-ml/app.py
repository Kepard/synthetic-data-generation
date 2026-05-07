#!/usr/bin/env python3
"""
app.py — Gradio frontend for the Pattern Mining Dataset Generator.

Usage (from projet-ml/):
    uv run gradio app.py
"""
from __future__ import annotations

import gradio as gr

from frontend.helpers import THEME
from frontend.tab_generate import create_generate_tab
from frontend.tab_datasets import create_datasets_tab
from frontend.tab_validation import create_validation_tab
from frontend.tab_results import create_results_tab

with gr.Blocks(
    title="Pattern Mining — Dataset Generator",
    theme=gr.Theme.from_hub("Nymbo/Nymbo_Theme")
) as demo:
    gr.Markdown(
        "# Pattern Mining Dataset Generator\n"
    )

    with gr.Tab("Generate"):
        api_key_input = create_generate_tab()

    with gr.Tab("Datasets"):
        create_datasets_tab()

    with gr.Tab("Validation"):
        create_validation_tab()

    with gr.Tab("Experiments"):
        gr.Markdown(
            "### OFAT Experiment Runner\n\n"
            "**Coming soon** — This page will allow running full OFAT sweep "
            "experiments from the UI.\n\n"
            "For now, use the terminal:\n"
            "```bash\n"
            "uv run python experiments/run_experiments.py --mode fim --overwrite\n"
            "uv run python experiments/run_experiments.py --mode huim --overwrite\n"
            "```"
        )

    with gr.Tab("Results"):
        on_load, load_outputs = create_results_tab()

    demo.load(fn=on_load, outputs=load_outputs)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
