"""
tab_generate.py — Generate tab for the Gradio frontend.
"""
from __future__ import annotations

import gradio as gr
from frontend.helpers import (
    ROOT, load_config, save_config, build_config_from_ui,
    auto_dataset_name, validate_ranges, run_streaming,
)


def _slider_num(label, minimum, maximum, value, step, info=None,
                precision=None, visible=True, is_int=False):
    """Create a Slider. (Gradio sliders have built-in editable number inputs)."""
    return gr.Slider(minimum=minimum, maximum=maximum, value=value,
                     step=step, label=label, info=info,
                     interactive=True, visible=visible)


def create_generate_tab():
    """Build and return all components for the Generate tab."""
    fim_cfg = load_config("fim")
    huim_cfg = load_config("huim")

    # ── Mode & LLM ────────────────────────────────────────────────────────
    mode = gr.Radio(["fim", "huim"], value="fim", label="Mode",
                    info="FIM = Frequent Itemset Mining, HUIM = High-Utility Itemset Mining")
    with gr.Accordion("LLM Settings", open=False):
        llm_base_url = gr.Textbox(
            value=fim_cfg.get("llm_base_url", "https://generativelanguage.googleapis.com/v1beta/openai/"),
            label="LLM Base URL")
        llm_model = gr.Textbox(value=fim_cfg.get("llm_model", "gemini-3-flash-preview"),
                               label="LLM Model")
        api_key_input = gr.Textbox(label="LLM API Key", type="password",
                                   placeholder="Enter API Key here...")

    context = gr.Textbox(
        value=fim_cfg.get("context", "A generic transactional dataset for pattern mining."),
        label="Context Prompt (for LLM catalog generation)",
        lines=3, max_lines=8)

    # ── Dataset Parameters ────────────────────────────────────────────────
    with gr.Accordion("Dataset Parameters", open=True):
        num_transactions_s = _slider_num(
            "num_transactions", 100, 50000, fim_cfg.get("num_transactions", 10000), 100, is_int=True)
        num_items_s = _slider_num(
            "num_items", 20, 5000, fim_cfg.get("num_items", 300), 10, is_int=True)
        avg_length_s = _slider_num(
            "avg_length", 3, 25, fim_cfg.get("avg_length", 5), 1)

    # ── Distribution Parameters ───────────────────────────────────────────
    with gr.Accordion("Distribution Parameters", open=False):
        power_law_alpha_s = _slider_num(
            "power_law_alpha", 1.0, 4.0, fim_cfg.get("power_law_alpha", 2.0), 0.1)
        length_sigma_s = _slider_num(
            "length_sigma", 0.1, 2.0, fim_cfg.get("length_sigma", 0.6), 0.1)

    # ── Pattern Planting ──────────────────────────────────────────────────
    with gr.Accordion("Pattern Planting", open=False):
        num_patterns_s = _slider_num(
            "num_planted_patterns", 5, 100, fim_cfg.get("num_planted_patterns", 10), 1, is_int=True)
        gr.Markdown("**Pattern Size Range**")
        psr = fim_cfg.get("pattern_size_range", [2, 5])
        pat_min_s = _slider_num("Min size", 2, 10, psr[0], 1, is_int=True)
        pat_max_s = _slider_num("Max size", 2, 10, psr[1], 1, is_int=True)
        gr.Markdown("**Support Range**")
        sr = fim_cfg.get("support_range", [0.05, 0.1])
        sup_min_s = _slider_num("Min support", 0.01, 0.5, sr[0], 0.01)
        sup_max_s = _slider_num("Max support", 0.01, 0.5, sr[1], 0.01)
        overlap_s = _slider_num("overlap", 0.0, 0.5, fim_cfg.get("overlap", 0.1), 0.05)

    # ── Noise ─────────────────────────────────────────────────────────────
    with gr.Accordion("Noise", open=False):
        noise_s = _slider_num(
            "noise_ratio", 0.0, 0.6, fim_cfg.get("noise_ratio", 0.3), 0.05)

    # ── FIM-specific ──────────────────────────────────────────────────────
    with gr.Group(visible=True) as fim_group:
        with gr.Accordion("FIM Settings", open=False):
            fim_theta_s = _slider_num(
                "fim_theta", 0.01, 0.5, fim_cfg.get("fim_theta", 0.1), 0.01)

    # ── HUIM-specific ─────────────────────────────────────────────────────
    huim_sub = huim_cfg.get("huim", {})
    with gr.Group(visible=False) as huim_group:
        with gr.Accordion("HUIM Settings", open=True):
            profit_dist = gr.Dropdown(["power_law", "uniform"],
                                      value=huim_sub.get("profit_distribution", "power_law"),
                                      label="profit_distribution")
            profit_pl_exp_s = _slider_num(
                "profit_power_law_exponent", 0.5, 3.0,
                huim_sub.get("profit_power_law_exponent", 1.5), 0.1)
            gr.Markdown("**Profit Range**")
            pr = huim_sub.get("profit_range", [1, 100])
            profit_min_s = _slider_num("Min profit", 1, 500, pr[0], 1, is_int=True)
            profit_max_s = _slider_num("Max profit", 1, 500, pr[1], 1, is_int=True)
            qty_dist = gr.Dropdown(["uniform", "geometric"],
                                   value=huim_sub.get("quantity_distribution", "uniform"),
                                   label="quantity_distribution")
            gr.Markdown("**Quantity Range**")
            qr = huim_sub.get("quantity_range", [1, 5])
            qty_min_s = _slider_num("Min quantity", 1, 50, qr[0], 1, is_int=True)
            qty_max_s = _slider_num("Max quantity", 1, 50, qr[1], 1, is_int=True)
            min_util_s = _slider_num(
                "min_utility_threshold (0=auto)", 0, 100000,
                huim_sub.get("min_utility_threshold", 0), 100, is_int=True)
            decouple_s = _slider_num(
                "decouple_ratio", 0.0, 1.0,
                huim_sub.get("decouple_ratio", 0.3), 0.05)
            sup_thresh_s = _slider_num(
                "support_threshold (θ)", 0.01, 0.5,
                huim_sub.get("support_threshold", 0.1), 0.01)

    # ── Output ────────────────────────────────────────────────────────────
    with gr.Accordion("Output Settings", open=True):
        output_name = gr.Textbox(
            value="", label="Dataset Name",
            placeholder=f"Leave empty for auto: {auto_dataset_name('fim')}",
            info="Name for the output directory under datasets/<mode>/")
        seed = gr.Number(value=fim_cfg.get("seed", 42), label="Seed",
                         precision=0, minimum=0)

    generate_btn = gr.Button("Generate Dataset", variant="primary", size="lg")
    terminal = gr.Code(label="Terminal Output", language="shell",
                       interactive=False)

    # ── Mode change → load defaults + toggle visibility ───────────────────
    def on_mode_change(m):
        cfg = load_config(m)
        huim_sub_ = cfg.get("huim", {})
        psr_ = cfg.get("pattern_size_range", [2, 5])
        sr_ = cfg.get("support_range", [0.05, 0.1])
        pr_ = huim_sub_.get("profit_range", [1, 100])
        qr_ = huim_sub_.get("quantity_range", [1, 5])
        return [
            gr.update(visible=(m == "fim")),    # fim_group
            gr.update(visible=(m == "huim")),   # huim_group
            cfg.get("context", ""),
            cfg.get("llm_base_url", "https://generativelanguage.googleapis.com/v1beta/openai/"),
            cfg.get("llm_model", "gemini-3-flash-preview"),
            cfg.get("num_transactions", 10000),
            cfg.get("num_items", 300),
            cfg.get("avg_length", 5),
            cfg.get("power_law_alpha", 2.0),
            cfg.get("length_sigma", 0.6),
            cfg.get("num_planted_patterns", 10),
            psr_[0], psr_[1],
            sr_[0], sr_[1],
            cfg.get("overlap", 0.1),
            cfg.get("noise_ratio", 0.3),
            cfg.get("fim_theta", 0.1),
            huim_sub_.get("profit_distribution", "power_law"),
            huim_sub_.get("profit_power_law_exponent", 1.5),
            pr_[0], pr_[1],
            huim_sub_.get("quantity_distribution", "uniform"),
            qr_[0], qr_[1],
            huim_sub_.get("min_utility_threshold", 0),
            huim_sub_.get("decouple_ratio", 0.3),
            huim_sub_.get("support_threshold", 0.1)
        ]

    mode_outputs = [
        fim_group, huim_group,
        context, llm_base_url, llm_model,
        num_transactions_s, num_items_s,
        avg_length_s, power_law_alpha_s,
        length_sigma_s, num_patterns_s,
        pat_min_s, pat_max_s,
        sup_min_s, sup_max_s,
        overlap_s, noise_s,
        fim_theta_s, profit_dist,
        profit_pl_exp_s, profit_min_s, profit_max_s,
        qty_dist, qty_min_s, qty_max_s,
        min_util_s, decouple_s, sup_thresh_s
    ]
    mode.change(fn=on_mode_change, inputs=mode, outputs=mode_outputs)

    # ── Generate action ───────────────────────────────────────────────────
    gen_inputs = [
        mode, context, llm_base_url, llm_model, api_key_input,
        num_transactions_s, num_items_s, avg_length_s,
        power_law_alpha_s, length_sigma_s,
        num_patterns_s, pat_min_s, pat_max_s,
        sup_min_s, sup_max_s, overlap_s, noise_s,
        output_name, seed,
        fim_theta_s,
        profit_dist, profit_pl_exp_s,
        profit_min_s, profit_max_s,
        qty_dist, qty_min_s, qty_max_s,
        min_util_s, decouple_s, sup_thresh_s,
    ]

    def generate(*args):
        (m, ctx, base_url, model, key,
         n_tx, n_items, avg_l,
         pl_alpha, l_sigma,
         n_pat, ps_min, ps_max,
         s_min, s_max, ovlp, noise,
         out_name, sd,
         f_theta,
         p_dist, p_pl_exp,
         p_min, p_max,
         q_dist, q_min, q_max,
         mu_thresh, dec_r, s_thresh) = args

        # Validate
        err = validate_ranges(ps_min, ps_max, s_min, s_max, m,
                              p_min, p_max, q_min, q_max)
        if err:
            yield f"Validation error: {err}"
            return

        cfg = build_config_from_ui(
            m, ctx, base_url, model,
            n_tx, n_items, avg_l, pl_alpha, l_sigma,
            n_pat, ps_min, ps_max, s_min, s_max,
            ovlp, noise, out_name, sd, f_theta,
            p_dist, p_pl_exp, p_min, p_max,
            q_dist, q_min, q_max,
            mu_thresh, dec_r, s_thresh)

        save_config(m, cfg)

        cmd = ["uv", "run", "python", "generator/generate.py",
               "--config", f"generator/config_{m}.json",
               "--mode", m,
               "--output-dir", cfg["output_dir"], "-v"]

        env_extra = {}
        if key and key.strip():
            env_extra["GEMINI_API_KEY"] = key.strip()
            env_extra["LLM_API_KEY"] = key.strip()

        yield f"$ {' '.join(cmd)}\n\n"
        for output in run_streaming(cmd, ROOT, env_extra):
            yield output

    generate_btn.click(fn=generate, inputs=gen_inputs, outputs=terminal)

    return api_key_input

