# Machine Learning Project – M1 ISD

## Project Overview

M1 ISD course project. Students work in groups of 4 and choose one of two topics.
Our group selected **Topic 2 – LLM-Based Synthetic Data for Pattern Mining**.

## Student Group Information

- Bogdan Gorelov
- Hacene Ourlis
- Mohand Zeggane
- Raouf Medjadj

## Topic 2 – LLM-Based Synthetic Data for Pattern Mining

**Objective.** Generate synthetic transactional data with LLMs for pattern-mining
experiments (FIM + HUIM), and evaluate the generator with SPMF algorithms.

**Scope.**
- Part 1 – prompt design + dataset-property definitions (density, sparsity,
  power-law item distribution, frequent/rare patterns). Inspiration:
  [IBMGenerator](https://github.com/zakimjz/IBMGenerator).
- Part 2 – generate datasets across OFAT sweeps, validate statistical
  properties, run SPMF miners (FPGrowth / Eclat for FIM; HUI-Miner / FHM for HUIM).
- Part 3 – reproducible repository (this README).

Architecture: an **OpenAI-compatible** Chat Completions API produces the
semantic catalog + affinity matrix (`llm_catalog.py`); a declarative statistical
engine plants patterns and samples transactions with controlled distributions.
Default configs target **Gemini** via Google’s OpenAI-compatible endpoint; you
can point `llm_base_url` / `llm_model` at any compatible provider.

---

### Frontend (Gradio Web UI)

A browser-based interface is available for all the steps above. It uses
[Gradio](https://www.gradio.app/).

```bash
cd projet-ml
uv sync
uv run gradio app.py          # opens at http://localhost:7860
```

The UI has four tabs:

| Tab | Description |
|-----|-------------|
| **Generate** | Configure and run dataset generation via sliders and text fields. Persists config changes to `config_*.json`. |
| **Datasets** | Browse generated datasets, preview decoded transactions, and inspect individual files (`.dat`, `.json`). |
| **Validation** | Run structural, distributional, and recall checks. Displays a pass/fail summary and interactive diagnostic Plotly charts (support, length distribution, profit distribution, and theta sweep). |
| **Experiments** | Select a generated dataset, edit `ofat_config.json`, run OFAT, and view dataset-local Plotly charts + CSV metrics. |

---


## Reproduction

### 1. Prerequisites

- Python 3.13
- [`uv`](https://docs.astral.sh/uv/) for dependency management
- Java (for SPMF). `spmf.jar` ships at `projet-ml/spmf/spmf.jar`.
- An API key for your chosen LLM backend (see configs `llm_base_url` /
  `llm_model`). For the shipped Gemini setup, use a Google AI key with access to
  the configured model (e.g. `gemini-3-flash-preview`).

```bash
cd projet-ml
uv sync
# First non-empty wins: LLM_API_KEY, OPENAI_API_KEY, or GEMINI_API_KEY
export GEMINI_API_KEY=<your-google-ai-key>   # typical for default Gemini configs
# export OPENAI_API_KEY=<key>                # if using api.openai.com (set llm_* in JSON)
# export LLM_API_KEY=<key>                   # generic alias for proxies / other vendors
```

All commands below assume `projet-ml/` as the working directory and are
invoked via `uv run` (which uses the synced venv automatically).

### 2. Generate a dataset

```bash
# FIM baseline → datasets/fim/<name>/
uv run python generator/generate.py --config generator/config_fim.json --mode fim

# HUIM baseline → datasets/huim/<name>/
uv run python generator/generate.py --config generator/config_huim.json --mode huim
```

Each run writes `<name>.dat` (SPMF format), `<name>_groundtruth.json` (planted
patterns, measured stats, config snapshot), and `<name>_catalog.json` (item-id
→ name map). Override the output directory with `--output-dir`.

**LLM settings** live in the JSON config: `llm_base_url` (OpenAI-compatible API
root) and `llm_model`. If `llm_base_url` is omitted, the code falls back to
Gemini’s OpenAI-compatible URL (see default configs).

### 3. Run OFAT sweeps

```bash
# First create or edit the dataset-local OFAT config from the Gradio
# Experiments tab, or copy one of:
#   experiments/ofat_fim_default.json
#   experiments/ofat_huim_default.json

uv run python experiments/run_experiments.py \
  --dataset datasets/fim/<name> \
  --config datasets/fim/<name>/ofat_config.json \
  --overwrite
```

OFAT is dataset-scoped. It requires the selected dataset folder to already
exist and to contain its generated `*_groundtruth.json` with `config_snapshot`,
`catalog`, and `affinity`. If not, regenerate that dataset first. Outputs are
written under `datasets/<mode>/<name>/ofat/`, including `<mode>_metrics.csv`
and generated sweep-point datasets.

### 4. Validate a dataset against spec §3.3

```bash
# Full validation for one dataset (structural, power-law, reproducibility,
# recall via SPMF, plus HUIM-only: profit 80/20, decoupling, HUI recall).
# Mode (fim/huim) is automatically inferred from the dataset folder path!
uv run python generator/validation.py --dataset datasets/fim/<name>
uv run python generator/validation.py --dataset datasets/huim/<name>

# Skip the 5-run reproducibility check (faster)
uv run python generator/validation.py --dataset datasets/fim/<name> --skip-repro

# You can also explicitly specify --mode if the dataset is in a non-standard location:
uv run python generator/validation.py --mode fim --dataset path/to/<name>
```

### 5. End-to-end

```bash
cd projet-ml && export GEMINI_API_KEY=<your-google-ai-key> && uv sync \
  && uv run python generator/generate.py --config generator/config_fim.json  --mode fim  \
  && uv run python generator/generate.py --config generator/config_huim.json --mode huim
```

Artifacts:
- `projet-ml/datasets/<mode>/<name>/ofat/<mode>_metrics.csv` — OFAT metrics
- `projet-ml/datasets/<mode>/<name>/ofat/<dim_value>/` — OFAT sweep datasets


## Layout

```
projet-ml/
├── app.py              # Gradio web frontend entry point
├── frontend/           # tab_generate, tab_datasets, tab_validation,
│                       # tab_experiments, helpers
├── generator/          # generate.py, statistical_engine.py, llm_catalog.py,
│                       # validation.py, config_*.json
├── experiments/        # run_experiments.py, OFAT defaults, collect_metrics.py
├── datasets/           # <mode>/<name>/<name>.dat + ground truth + catalog
├── spmf/spmf.jar       # SPMF miner jar (FPGrowth, Eclat, HUI-Miner, FHM)
└── pyproject.toml
```
