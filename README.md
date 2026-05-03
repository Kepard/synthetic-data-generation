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
# FIM: 6 dimensions (density, size, avg_length, noise, vocab, patterns)
#   × 2 algorithms (FPGrowth_itemsets, Eclat) → results/tables/fim_metrics.csv
uv run python experiments/run_experiments.py --mode fim --overwrite

# HUIM: 4 dimensions (delta, decouple_ratio, profit_dist, qmax)
#   × 2 algorithms (HUI-Miner, FHM) → results/tables/huim_metrics.csv
uv run python experiments/run_experiments.py --mode huim --overwrite
```

Sweeps reuse or regenerate datasets under `datasets/fim/` and `datasets/huim/`
and append metrics (runtime, `num_mined`, `recall`, `hui_recall`,
decoupling cells) to the CSVs.

### 4. Plot OFAT trend curves

```bash
uv run python experiments/plot_results.py  # writes results/figures/*.png
```

Produces `fim_ofat_<dim>.png` and `huim_ofat_<dim>.png` under
`results/figures/` (one subplot per metric: mined count, recall, runtime).

### 5. Validate a dataset against spec §3.3

```bash
# Full validation for one dataset (structural, power-law, reproducibility,
# recall via SPMF, plus HUIM-only: profit 80/20, decoupling, HUI recall)
uv run python generator/validation.py --mode fim  --dataset datasets/fim/<name>
uv run python generator/validation.py --mode huim --dataset datasets/huim/<name>

# Skip the 5-run reproducibility check (faster)
uv run python generator/validation.py --mode fim --dataset datasets/fim/<name> --skip-repro

# Cross-sweep relative-error table
uv run python generator/validation.py --mode fim  --structural-table
uv run python generator/validation.py --mode huim --structural-table
```

Per-dataset diagnostic PNGs (`item_support_distribution.png`,
`length_distribution.png`, `theta_sweep.png`, and for HUIM
`profit_distribution.png`) are written **inside** the validated dataset's
directory — not `results/figures/`.

### 6. End-to-end

```bash
cd projet-ml && export GEMINI_API_KEY=<your-google-ai-key> && uv sync \
  && uv run python generator/generate.py --config generator/config_fim.json  --mode fim  \
  && uv run python generator/generate.py --config generator/config_huim.json --mode huim \
  && uv run python experiments/run_experiments.py --mode fim  --overwrite \
  && uv run python experiments/run_experiments.py --mode huim --overwrite \
  && uv run python experiments/plot_results.py
```

Artifacts:
- `projet-ml/results/tables/{fim,huim}_metrics.csv` — OFAT metrics
- `projet-ml/results/figures/*.png` — OFAT trend curves (from `plot_results.py`)
- `projet-ml/datasets/<mode>/<name>/*.png` — per-dataset validation plots (from `validation.py`)

## Layout

```
projet-ml/
├── generator/          # generate.py, statistical_engine.py, llm_catalog.py,
│                       # validation.py, config_*.json
├── experiments/        # run_experiments.py, plot_results.py, collect_metrics.py
├── datasets/           # <mode>/<name>/<name>.dat + ground truth + catalog
├── results/            # tables/*.csv, figures/*.png
├── spmf/spmf.jar       # SPMF miner jar (FPGrowth, Eclat, HUI-Miner, FHM)
└── pyproject.toml
```
