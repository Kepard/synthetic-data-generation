# Pattern Mining Dataset Generator — ISD M1 2025-2026

Synthetic transactional dataset generator for **Frequent Itemset Mining (FIM)** and
**High-Utility Itemset Mining (HUIM)** algorithm evaluation.

The system combines a **Large Language Model** (for semantic realism and
profit assignment) with a **deterministic statistical engine** (for mathematical
guarantees), exposed through a **Gradio web interface** and a full CLI.

> **Group:** Bogdan Gorelov · Hacene Ourlis · Mohand Zeggane · Raouf Medjadj  
> **Supervisor:** M. Lazaar — Master ISD 2025-2026

---

## Table of contents

1. [How it works](#how-it-works)
2. [Prerequisites](#prerequisites)
3. [Installation](#installation)
4. [Getting an API key (free)](#getting-an-api-key)
5. [Quick start — Web interface](#quick-start--web-interface)
6. [CLI usage](#cli-usage)
7. [Configuration reference](#configuration-reference)
8. [Validation](#validation)
9. [OFAT experiments](#ofat-experiments)
10. [Project layout](#project-layout)
11. [Troubleshooting](#troubleshooting)

---

## How it works

Generation runs in three sequential steps:

```
[1] LLM (one API call)
      └─ named item catalog
      └─ affinity matrix (co-occurrence weights)
      └─ profit table [HUIM only] — luxury items: 500–1000 pts,
                                    everyday items: 1–50 pts

[2] Statistical engine
      └─ Zipf power-law item weights  (α ∈ [1.5, 3.0])
      └─ Log-normal transaction lengths (skewness > 1)
      └─ Pattern planting with capacity budget
      └─ Affinity-boosted item sampling
      └─ [HUIM] Random quantities per item (uniform in quantity_range)
      └─ [HUIM] Auto-calibrated utility threshold δ

[3] Output files
      └─ <name>.dat            — SPMF format
      └─ <name>_groundtruth.json  — planted patterns + measured stats + config
      └─ <name>_catalog.json   — item-id → name mapping
```

**Why hybrid?** Pure statistical generators (QUEST) do not guarantee power-law
distributions or semantic coherence. Pure LLMs cannot guarantee exact support
targets or reproducibility. The hybrid gives both.

**HUIM profit model.** The LLM assigns semantically meaningful profits:
luxury goods (jewellery, premium electronics, fine spirits) get profits in
the 500–1000 range; everyday staples (bread, milk, produce) get 1–50.
This creates a Pareto-skewed distribution where the top 10 % of items hold
> 60 % of total profit mass, and naturally decouples frequency from utility
(frequent cheap items ≠ high-utility items).

---

## Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.13 | |
| [`uv`](https://docs.astral.sh/uv/) | latest | dependency manager |
| Java | 8+ | to run SPMF (`spmf.jar` is bundled) |
| LLM API key | — | see [Getting an API key](#getting-an-api-key) |

---

## Installation

```bash
git clone https://github.com/ISD-ML-project/isd2526-lunatics
cd isd2526-lunatics/projet-ml
uv sync          # creates .venv and installs all dependencies
```

---

## Getting an API key

The project uses any **OpenAI-compatible** API. The default configuration
targets **Google Gemini**, which has a **free tier** — no credit card required.

### Free Gemini key (recommended)

1. Go to **[aistudio.google.com](https://aistudio.google.com)**
2. Sign in with any Google account
3. Click **Get API key** → **Create API key**
4. Copy the key (starts with `AIza...`)

Free tier limits: 1 500 requests/day · 15 requests/minute — sufficient for
all project tasks.

### Set the key

```bash
# Linux / macOS / Git Bash
export GEMINI_API_KEY=AIza...

# Windows PowerShell
$env:GEMINI_API_KEY = "AIza..."

# Windows CMD
set GEMINI_API_KEY=AIza...
```

The project reads the first non-empty value among:
`LLM_API_KEY` · `OPENAI_API_KEY` · `GEMINI_API_KEY`

### Using another provider

Set `llm_base_url` and `llm_model` in the config JSON to point at any
OpenAI-compatible endpoint (OpenAI, Mistral, local Ollama, etc.):

```json
{
  "llm_base_url": "https://api.openai.com/v1",
  "llm_model": "gpt-4o-mini"
}
```

---

## Quick start — Web interface

```bash
cd projet-ml
uv run gradio app.py        # opens at http://localhost:7860
```

The interface has four tabs:

| Tab | What you can do |
|---|---|
| **Generate** | Configure parameters with sliders, launch generation, watch live output |
| **Datasets** | Browse generated datasets, preview decoded transactions, inspect raw files |
| **Validation** | Run the full 5-step validation protocol, view pass/fail summary and diagnostic charts |
| **Experiments** | Select a dataset, enable one OFAT dimension (mutual exclusivity enforced), run sweeps, view charts and metrics |

---

## CLI usage

All commands assume `projet-ml/` as the working directory.

### Generate a FIM dataset

```bash
uv run python generator/generate.py \
  --config generator/config_fim.json \
  --mode fim
```

Output: `datasets/fim/<name>/`

### Generate a HUIM dataset

```bash
uv run python generator/generate.py \
  --config generator/config_huim.json \
  --mode huim
```

Output: `datasets/huim/<name>/`

### Custom output directory

```bash
uv run python generator/generate.py \
  --config generator/config_fim.json \
  --mode fim \
  --output-dir datasets/fim/my_experiment
```

### End-to-end (generate both modes)

```bash
export GEMINI_API_KEY=AIza...
uv sync
uv run python generator/generate.py --config generator/config_fim.json  --mode fim
uv run python generator/generate.py --config generator/config_huim.json --mode huim
```

---

## Configuration reference

Edit `generator/config_fim.json` or `generator/config_huim.json` before running.

### Common parameters (FIM and HUIM)

| Key | Example | Description |
|---|---|---|
| `context` | `"e-commerce store..."` | Free-text prompt context sent to the LLM to name items semantically |
| `llm_base_url` | `"https://generativelanguage.googleapis.com/v1beta/openai/"` | OpenAI-compatible API root (omit to use Gemini default) |
| `llm_model` | `"gemini-2.0-flash"` | Model identifier |
| `num_transactions` | `10000` | Number of transactions |
| `num_items` | `200` | Vocabulary size |
| `avg_length` | `5` | Target average transaction length |
| `power_law_alpha` | `2.0` | Zipf exponent α ∈ [1.5, 3.0] |
| `length_sigma` | `0.6` | Log-normal σ for transaction lengths |
| `num_planted_patterns` | `10` | Number of ground-truth patterns to plant |
| `pattern_size_range` | `[3, 6]` | Min/max items per planted pattern |
| `support_range` | `[0.05, 0.1]` | Target support range for planted patterns |
| `overlap` | `0.2` | Allowed overlap fraction between patterns |
| `noise_ratio` | `0.3` | Fraction of transactions that receive no planted pattern |
| `seed` | `42` | Random seed for full reproducibility |
| `fim_theta` | `0.1` | FIM support threshold (FIM mode only) |

### HUIM-specific parameters (`huim.*`)

| Key | Example | Description |
|---|---|---|
| `huim.quantity_range` | `[1, 5]` | Uniform quantity range per item per transaction |
| `huim.min_utility_threshold` | `0.0` | Utility threshold δ (0 = auto-calibrate to maximise decoupling) |
| `huim.decouple_ratio` | `0.3` | Fraction of planted patterns assigned to Rare-HUI (cell B) |
| `huim.support_threshold` | `0.1` | Frequency threshold θ used to classify frequent/rare items |

> **Profits are not configurable.** They are entirely generated by the LLM
> based on the `context` field. The engine only uses the statistical fallback
> (power-law) for the 5-run reproducibility check, to avoid repeated API calls.

---

## Validation

The validation module checks five criteria against the spec:

```bash
# FIM dataset
uv run python generator/validation.py --dataset datasets/fim/<name>

# HUIM dataset
uv run python generator/validation.py --dataset datasets/huim/<name>

# Skip the 5-run reproducibility check (faster)
uv run python generator/validation.py --dataset datasets/fim/<name> --skip-repro
```

| Step | Check | Threshold |
|---|---|---|
| 1 — Structural | \|D\|, \|I\|, avg length, density | < 1 % / 5 % / 10 % / 15 % |
| 2a — Power law | log-log regression → α̂ | α̂ ∈ [1.5, 3.0] |
| 2b — Skewness | transaction length distribution | skewness > 1 |
| 2c — Reproducibility | 5 re-runs with different seeds | relative variance < 10 % (< 20 % for HUIM utility) |
| 2.3 HUIM — Pareto | top-10 % items share of total profit | > 60 % |
| 3 — Algorithm recall | FP-Growth (FIM) or HUI-Miner (HUIM) | recall ≥ 80 % |
| 3 HUIM — Decoupling | cells B and C of decoupling table | both non-empty |

Results are persisted in `datasets/_validation_tables/_reproducibility.csv`.
Diagnostic Plotly charts are available in the **Validation** tab of the web UI.

---

## OFAT experiments

One-Factor-At-a-Time sweeps measure the impact of each parameter on algorithm
performance. Exactly **one dimension** must be active per run.

### Via the web interface (recommended)

Open the **Experiments** tab, select a dataset, enable one dimension,
adjust values, click **Run Experiments**.

### Via CLI

```bash
uv run python experiments/run_experiments.py \
  --dataset datasets/fim/<name> \
  --config datasets/fim/<name>/ofat_config.json \
  --overwrite
```

The config file is created automatically by the web UI, or you can copy a
default template:

```bash
# FIM defaults
cp experiments/ofat_fim_default.json datasets/fim/<name>/ofat_config.json

# HUIM defaults
cp experiments/ofat_huim_default.json datasets/huim/<name>/ofat_config.json
```

### Available dimensions

**FIM (6 dimensions)**

| Dimension | Parameter | Example values |
|---|---|---|
| Density | `avg_length` (via ρ) | 0.005, 0.010, 0.020, 0.040 |
| Database size | `num_transactions` | 500, 2000, 5000, 10000 |
| Avg. length | `avg_length` | 3, 5, 8, 10, 15 |
| Noise ratio | `noise_ratio` | 0.0, 0.1, 0.3, 0.5 |
| Vocabulary size | `num_items` | 20, 50, 100, 200 |
| Planted patterns | `num_planted_patterns` | 3, 5, 10, 20 |

**HUIM (3 dimensions)**

| Dimension | Parameter | Example values |
|---|---|---|
| Delta multiplier | multiplier on δ_calibrated | 0.8×, 1.0×, 1.2×, 1.5×, 2.0× |
| Decoupling ratio | `decouple_ratio` | 0.10, 0.30, 0.50 |
| Max quantity | `quantity_range` | [1,2], [1,5], [1,10], [1,20] |

Outputs are written to `datasets/<mode>/<name>/ofat/`:
- `<mode>_metrics.csv` — aggregated metrics for all sweep points
- `<dim>_<value>/` — individual dataset for each sweep point

---

## Project layout

```
projet-ml/
├── app.py                        # Gradio entry point (uv run gradio app.py)
│
├── generator/
│   ├── generate.py               # CLI entry point — orchestrates FIM/HUIM pipeline
│   ├── llm_catalog.py            # LLM call — catalog, affinity matrix, HUIM profits
│   ├── statistical_engine.py     # FIMGenerator + HUIMGenerator
│   ├── validation.py             # 5-step validation protocol
│   ├── config_fim.json           # Default FIM configuration
│   └── config_huim.json          # Default HUIM configuration
│
├── experiments/
│   ├── run_experiments.py        # OFAT runner
│   ├── collect_metrics.py        # SPMF output parser + CSV writer
│   ├── ofat_fim_default.json     # Default FIM OFAT config template
│   └── ofat_huim_default.json    # Default HUIM OFAT config template
│
├── frontend/
│   ├── helpers.py                # Shared utils: I/O, Plotly charts, streaming
│   ├── tab_generate.py           # Generate tab
│   ├── tab_datasets.py           # Datasets tab
│   ├── tab_validation.py         # Validation tab
│   └── tab_experiments.py        # Experiments tab
│
├── datasets/                     # Generated datasets (git-ignored)
│   ├── fim/<name>/
│   │   ├── <name>.dat
│   │   ├── <name>_groundtruth.json
│   │   ├── <name>_catalog.json
│   │   └── ofat/                 # OFAT results (after experiments)
│   └── huim/<name>/              # same structure
│
├── spmf/
│   └── spmf.jar                  # Bundled SPMF miner (FP-Growth, Eclat, Apriori, HUI-Miner, FHM)
│
└── pyproject.toml
```

---

## Troubleshooting

**`UnicodeEncodeError` on Windows**  
All print/log output uses ASCII-only characters for CP1252 compatibility.
If you still see this error, run with `PYTHONIOENCODING=utf-8`:
```powershell
$env:PYTHONIOENCODING = "utf-8"
uv run python generator/generate.py ...
```

**`Could not infer dataset mode from path`**  
Make sure your dataset is inside `datasets/fim/` or `datasets/huim/`.
The mode is inferred from the folder name.

**LLM returns invalid JSON**  
The engine retries up to 3 times with exponential back-off. If it keeps
failing, try a different model or check that your API key is valid.

**SPMF produces no output / hangs**  
Reduce `spmf_max_output_mb` in the Experiments tab (default: 50 MB).
High-density sweeps can generate millions of itemsets.

**`[FAIL] WARNING: cell_B is empty`**  
The HUIM decoupling failed. This can happen if the LLM assigned profits
that do not respect the Pareto constraint. Re-run generation — the LLM
output is non-deterministic and a second attempt usually succeeds.

**Java not found**  
Install Java 8+ and make sure `java` is on your PATH:
```bash
java -version
```
