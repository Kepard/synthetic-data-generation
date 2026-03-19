# ML Project 2025/2026 — Subject 2: Synthetic FIM Dataset Generator

Hybrid generator for **Frequent Itemset Mining (FIM)** datasets, implementing the methodology.

**Architecture:**
- **LLM (Gemini)** → semantic framing only: item catalog names + co-occurrence affinities
- **Statistical engine** → all mathematical precision: power-law distributions, pattern planting, SPMF output

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your Gemini API key

```bash
export GEMINI_API_KEY="your-key-here"
```

### 3. Edit the config

Copy and edit the example config:

```bash
cp generator/config_fim_example.json my_config.json
# Edit context, num_transactions, num_items, ground_truth, etc.
```

### 4. Generate a dataset

```bash
cd generator

# Full run (LLM catalog + statistical generation)
python generate.py --config config_fim_example.json

# No LLM (generic item names — fast, no API key needed)
python generate.py --config config_fim_example.json --no-llm

# Override output directory
python generate.py --config config_fim_example.json --output-dir datasets/fim/my_experiment

# Verbose logging
python generate.py --config config_fim_example.json -v
```

### 5. Validate

Open `validation.ipynb` in Jupyter and set the paths at the top:

```bash
jupyter notebook validation.ipynb
```

---

## Configuration Reference

All parameters go in a JSON config file. Keys starting with `_` are comments and are ignored.

| Parameter | Type | Description | Default |
|-----------|------|-------------|---------|
| `context` | str | Free-text description of the dataset domain (drives LLM) | — |
| `gemini_model` | str | Gemini model identifier | `gemini-2.5-flash-preview-04-17` |
| `num_transactions` | int | Number of transactions \|D\| | required |
| `num_items` | int | Vocabulary size \|I\| | required |
| `avg_length` | float | Average transaction length l̄ | — |
| `density` | float | ρ = total_items / (\|D\|·\|I\|). Takes precedence over `avg_length` | — |
| `power_law_alpha` | float | Zipf exponent for item support distribution. Typical range: [1.5, 3.0] | `2.0` |
| `length_sigma` | float | Log-normal σ for transaction lengths. Controls right-skew | `0.6` |
| `ground_truth` | list | Planted patterns: `[{"itemset": [1,2,3], "target_support": 0.25}]` | `[]` |
| `noise_ratio` | float | Fraction of transactions containing no planted pattern | `0.0` |
| `output_dir` | str | Output directory path | `datasets/fim/dataset` |
| `seed` | int\|null | RNG seed for reproducibility. `null` = non-deterministic | `null` |

> **Note on density vs avg_length:** if both are given, `density` takes precedence. A warning is logged if they differ by more than 15%.

---

## Output Files

For a dataset named `my_dataset` in `datasets/fim/my_dataset/`:

| File | Description |
|------|-------------|
| `my_dataset.dat` | SPMF-format transaction file (one line per transaction) |
| `my_dataset_groundtruth.json` | Planted patterns with target vs. measured support + catalog |
| `my_dataset_catalog.json` | Item ID → name mapping (reference only) |

### SPMF format

```
1 7 23 45
3 17 42 61 88
2 5
```

One transaction per line, items as space-separated integers (1-indexed).

---

## Repository Structure

```
project-ml/
├── generator/
│   ├── generate.py              # CLI entry point
│   ├── llm_catalog.py           # Gemini API — catalog + affinities
│   ├── statistical_engine.py    # Declarative transaction generation
│   └── config_fim_example.json  # Example configuration
├── datasets/
│   └── fim/
│       └── <experiment_name>/
│           ├── <name>.dat
│           ├── <name>_groundtruth.json
│           └── <name>_catalog.json
├── experiments/
│   └── run_fim.sh               # (future) automated SPMF experiments
├── results/
│   ├── figures/                 # Validation plots
│   └── tables/                  # CSV results
├── report/
├── validation.ipynb             # Step-by-step validation notebook
├── requirements.txt
└── README.md
```

---

## Statistical Guarantees

### Item support distribution

Item sampling probabilities are generated as a **Zipf power law**:

```
w_r = r^{-alpha},  r = 1..m,  then randomly permuted
```

The parameter `power_law_alpha` directly controls the exponent. The validation notebook fits α on the empirical log-log plot and checks α ∈ [1.5, 3.0].

### Transaction lengths

Sampled from a **log-normal** distribution, which is intrinsically right-skewed for any σ > 0:

```
L ~ LogNormal(mu, sigma)  where  E[L] = avg_length
```

`length_sigma = 0.6` yields skewness ≈ 2.0, consistent with real retail datasets (Zheng et al. 2001).

### Pattern planting

Each pattern is assigned to exactly `round(target_support × n)` transactions from the non-noise pool. Support error < 0.05 is expected for all patterns.

---

## References

- Lazaar, N. (2026). *Working Document — ML Project 2025/2026.*
- Zimmermann, A. (2019). Method evaluation, parametrization, and result validation in unsupervised data mining. Critical Survey.
- Zheng, Z., Kohavi, R., Mason, L. (2001). Real world performance of association rule algorithms. KDD.
- Fournier-Viger, P. et al. (2016). A survey of itemset mining. WIREs DMKD.
- SPMF library: https://www.philippe-fournier-viger.com/spmf/
