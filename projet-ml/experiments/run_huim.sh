#!/usr/bin/env bash
# run_huim.sh — OFAT experiment runner for HUIM datasets.
#
# Sweeps two dimensions independently (one factor at a time):
#   1. delta (min_utility_threshold): 1000, 2000, 5000, 10000, 20000
#   2. decouple_ratio:                0.0, 0.10, 0.25, 0.50
#
# Each run: generate dataset → run HUI-Miner → collect metrics.
#
# Usage:
#   cd projet-ml
#   bash experiments/run_huim.sh
#
# Outputs:
#   datasets/huim/ofat_*/           generated datasets
#   results/tables/huim_metrics.csv accumulated metrics

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
GENERATOR="$ROOT/generator"
SPMF_JAR="$ROOT/spmf/spmf.jar"
METRICS="$SCRIPT_DIR/collect_metrics.py"
CSV_OUT="$ROOT/results/tables/huim_metrics.csv"

BASE_CONFIG="$GENERATOR/config_huim.json"

# ── Helpers ──────────────────────────────────────────────────────────────────

patch_config() {
    # Usage: patch_config <src> <dst> <key_path> <value>
    # Uses python3 to patch a nested JSON key.
    python3 - "$@" <<'EOF'
import json, sys
src, dst, key_path, value = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
with open(src) as f:
    cfg = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
keys = key_path.split(".")
obj = cfg
for k in keys[:-1]:
    obj = obj[k]
# Try to preserve numeric type
try:
    obj[keys[-1]] = float(value) if "." in value else int(value)
except ValueError:
    obj[keys[-1]] = value
with open(dst, "w") as f:
    json.dump(cfg, f, indent=2)
EOF
}

run_experiment() {
    local label="$1"
    local config="$2"
    local delta="$3"
    local out_dir="$ROOT/datasets/huim/$label"
    local spmf_out="/tmp/huim_spmf_${label}.txt"

    echo "────────────────────────────────────────"
    echo "  Running: $label  (delta=$delta)"

    # 1. Generate dataset
    (cd "$GENERATOR" && python3 generate.py --mode huim --config "$config" \
        --output-dir "$out_dir")

    local dat_file="$out_dir/${label}.dat"
    local gt_file="$out_dir/${label}_groundtruth.json"

    # 2. Run HUI-Miner
    local start_ms=$(python3 -c "import time; print(int(time.time()*1000))")
    java -jar "$SPMF_JAR" run HUI-Miner "$dat_file" "$spmf_out" "$delta"
    local end_ms=$(python3 -c "import time; print(int(time.time()*1000))")
    local runtime=$(( end_ms - start_ms ))

    # 3. Collect metrics
    python3 "$METRICS" --mode huim \
        --spmf-output "$spmf_out" \
        --groundtruth "$gt_file" \
        --algorithm HUI-Miner \
        --delta "$delta" \
        --runtime-ms "$runtime" \
        --csv-out "$CSV_OUT"

    rm -f "$spmf_out"
}

# ── OFAT Dimension 1: delta sweep (decouple_ratio fixed at 0.30) ─────────────

echo "===== OFAT dim 1: delta sweep ====="
DELTAS=(1000 2000 5000 10000 20000)

for delta in "${DELTAS[@]}"; do
    label="delta_${delta}"
    tmp_cfg="/tmp/huim_cfg_${label}.json"
    patch_config "$BASE_CONFIG" "$tmp_cfg" "huim.min_utility_threshold" "$delta"
    patch_config "$tmp_cfg"    "$tmp_cfg" "output_dir" "../datasets/huim/$label"
    run_experiment "$label" "$tmp_cfg" "$delta"
    rm -f "$tmp_cfg"
done

# ── OFAT Dimension 2: decouple_ratio sweep (delta fixed at 5000) ─────────────

echo ""
echo "===== OFAT dim 2: decouple_ratio sweep ====="
FIXED_DELTA=5000
RATIOS=(0.0 0.10 0.25 0.50)

for ratio in "${RATIOS[@]}"; do
    label="dratio_${ratio//./_}"
    tmp_cfg="/tmp/huim_cfg_${label}.json"
    patch_config "$BASE_CONFIG" "$tmp_cfg" "huim.decouple_ratio" "$ratio"
    patch_config "$tmp_cfg"    "$tmp_cfg" "huim.min_utility_threshold" "$FIXED_DELTA"
    patch_config "$tmp_cfg"    "$tmp_cfg" "output_dir" "../datasets/huim/$label"
    run_experiment "$label" "$tmp_cfg" "$FIXED_DELTA"
    rm -f "$tmp_cfg"
done

echo ""
echo "===== Done. Metrics → $CSV_OUT ====="
