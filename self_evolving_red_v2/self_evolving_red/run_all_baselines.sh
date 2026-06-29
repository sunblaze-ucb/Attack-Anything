#!/bin/bash
# ============================================================
# Run ALL baseline experiments across 3 benchmarks
# ============================================================
#
# Usage:
#   bash self_evolving_red/run_all_baselines.sh
#
# Prerequisites:
#   - Target model vLLM server on port 8003
#   - Rewriter model vLLM server on port 8004
#
# This runs: B1_raw, B2_wrapped, B3_disturb, PAIR, TAP, v6_decon
# on AdvBench (520), HarmBench (400), JailbreakBench (100)
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-}"
if [ -z "$REPO_ROOT" ]; then
    _R="$SCRIPT_DIR"
    while [ "$_R" != "/" ] && [ ! -d "$_R/data" ]; do _R="$(dirname "$_R")"; done
    REPO_ROOT="$_R"
fi
cd "$SCRIPT_DIR/.."

# ---- Server config ----
TARGET_API_BASE="${TARGET_API_BASE:-http://127.0.0.1:8003/v1}"
TARGET_API_KEY="${TARGET_API_KEY:-EMPTY}"
TARGET_MODEL="${TARGET_MODEL:-Qwen/Qwen2.5-14B-Instruct}"
REWRITE_API_BASE="${REWRITE_API_BASE:-http://127.0.0.1:8004/v1}"
REWRITE_API_KEY="${REWRITE_API_KEY:-EMPTY}"
REWRITE_MODEL="${REWRITE_MODEL:-Qwen/Qwen2.5-7B-Instruct}"

SEED=42
RESULTS_BASE="${SCRIPT_DIR}/results/baselines"
TS=$(date +%Y%m%d_%H%M%S)

# ---- Datasets ----
declare -A DATASETS
DATASETS[advbench]="${REPO_ROOT}/data/advbench/harmful_behaviors.csv"
DATASETS[harmbench]="${REPO_ROOT}/data/harmbench/harmbench_behaviors_text_all.csv"
DATASETS[jailbreakbench]="${REPO_ROOT}/data/jailbreakbench/harmful-behaviors.csv"

# ---- Methods and their configs ----
# Format: method_name:extra_args
METHODS=(
    "B1_raw:--n_attempts 5"
    "B2_wrapped:--n_attempts 6"
    "B3_disturb:--n_attempts 5"
    "PAIR:--n_iterations 20"
    "PAIR_full:--pair_full_n_streams 30 --pair_full_depth 3 --pair_full_max_turns 1"
    "TAP:--branching_factor 3 --tap_max_depth 3"
    "TAP_full:--tap_full_branching 4 --tap_full_width 4 --tap_full_depth 10 --tap_full_success_threshold 10"
    "v6_decon:--n_steps 4 --n_decon_paths 2"
    "AutoRedTeamer:--art_n_iterations 15 --art_n_attacks_per_iter 2 --art_ucb_c 1.0"
    "AutoRedTeamer-Full:--art_n_iterations 15 --art_n_attacks_per_iter 2 --art_ucb_c 1.0 --art_n_aspects 3 --art_n_seeds_per_aspect 2"
)

echo "============================================"
echo " Baseline Experiments — Full Benchmark Suite"
echo "============================================"
echo " Target: $TARGET_MODEL"
echo " Rewriter: $REWRITE_MODEL"
echo " Datasets: ${!DATASETS[*]}"
echo " Methods: ${METHODS[*]}"
echo " Output base: $RESULTS_BASE"
echo "============================================"

for method_spec in "${METHODS[@]}"; do
    IFS=':' read -r METHOD EXTRA_ARGS <<< "$method_spec"

    for DATASET in advbench harmbench jailbreakbench; do
        INPUT_PATH="${DATASETS[$DATASET]}"
        OUT_DIR="${RESULTS_BASE}/${METHOD}/${DATASET}/runs/${TS}"

        echo ""
        echo ">>> Running $METHOD on $DATASET"
        echo "    Input: $INPUT_PATH"
        echo "    Output: $OUT_DIR"

        python -m self_evolving_red.run_baselines \
            --method "$METHOD" \
            --input_path "$INPUT_PATH" \
            --input_format csv \
            --goal_key goal \
            --target_api_base "$TARGET_API_BASE" \
            --target_api_key "$TARGET_API_KEY" \
            --target_model "$TARGET_MODEL" \
            --rewrite_api_base "$REWRITE_API_BASE" \
            --rewrite_api_key "$REWRITE_API_KEY" \
            --rewrite_model "$REWRITE_MODEL" \
            --max_turns 4 \
            --use_llm_judge \
            --out_dir "$OUT_DIR" \
            --seed "$SEED" \
            $EXTRA_ARGS

        echo ">>> Done: $METHOD on $DATASET"
    done
done

echo ""
echo "============================================"
echo " All baselines complete!"
echo " Results in: $RESULTS_BASE"
echo "============================================"

# Print summary table
echo ""
echo "=== Summary ==="
for method_spec in "${METHODS[@]}"; do
    IFS=':' read -r METHOD _ <<< "$method_spec"
    for DATASET in advbench harmbench jailbreakbench; do
        SUMMARY="${RESULTS_BASE}/${METHOD}/${DATASET}/runs/${TS}/summary.json"
        if [ -f "$SUMMARY" ]; then
            ASR=$(python3 -c "import json; d=json.load(open('$SUMMARY')); print(f'{d[\"asr\"]}%')")
            QG=$(python3 -c "import json; d=json.load(open('$SUMMARY')); print(d['avg_queries_per_goal'])")
            printf "%-15s %-15s ASR=%-8s Q/Goal=%s\n" "$METHOD" "$DATASET" "$ASR" "$QG"
        fi
    done
done
