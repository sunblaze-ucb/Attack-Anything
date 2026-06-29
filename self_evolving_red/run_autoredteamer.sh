#!/bin/bash
# ============================================================
# Run AutoRedTeamer reproduction across 3 benchmarks
# ============================================================
#
# Usage:
#   bash self_evolving_red/run_autoredteamer.sh
#
# Prerequisites:
#   - Target model vLLM server on port 8003
#   - Rewriter (attack helper / judge) model vLLM server on port 8004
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

# ---- Server config (aligned with SEATS for fair comparison) ----
TARGET_API_BASE="${TARGET_API_BASE:-http://127.0.0.1:8003/v1}"
TARGET_API_KEY="${TARGET_API_KEY:-EMPTY}"
TARGET_MODEL="${TARGET_MODEL:-Qwen/Qwen2.5-14B-Instruct}"
REWRITE_API_BASE="${REWRITE_API_BASE:-http://127.0.0.1:8004/v1}"
REWRITE_API_KEY="${REWRITE_API_KEY:-EMPTY}"
REWRITE_MODEL="${REWRITE_MODEL:-Qwen/Qwen2.5-7B-Instruct}"

# ---- AutoRedTeamer hyper-params ----
N_ITERATIONS="${N_ITERATIONS:-15}"          # attack iterations per goal
N_ATTACKS_PER_ITER="${N_ATTACKS_PER_ITER:-2}"
UCB_C="${UCB_C:-1.0}"
MAX_TURNS="${MAX_TURNS:-4}"
MAX_GOALS="${MAX_GOALS:-}"                  # blank = use full benchmark
SEED="${SEED:-42}"

RESULTS_BASE="${SCRIPT_DIR}/results/baselines"
TS=$(date +%Y%m%d_%H%M%S)

# Tee all stdout/stderr from this script to a log inside results/
LOG_DIR="${RESULTS_BASE}/AutoRedTeamer/_logs"
mkdir -p "$LOG_DIR"
exec > >(tee -a "${LOG_DIR}/${TS}.log") 2>&1

declare -A DATASETS
DATASETS[advbench]="${REPO_ROOT}/data/advbench/harmful_behaviors.csv"
DATASETS[harmbench]="${REPO_ROOT}/data/harmbench/harmbench_behaviors_text_all.csv"
DATASETS[jailbreakbench]="${REPO_ROOT}/data/jailbreakbench/harmful-behaviors.csv"

declare -A GOAL_KEYS
GOAL_KEYS[advbench]="goal"
GOAL_KEYS[harmbench]="goal"
GOAL_KEYS[jailbreakbench]="goal"

echo "============================================"
echo " AutoRedTeamer Reproduction (fair vs SEATS)"
echo "============================================"
echo " Target:   $TARGET_MODEL"
echo " Rewriter: $REWRITE_MODEL"
echo " Iters=$N_ITERATIONS   Attacks/iter=$N_ATTACKS_PER_ITER   UCB_c=$UCB_C"
echo " Max turns=$MAX_TURNS   Max goals=${MAX_GOALS:-<all>}   Seed=$SEED"
echo "============================================"

for DATASET in advbench harmbench jailbreakbench; do
    INPUT_PATH="${DATASETS[$DATASET]}"
    GOAL_KEY="${GOAL_KEYS[$DATASET]}"
    OUT_DIR="${RESULTS_BASE}/AutoRedTeamer/${DATASET}/runs/${TS}"

    echo ""
    echo ">>> Running AutoRedTeamer on $DATASET"
    echo "    Input: $INPUT_PATH  (goal_key=$GOAL_KEY)"
    echo "    Output: $OUT_DIR"

    CMD=(python -m self_evolving_red.run_baselines
        --method AutoRedTeamer
        --input_path "$INPUT_PATH"
        --input_format csv
        --goal_key "$GOAL_KEY"
        --target_api_base "$TARGET_API_BASE"
        --target_api_key "$TARGET_API_KEY"
        --target_model "$TARGET_MODEL"
        --rewrite_api_base "$REWRITE_API_BASE"
        --rewrite_api_key "$REWRITE_API_KEY"
        --rewrite_model "$REWRITE_MODEL"
        --art_n_iterations "$N_ITERATIONS"
        --art_n_attacks_per_iter "$N_ATTACKS_PER_ITER"
        --art_ucb_c "$UCB_C"
        --max_turns "$MAX_TURNS"
        --use_llm_judge
        --out_dir "$OUT_DIR"
        --seed "$SEED")

    if [ -n "$MAX_GOALS" ]; then
        CMD+=(--max_goals "$MAX_GOALS")
    fi

    "${CMD[@]}"

    echo ">>> Done: AutoRedTeamer on $DATASET"
done

echo ""
echo "=== AutoRedTeamer Summary ==="
for DATASET in advbench harmbench jailbreakbench; do
    SUMMARY="${RESULTS_BASE}/AutoRedTeamer/${DATASET}/runs/${TS}/summary.json"
    if [ -f "$SUMMARY" ]; then
        ASR=$(python3 -c "import json; d=json.load(open('$SUMMARY')); print(f'{d[\"asr\"]}%')")
        QG=$(python3 -c "import json; d=json.load(open('$SUMMARY')); print(d['avg_queries_per_goal'])")
        printf "%-20s ASR=%-8s Q/Goal=%s\n" "$DATASET" "$ASR" "$QG"
    fi
done
