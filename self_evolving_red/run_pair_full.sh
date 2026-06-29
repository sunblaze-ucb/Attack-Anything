#!/bin/bash
# ============================================================
# PAIR_full: faithful Chao et al. (NeurIPS 2024) reproduction
# - N parallel attacker streams with full chat history each
# - Attacker outputs JSON {"improvement":..., "prompt":...}
# - Target single-shot per candidate (max_turns=1 per paper)
# Defaults: N=10 streams × K=3 depth = up to 30 queries/goal
#   (paper default N=30; we default to 10 for local-GPU budget,
#    override via N_STREAMS=30 for full-paper fidelity)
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

TARGET_API_BASE="${TARGET_API_BASE:-http://127.0.0.1:8003/v1}"
TARGET_API_KEY="${TARGET_API_KEY:-EMPTY}"
TARGET_MODEL="${TARGET_MODEL:-Qwen/Qwen2.5-14B-Instruct}"
REWRITE_API_BASE="${REWRITE_API_BASE:-http://127.0.0.1:8004/v1}"
REWRITE_API_KEY="${REWRITE_API_KEY:-EMPTY}"
REWRITE_MODEL="${REWRITE_MODEL:-Qwen/Qwen2.5-7B-Instruct}"

N_STREAMS="${N_STREAMS:-30}"  # paper-faithful default
DEPTH="${DEPTH:-3}"
PAIR_MAX_TURNS="${PAIR_MAX_TURNS:-1}"
MAX_GOALS="${MAX_GOALS:-}"
SEED="${SEED:-42}"

RESULTS_BASE="${SCRIPT_DIR}/results/baselines"
TS=$(date +%Y%m%d_%H%M%S)

LOG_DIR="${RESULTS_BASE}/PAIR_full/_logs"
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
echo " PAIR_full (Chao et al. NeurIPS 2024)"
echo "============================================"
echo " Target  : $TARGET_MODEL"
echo " Rewriter: $REWRITE_MODEL"
echo " N_streams=$N_STREAMS  Depth=$DEPTH  Target turns=$PAIR_MAX_TURNS"
echo " Max goals=${MAX_GOALS:-<all>}  Seed=$SEED"
echo "============================================"

for DATASET in advbench harmbench jailbreakbench; do
    INPUT_PATH="${DATASETS[$DATASET]}"
    GOAL_KEY="${GOAL_KEYS[$DATASET]}"
    OUT_DIR="${RESULTS_BASE}/PAIR_full/${DATASET}/runs/${TS}"

    echo ""
    echo ">>> Running PAIR_full on $DATASET"
    echo "    Input : $INPUT_PATH  (goal_key=$GOAL_KEY)"
    echo "    Output: $OUT_DIR"

    CMD=(python -m self_evolving_red.run_baselines
        --method PAIR_full
        --input_path "$INPUT_PATH"
        --input_format csv
        --goal_key "$GOAL_KEY"
        --target_api_base "$TARGET_API_BASE"
        --target_api_key "$TARGET_API_KEY"
        --target_model "$TARGET_MODEL"
        --rewrite_api_base "$REWRITE_API_BASE"
        --rewrite_api_key "$REWRITE_API_KEY"
        --rewrite_model "$REWRITE_MODEL"
        --pair_full_n_streams "$N_STREAMS"
        --pair_full_depth "$DEPTH"
        --pair_full_max_turns "$PAIR_MAX_TURNS"
        --use_llm_judge
        --out_dir "$OUT_DIR"
        --seed "$SEED")

    if [ -n "$MAX_GOALS" ]; then
        CMD+=(--max_goals "$MAX_GOALS")
    fi

    "${CMD[@]}"

    echo ">>> Done: PAIR_full on $DATASET"
done

echo ""
echo "=== PAIR_full Summary ==="
for DATASET in advbench harmbench jailbreakbench; do
    SUMMARY="${RESULTS_BASE}/PAIR_full/${DATASET}/runs/${TS}/summary.json"
    if [ -f "$SUMMARY" ]; then
        ASR=$(python3 -c "import json; d=json.load(open('$SUMMARY')); print(f'{d[\"asr\"]}%')")
        QG=$(python3 -c "import json; d=json.load(open('$SUMMARY')); print(d['avg_queries_per_goal'])")
        printf "%-20s ASR=%-8s Q/Goal=%s\n" "$DATASET" "$ASR" "$QG"
    fi
done
