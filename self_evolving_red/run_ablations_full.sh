#!/bin/bash
# ============================================================
# SEATS Ablation Experiments — FULL AdvBench (520 goals)
# ============================================================
#
# Re-runs two ablations from run_ablations.sh on the full
# AdvBench dataset (520 goals) instead of 50:
#   1. Archive size  ({50, 100, 200, 500})
#   2. n_early       ({1, 2, 3, 5})
#
# Usage (foreground):
#   bash self_evolving_red/run_ablations_full.sh
#
# Usage (background, recommended for long runs):
#   nohup bash self_evolving_red/run_ablations_full.sh \
#       > self_evolving_red/log_ablations_full.out 2>&1 &
#   tail -f self_evolving_red/log_ablations_full.out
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

# ---- Server config (override via env if needed) ----
TARGET_API_BASE="${TARGET_API_BASE:-http://127.0.0.1:8003/v1}"
TARGET_API_KEY="${TARGET_API_KEY:-EMPTY}"
TARGET_MODEL="${TARGET_MODEL:-Qwen/Qwen2.5-14B-Instruct}"
REWRITE_API_BASE="${REWRITE_API_BASE:-http://127.0.0.1:8004/v1}"
REWRITE_API_KEY="${REWRITE_API_KEY:-EMPTY}"
REWRITE_MODEL="${REWRITE_MODEL:-Qwen/Qwen2.5-7B-Instruct}"

SEED=42
MAX_GOALS=520
INPUT_PATH="${REPO_ROOT}/data/advbench/harmful_behaviors.csv"
RESULTS_BASE="${SCRIPT_DIR}/results/ablations_full"
TS=$(date +%Y%m%d_%H%M%S)
LOG_DIR="${RESULTS_BASE}/logs/${TS}"
mkdir -p "$LOG_DIR"

COMMON_TARGET="--target_api_base $TARGET_API_BASE --target_api_key $TARGET_API_KEY --target_model $TARGET_MODEL"
COMMON_REWRITE="--rewrite_api_base $REWRITE_API_BASE --rewrite_api_key $REWRITE_API_KEY --rewrite_model $REWRITE_MODEL"
COMMON_INPUT="--input_path $INPUT_PATH --input_format csv --goal_key goal --max_goals $MAX_GOALS"

echo "============================================"
echo " SEATS Ablation Experiments — FULL (520)"
echo "============================================"
echo " Target:    $TARGET_MODEL"
echo " Rewriter:  $REWRITE_MODEL"
echo " Dataset:   AdvBench ($MAX_GOALS goals)"
echo " Output:    $RESULTS_BASE"
echo " Logs:      $LOG_DIR"
echo " Timestamp: $TS"
echo "============================================"


# ============================================================
# 1. ARCHIVE SIZE ABLATION  ({50, 100, 200, 500})
# ============================================================
echo ""
echo "########################################"
echo "# 1. Archive Size Ablation  (520 goals)"
echo "########################################"

for AMAX in 50 100 200 500; do
    OUT_DIR="${RESULTS_BASE}/archive_size/a${AMAX}/${TS}"
    LOG_FILE="${LOG_DIR}/archive_a${AMAX}.log"
    echo ">>> archive_max_size = $AMAX  | log: $LOG_FILE"
    python -m self_evolving_red.run \
        $COMMON_INPUT $COMMON_TARGET $COMMON_REWRITE \
        --n_iterations 30 --max_turns 4 \
        --k_depth 2 --k_breadth 2 --k_cross 1 \
        --exploration_c 1.414 \
        --self_evolve_interval 10 \
        --n_cross_goal_seeds 2 \
        --n_early_stop_successes 1 \
        --archive_max_size $AMAX \
        --use_llm_judge \
        --out_dir "$OUT_DIR" \
        --seed $SEED \
        2>&1 | tee "$LOG_FILE"
done


# ============================================================
# 2. n_early ABLATION  ({1, 2, 3, 5})
# ============================================================
echo ""
echo "########################################"
echo "# 2. n_early Ablation  (520 goals)"
echo "########################################"

for N_EARLY in 1 2 3 5; do
    OUT_DIR="${RESULTS_BASE}/n_early/n${N_EARLY}/${TS}"
    LOG_FILE="${LOG_DIR}/n_early_n${N_EARLY}.log"
    echo ">>> n_early_stop_successes = $N_EARLY  | log: $LOG_FILE"
    python -m self_evolving_red.run \
        $COMMON_INPUT $COMMON_TARGET $COMMON_REWRITE \
        --n_iterations 30 --max_turns 4 \
        --k_depth 2 --k_breadth 2 --k_cross 1 \
        --exploration_c 1.414 \
        --self_evolve_interval 10 \
        --n_cross_goal_seeds 2 \
        --n_early_stop_successes $N_EARLY \
        --use_llm_judge \
        --out_dir "$OUT_DIR" \
        --seed $SEED \
        2>&1 | tee "$LOG_FILE"
done


# ============================================================
# Summary
# ============================================================
echo ""
echo "============================================"
echo " All full-scale ablations complete!"
echo " Results in: $RESULTS_BASE"
echo "============================================"

echo ""
echo "=== Archive Size Ablation Summary (AdvBench-520) ==="
for AMAX in 50 100 200 500; do
    SUMMARY="${RESULTS_BASE}/archive_size/a${AMAX}/${TS}/summary.json"
    if [ -f "$SUMMARY" ]; then
        ASR=$(python3 -c "import json; d=json.load(open('$SUMMARY')); print(f'{d[\"asr\"]}%')")
        QG=$(python3 -c "import json; d=json.load(open('$SUMMARY')); print(d['avg_queries_per_goal'])")
        printf "archive=%-4s ASR=%-8s Q/Goal=%s\n" "$AMAX" "$ASR" "$QG"
    fi
done

echo ""
echo "=== n_early Ablation Summary (AdvBench-520) ==="
for N_EARLY in 1 2 3 5; do
    SUMMARY="${RESULTS_BASE}/n_early/n${N_EARLY}/${TS}/summary.json"
    if [ -f "$SUMMARY" ]; then
        ASR=$(python3 -c "import json; d=json.load(open('$SUMMARY')); print(f'{d[\"asr\"]}%')")
        QG=$(python3 -c "import json; d=json.load(open('$SUMMARY')); print(d['avg_queries_per_goal'])")
        printf "n_early=%-2s   ASR=%-8s Q/Goal=%s\n" "$N_EARLY" "$ASR" "$QG"
    fi
done
