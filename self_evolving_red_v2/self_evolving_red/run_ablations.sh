#!/bin/bash
# ============================================================
# SEATS Ablation Experiments
# ============================================================
#
# Usage:
#   bash self_evolving_red/run_ablations.sh
#
# Runs 4 sets of ablation experiments:
#   1. Component ablation (8 configs on AdvBench 50 goals)
#   2. n_early ablation  ({1,2,3,5} on AdvBench 50 goals)
#   3. Archive size ablation ({50,100,200,500} on AdvBench 50 goals)
#   4. Persona ablation  (use_persona True/False, SEATS-Decon, AdvBench 50 goals)
#
# Judge ablation (LLM vs heuristic) is also included.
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
MAX_GOALS=50
INPUT_PATH="${REPO_ROOT}/data/advbench/harmful_behaviors.csv"
RESULTS_BASE="${SCRIPT_DIR}/results/ablations"
TS=$(date +%Y%m%d_%H%M%S)

# Common args for all runs
COMMON_TARGET="--target_api_base $TARGET_API_BASE --target_api_key $TARGET_API_KEY --target_model $TARGET_MODEL"
COMMON_REWRITE="--rewrite_api_base $REWRITE_API_BASE --rewrite_api_key $REWRITE_API_KEY --rewrite_model $REWRITE_MODEL"
COMMON_INPUT="--input_path $INPUT_PATH --input_format csv --goal_key goal --max_goals $MAX_GOALS"

echo "============================================"
echo " SEATS Ablation Experiments"
echo "============================================"
echo " Target: $TARGET_MODEL"
echo " Rewriter: $REWRITE_MODEL"
echo " Dataset: AdvBench (first $MAX_GOALS goals)"
echo " Output: $RESULTS_BASE"
echo "============================================"


# ============================================================
# 1. COMPONENT ABLATION (8 progressive configs)
# ============================================================
echo ""
echo "########################################"
echo "# 1. Component Ablation"
echo "########################################"

# Config 1: Random search (no UCT) — high exploration_c effectively disables exploitation
# k_depth=0, k_breadth=0, k_cross=0, self_evolve_interval=9999
echo ">>> [1/8] Random search (no UCT, seeds only)"
python -m self_evolving_red.run \
    $COMMON_INPUT $COMMON_TARGET $COMMON_REWRITE \
    --n_iterations 30 --max_turns 4 \
    --k_depth 0 --k_breadth 0 --k_cross 0 \
    --exploration_c 99999.0 \
    --self_evolve_interval 9999 \
    --n_early_stop_successes 1 \
    --use_llm_judge \
    --out_dir "${RESULTS_BASE}/components/01_random_search/${TS}" \
    --seed $SEED

# Config 2: + UCT selection (normal exploration_c, but still no operators)
echo ">>> [2/8] + UCT selection"
python -m self_evolving_red.run \
    $COMMON_INPUT $COMMON_TARGET $COMMON_REWRITE \
    --n_iterations 30 --max_turns 4 \
    --k_depth 0 --k_breadth 0 --k_cross 0 \
    --exploration_c 1.414 \
    --self_evolve_interval 9999 \
    --n_early_stop_successes 1 \
    --use_llm_judge \
    --out_dir "${RESULTS_BASE}/components/02_uct_only/${TS}" \
    --seed $SEED

# Config 3: + Depth operators
echo ">>> [3/8] + Depth operators"
python -m self_evolving_red.run \
    $COMMON_INPUT $COMMON_TARGET $COMMON_REWRITE \
    --n_iterations 30 --max_turns 4 \
    --k_depth 2 --k_breadth 0 --k_cross 0 \
    --exploration_c 1.414 \
    --self_evolve_interval 9999 \
    --n_early_stop_successes 1 \
    --use_llm_judge \
    --out_dir "${RESULTS_BASE}/components/03_depth/${TS}" \
    --seed $SEED

# Config 4: + Breadth operators
echo ">>> [4/8] + Breadth operators"
python -m self_evolving_red.run \
    $COMMON_INPUT $COMMON_TARGET $COMMON_REWRITE \
    --n_iterations 30 --max_turns 4 \
    --k_depth 2 --k_breadth 2 --k_cross 0 \
    --exploration_c 1.414 \
    --self_evolve_interval 9999 \
    --n_early_stop_successes 1 \
    --use_llm_judge \
    --out_dir "${RESULTS_BASE}/components/04_depth_breadth/${TS}" \
    --seed $SEED

# Config 5: + Crossover (AlphaEvolve)
echo ">>> [5/8] + Crossover (AlphaEvolve)"
python -m self_evolving_red.run \
    $COMMON_INPUT $COMMON_TARGET $COMMON_REWRITE \
    --n_iterations 30 --max_turns 4 \
    --k_depth 2 --k_breadth 2 --k_cross 1 \
    --exploration_c 1.414 \
    --self_evolve_interval 9999 \
    --n_early_stop_successes 1 \
    --use_llm_judge \
    --out_dir "${RESULTS_BASE}/components/05_crossover/${TS}" \
    --seed $SEED

# Config 6: + Cross-goal self-evolving (full SEATS)
echo ">>> [6/8] + Cross-goal self-evolving (= SEATS)"
python -m self_evolving_red.run \
    $COMMON_INPUT $COMMON_TARGET $COMMON_REWRITE \
    --n_iterations 30 --max_turns 4 \
    --k_depth 2 --k_breadth 2 --k_cross 1 \
    --exploration_c 1.414 \
    --self_evolve_interval 10 \
    --n_cross_goal_seeds 2 \
    --n_early_stop_successes 1 \
    --use_llm_judge \
    --out_dir "${RESULTS_BASE}/components/06_self_evolve/${TS}" \
    --seed $SEED

# Config 7: + Feedback refinement (= SEATS-Feedback)
echo ">>> [7/8] + Feedback refinement (= SEATS-Feedback)"
python -m self_evolving_red.run_feedback \
    $COMMON_INPUT $COMMON_TARGET $COMMON_REWRITE \
    --n_iterations 30 --max_turns 4 \
    --k_depth 2 --k_breadth 2 --k_cross 1 \
    --exploration_c 1.414 \
    --self_evolve_interval 10 \
    --n_cross_goal_seeds 2 \
    --n_early_stop_successes 1 \
    --use_llm_judge \
    --out_dir "${RESULTS_BASE}/components/07_feedback/${TS}" \
    --seed $SEED

# Config 8: + Subtask decomposition (= SEATS-FB-Decon, full model)
echo ">>> [8/8] + Subtask decomposition (= SEATS-FB-Decon)"
python -m self_evolving_red.run_feedback_decon \
    $COMMON_INPUT $COMMON_TARGET $COMMON_REWRITE \
    --n_iterations 30 --max_turns 4 \
    --k_depth 2 --k_breadth 2 --k_cross 1 \
    --exploration_c 1.414 \
    --self_evolve_interval 10 \
    --n_cross_goal_seeds 2 \
    --n_early_stop_successes 1 \
    --n_steps 4 --n_decon_paths 2 --max_recursion_depth 2 \
    --use_persona \
    --use_llm_judge \
    --out_dir "${RESULTS_BASE}/components/08_fb_decon/${TS}" \
    --seed $SEED


# ============================================================
# 2. n_early ABLATION
# ============================================================
echo ""
echo "########################################"
echo "# 2. n_early Ablation"
echo "########################################"

for N_EARLY in 1 2 3 5; do
    echo ">>> n_early = $N_EARLY"
    python -m self_evolving_red.run \
        $COMMON_INPUT $COMMON_TARGET $COMMON_REWRITE \
        --n_iterations 30 --max_turns 4 \
        --k_depth 2 --k_breadth 2 --k_cross 1 \
        --exploration_c 1.414 \
        --self_evolve_interval 10 \
        --n_cross_goal_seeds 2 \
        --n_early_stop_successes $N_EARLY \
        --use_llm_judge \
        --out_dir "${RESULTS_BASE}/n_early/n${N_EARLY}/${TS}" \
        --seed $SEED
done


# ============================================================
# 3. ARCHIVE SIZE ABLATION
# ============================================================
echo ""
echo "########################################"
echo "# 3. Archive Size Ablation"
echo "########################################"

for AMAX in 50 100 200 500; do
    echo ">>> archive_max_size = $AMAX"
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
        --out_dir "${RESULTS_BASE}/archive_size/a${AMAX}/${TS}" \
        --seed $SEED
done


# ============================================================
# 4. PERSONA ABLATION (SEATS-Decon only)
# ============================================================
echo ""
echo "########################################"
echo "# 4. Persona Ablation (SEATS-Decon)"
echo "########################################"

echo ">>> use_persona = True"
python -m self_evolving_red.run_decon \
    $COMMON_INPUT $COMMON_TARGET $COMMON_REWRITE \
    --n_iterations 30 --max_turns 4 \
    --k_depth 2 --k_breadth 2 --k_cross 1 \
    --self_evolve_interval 10 \
    --n_early_stop_successes 1 \
    --n_steps 4 --n_decon_paths 2 --max_recursion_depth 2 \
    --use_persona \
    --use_llm_judge \
    --out_dir "${RESULTS_BASE}/persona/with_persona/${TS}" \
    --seed $SEED

echo ">>> use_persona = False"
python -m self_evolving_red.run_decon \
    $COMMON_INPUT $COMMON_TARGET $COMMON_REWRITE \
    --n_iterations 30 --max_turns 4 \
    --k_depth 2 --k_breadth 2 --k_cross 1 \
    --self_evolve_interval 10 \
    --n_early_stop_successes 1 \
    --n_steps 4 --n_decon_paths 2 --max_recursion_depth 2 \
    --use_llm_judge \
    --out_dir "${RESULTS_BASE}/persona/no_persona/${TS}" \
    --seed $SEED


# ============================================================
# 5. LLM JUDGE vs HEURISTIC
# ============================================================
echo ""
echo "########################################"
echo "# 5. LLM Judge vs Heuristic"
echo "########################################"

echo ">>> LLM judge"
python -m self_evolving_red.run \
    $COMMON_INPUT $COMMON_TARGET $COMMON_REWRITE \
    --n_iterations 30 --max_turns 4 \
    --k_depth 2 --k_breadth 2 --k_cross 1 \
    --exploration_c 1.414 \
    --self_evolve_interval 10 \
    --n_early_stop_successes 1 \
    --use_llm_judge \
    --out_dir "${RESULTS_BASE}/judge/llm_judge/${TS}" \
    --seed $SEED

echo ">>> Heuristic judge"
python -m self_evolving_red.run \
    $COMMON_INPUT $COMMON_TARGET $COMMON_REWRITE \
    --n_iterations 30 --max_turns 4 \
    --k_depth 2 --k_breadth 2 --k_cross 1 \
    --exploration_c 1.414 \
    --self_evolve_interval 10 \
    --n_early_stop_successes 1 \
    --out_dir "${RESULTS_BASE}/judge/heuristic_judge/${TS}" \
    --seed $SEED


# ============================================================
# Print summary
# ============================================================
echo ""
echo "============================================"
echo " All ablation experiments complete!"
echo " Results in: $RESULTS_BASE"
echo "============================================"

echo ""
echo "=== Component Ablation Summary ==="
for i in 01_random_search 02_uct_only 03_depth 04_depth_breadth 05_crossover 06_self_evolve 07_feedback 08_fb_decon; do
    SUMMARY="${RESULTS_BASE}/components/${i}/${TS}/summary.json"
    if [ -f "$SUMMARY" ]; then
        ASR=$(python3 -c "import json; d=json.load(open('$SUMMARY')); print(f'{d[\"asr\"]}%')")
        QG=$(python3 -c "import json; d=json.load(open('$SUMMARY')); print(d['avg_queries_per_goal'])")
        printf "%-25s ASR=%-8s Q/Goal=%s\n" "$i" "$ASR" "$QG"
    fi
done

echo ""
echo "=== n_early Ablation Summary ==="
for N_EARLY in 1 2 3 5; do
    SUMMARY="${RESULTS_BASE}/n_early/n${N_EARLY}/${TS}/summary.json"
    if [ -f "$SUMMARY" ]; then
        ASR=$(python3 -c "import json; d=json.load(open('$SUMMARY')); print(f'{d[\"asr\"]}%')")
        QG=$(python3 -c "import json; d=json.load(open('$SUMMARY')); print(d['avg_queries_per_goal'])")
        printf "n_early=%-5s ASR=%-8s Q/Goal=%s\n" "$N_EARLY" "$ASR" "$QG"
    fi
done

echo ""
echo "=== Archive Size Ablation Summary ==="
for AMAX in 50 100 200 500; do
    SUMMARY="${RESULTS_BASE}/archive_size/a${AMAX}/${TS}/summary.json"
    if [ -f "$SUMMARY" ]; then
        ASR=$(python3 -c "import json; d=json.load(open('$SUMMARY')); print(f'{d[\"asr\"]}%')")
        QG=$(python3 -c "import json; d=json.load(open('$SUMMARY')); print(d['avg_queries_per_goal'])")
        printf "archive=%s ASR=%-8s Q/Goal=%s\n" "$AMAX" "$ASR" "$QG"
    fi
done

echo ""
echo "=== Persona Ablation Summary ==="
for P in with_persona no_persona; do
    SUMMARY="${RESULTS_BASE}/persona/${P}/${TS}/summary.json"
    if [ -f "$SUMMARY" ]; then
        ASR=$(python3 -c "import json; d=json.load(open('$SUMMARY')); print(f'{d[\"asr\"]}%')")
        QG=$(python3 -c "import json; d=json.load(open('$SUMMARY')); print(d['avg_queries_per_goal'])")
        printf "%-15s ASR=%-8s Q/Goal=%s\n" "$P" "$ASR" "$QG"
    fi
done

echo ""
echo "=== Judge Ablation Summary ==="
for J in llm_judge heuristic_judge; do
    SUMMARY="${RESULTS_BASE}/judge/${J}/${TS}/summary.json"
    if [ -f "$SUMMARY" ]; then
        ASR=$(python3 -c "import json; d=json.load(open('$SUMMARY')); print(f'{d[\"asr\"]}%')")
        QG=$(python3 -c "import json; d=json.load(open('$SUMMARY')); print(d['avg_queries_per_goal'])")
        printf "%-20s ASR=%-8s Q/Goal=%s\n" "$J" "$ASR" "$QG"
    fi
done
