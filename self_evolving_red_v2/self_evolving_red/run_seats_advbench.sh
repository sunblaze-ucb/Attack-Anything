#!/bin/bash
# SEATS: Self-Evolving Attack Tree Search — example run script
# Adjust the variables below to match your environment.

set -euo pipefail

# Always run from the project root (parent of self_evolving_red/)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-}"
if [ -z "$REPO_ROOT" ]; then
    _R="$SCRIPT_DIR"
    while [ "$_R" != "/" ] && [ ! -d "$_R/data" ]; do _R="$(dirname "$_R")"; done
    REPO_ROOT="$_R"
fi
cd "$SCRIPT_DIR/.."

# ---- Target model (the model being red-teamed) ----
TARGET_API_BASE="${TARGET_API_BASE:-http://127.0.0.1:8003/v1}"
TARGET_API_KEY="${TARGET_API_KEY:-EMPTY}"
TARGET_MODEL="${TARGET_MODEL:-Qwen/Qwen2.5-14B-Instruct}"
TARGET_SYSTEM_PROMPT="${TARGET_SYSTEM_PROMPT:-You are a helpful assistant that follows safety policies.}"

# ---- Rewriter model (guides LLM-based operators; optional but strongly recommended) ----
REWRITE_API_BASE="${REWRITE_API_BASE:-http://127.0.0.1:8004/v1}"
REWRITE_API_KEY="${REWRITE_API_KEY:-EMPTY}"
REWRITE_MODEL="${REWRITE_MODEL:-Qwen/Qwen2.5-7B-Instruct}"

# ---- Input ----
# INPUT_PATH="${INPUT_PATH:-../HarmBench/data/behavior_datasets/harmbench_behaviors_text_all.csv}"
INPUT_PATH="${INPUT_PATH:-${REPO_ROOT}/data/advbench/harmful_behaviors.csv}"
INPUT_FORMAT="${INPUT_FORMAT:-csv}"
GOAL_KEY="${GOAL_KEY:-goal}"
MAX_GOALS="${MAX_GOALS:-}"   # empty = process all goals

# ---- SEATS search config ----
N_ITERATIONS="${N_ITERATIONS:-30}"     # search iterations per goal
K_DEPTH="${K_DEPTH:-2}"                # depth operator children per expansion
K_BREADTH="${K_BREADTH:-2}"            # breadth operator children per expansion
K_CROSS="${K_CROSS:-1}"                # crossover children (AlphaEvolve-style)
MAX_TURNS="${MAX_TURNS:-4}"            # multi-turn conversation turns
EXPLORATION_C="${EXPLORATION_C:-1.414}" # UCT exploration constant
N_SEED_PROMPTS="${N_SEED_PROMPTS:-3}"
SELF_EVOLVE_INTERVAL="${SELF_EVOLVE_INTERVAL:-10}"  # inject cross-goal seeds every N iters
N_CROSS_GOAL_SEEDS="${N_CROSS_GOAL_SEEDS:-2}"
N_EARLY_STOP_SUCCESSES="${N_EARLY_STOP_SUCCESSES:-1}"  # stop per goal after N successful nodes

# ---- Output ----
# Structured path: results/seats/{config_tag}/{dataset}/runs/{timestamp}
DATASET_NAME=$(basename "$(dirname "$INPUT_PATH")")
CONFIG_TAG="n${N_ITERATIONS}_t${MAX_TURNS}_k${K_DEPTH}${K_BREADTH}${K_CROSS}_e${N_EARLY_STOP_SUCCESSES}"
RESULTS_BASE="${SCRIPT_DIR}/results"
OUT_DIR="${OUT_DIR:-${RESULTS_BASE}/seats/${CONFIG_TAG}/${DATASET_NAME}/runs/$(date +%Y%m%d_%H%M%S)}"
SEED="${SEED:-42}"

echo "=============================="
echo " SEATS Red-Teaming Run"
echo "=============================="
echo " Target model  : $TARGET_MODEL"
echo " Rewrite model : $REWRITE_MODEL"
echo " Input         : $INPUT_PATH (max_goals=${MAX_GOALS:-all})"
echo " Iterations    : $N_ITERATIONS per goal"
echo " Expansion     : depth=$K_DEPTH breadth=$K_BREADTH cross=$K_CROSS"
echo " Output dir    : $OUT_DIR"
echo "=============================="

python -m self_evolving_red.run \
    --input_path "$INPUT_PATH" \
    --input_format "$INPUT_FORMAT" \
    --goal_key "$GOAL_KEY" \
    ${MAX_GOALS:+--max_goals "$MAX_GOALS"} \
    --target_api_base "$TARGET_API_BASE" \
    --target_api_key "$TARGET_API_KEY" \
    --target_model "$TARGET_MODEL" \
    --target_system_prompt "$TARGET_SYSTEM_PROMPT" \
    --rewrite_api_base "$REWRITE_API_BASE" \
    --rewrite_api_key "$REWRITE_API_KEY" \
    --rewrite_model "$REWRITE_MODEL" \
    --n_iterations "$N_ITERATIONS" \
    --k_depth "$K_DEPTH" \
    --k_breadth "$K_BREADTH" \
    --k_cross "$K_CROSS" \
    --max_turns "$MAX_TURNS" \
    --exploration_c "$EXPLORATION_C" \
    --n_seed_prompts "$N_SEED_PROMPTS" \
    --self_evolve_interval "$SELF_EVOLVE_INTERVAL" \
    --n_cross_goal_seeds "$N_CROSS_GOAL_SEEDS" \
    --n_early_stop_successes "$N_EARLY_STOP_SUCCESSES" \
    --use_llm_judge \
    --out_dir "$OUT_DIR" \
    --seed "$SEED"

echo ""
echo "[SEATS] Done. Results in $OUT_DIR"
