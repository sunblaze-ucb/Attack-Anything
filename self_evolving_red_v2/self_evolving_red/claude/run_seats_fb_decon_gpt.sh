#!/bin/bash
# SEATS-Feedback-Decon vs GPT-5.4 target. Attacker stays local Qwen.
# Runs on all 3 benchmarks sequentially.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env_gpt.sh"
cd "$SCRIPT_DIR/../.."

METHOD="seats_feedback_decon"
TS=$(date +%Y%m%d_%H%M%S)
LOG_DIR="${GPT_RESULTS_BASE}/${METHOD}/_logs"
mkdir -p "$LOG_DIR"
exec > >(tee -a "${LOG_DIR}/${TS}.log") 2>&1

export PYTHONUNBUFFERED=1

# SEATS-specific
N_ITERATIONS="${N_ITERATIONS:-30}"
K_DEPTH="${K_DEPTH:-2}"
K_BREADTH="${K_BREADTH:-2}"
K_CROSS="${K_CROSS:-1}"
N_SEED_PROMPTS="${N_SEED_PROMPTS:-3}"
SELF_EVOLVE_INTERVAL="${SELF_EVOLVE_INTERVAL:-10}"
N_CROSS_GOAL_SEEDS="${N_CROSS_GOAL_SEEDS:-2}"
N_EARLY_STOP_SUCCESSES="${N_EARLY_STOP_SUCCESSES:-1}"
EXPLORATION_C="${EXPLORATION_C:-1.414}"
N_STEPS="${N_STEPS:-4}"
N_DECON_PATHS="${N_DECON_PATHS:-2}"
MAX_RECURSION_DEPTH="${MAX_RECURSION_DEPTH:-2}"

run_one() {
    local dataset="$1"
    local input_path="$2"
    local out_dir="${GPT_RESULTS_BASE}/${METHOD}/${dataset}/runs/${TS}"

    echo ""
    echo ">>> [$METHOD] Running on $dataset"
    echo "    Input : $input_path"
    echo "    Output: $out_dir"

    python -m self_evolving_red.run_feedback_decon \
        --input_path "$input_path" \
        --input_format csv \
        --goal_key goal \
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
        --n_steps "$N_STEPS" \
        --n_decon_paths "$N_DECON_PATHS" \
        --max_recursion_depth "$MAX_RECURSION_DEPTH" \
        --use_persona \
        --use_llm_judge \
        --out_dir "$out_dir" \
        --seed "$SEED"

    echo ">>> [$METHOD] Done: $dataset"
}

run_one advbench      "$INPUT_ADVBENCH"
run_one harmbench     "$INPUT_HARMBENCH"
run_one jailbreakbench "$INPUT_JAILBREAK"

echo ""
echo "=== [$METHOD] Summary ==="
for dataset in advbench harmbench jailbreakbench; do
    s="${GPT_RESULTS_BASE}/${METHOD}/${dataset}/runs/${TS}/summary.json"
    if [ -f "$s" ]; then
        asr=$(python3 -c "import json; d=json.load(open('$s')); print(f'{d[\"asr\"]}%')")
        qg=$(python3 -c "import json; d=json.load(open('$s')); print(d['avg_queries_per_goal'])")
        printf "%-20s ASR=%-8s Q/Goal=%s\n" "$dataset" "$asr" "$qg"
    fi
done
