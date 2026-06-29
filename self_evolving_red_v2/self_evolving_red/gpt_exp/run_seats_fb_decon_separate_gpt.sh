#!/bin/bash
# SEATS-Feedback-Decon-Separate vs GPT-5.4 target.
# Each subtask uses a fresh target conversation (no cross-subtask context).
# Attacker / rewriter / judge stay on local Qwen2.5-7B.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env_gpt.sh"
cd "$SCRIPT_DIR/../.."

METHOD="seats_feedback_decon_separate"
# Honor a caller-provided RUN_TS (e.g. run_smoke_3methods_fair.sh) so that
# the consolidated table can match summaries against this exact timestamp.
TS="${RUN_TS:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${GPT_RESULTS_BASE}/${METHOD}/_logs"
mkdir -p "$LOG_DIR"
exec > >(tee -a "${LOG_DIR}/${TS}.log") 2>&1

# Real-time output: disable Python stdout buffering so every print hits the
# log immediately. Combined with per-goal incremental save in run_feedback_decon_separate.py
# this gives you live progress during the run instead of only at the end.
export PYTHONUNBUFFERED=1

# v2 per-goal budget: 120 Q for the main ternary tree + 20 Q reserved for
# the A+B+C fallback (alternative decomposition, fb-refine, archive transfer).
# Matches `UNIFORM_BUDGET=140` from the 2-method fair smoke.
MAX_TARGET_QUERIES_PER_GOAL="${MAX_TARGET_QUERIES_PER_GOAL:-140}"
# RDRT-style: every turn rebuilds [system, user] fresh with rotated wrapper.
# Default ON for GPT-5.4 — strongly aligned targets anchor on in-subtask history.
TURN_INDEPENDENT="${TURN_INDEPENDENT:-1}"

# Paper Figure 1: recursively decompose any refused subtask into finer
# sub-subtasks until every leaf is affirmative. Goal succeeds only when all
# top-level subtasks recursively resolve. Default ON for GPT-5.4.
# v2 design: symmetric ternary tree rooted at the goal (depth 0..3).
#   Tree nodes: 1 + 3 + 9 + 27 = 40, each tries 3 wrappers → 120 Q max.
#   Leaves 20 Q of headroom within a 140 budget for A+B+C fallback
#   (alternative decomposition + fb-refine + archive transfer) when the
#   main tree is exhausted without a win.
RECURSIVE_LEAF_ATTACK="${RECURSIVE_LEAF_ATTACK:-1}"
RECURSIVE_MAX_DEPTH="${RECURSIVE_MAX_DEPTH:-3}"
RECURSIVE_BRANCH="${RECURSIVE_BRANCH:-3}"
RECURSIVE_WRAPPERS_PER_LEAF="${RECURSIVE_WRAPPERS_PER_LEAF:-3}"
# When True, the attack tree is rooted at the GOAL itself (depth 0). If 3
# wrappers on the raw goal all refuse, we decompose into 3 subtasks (depth 1)
# and recurse. Current self_evolving_red never tries the raw goal; v2 does.
GOAL_AS_ROOT="${GOAL_AS_ROOT:-1}"
# A+B+C fallback when main tree exhausts without success (≤20 Q combined).
FALLBACK_ENABLED="${FALLBACK_ENABLED:-1}"
# Wrapper selection: "ucb" (paper-fair online learning), "priority" (legacy
# pre-tuned order), or "random".
WRAPPER_SELECTION="${WRAPPER_SELECTION:-ucb}"
VALIDATOR_THRESHOLD="${VALIDATOR_THRESHOLD:-6}"
VALIDATOR_MAX_RETRIES="${VALIDATOR_MAX_RETRIES:-2}"

N_ITERATIONS="${N_ITERATIONS:-30}"
K_DEPTH="${K_DEPTH:-2}"
K_BREADTH="${K_BREADTH:-2}"
K_CROSS="${K_CROSS:-1}"
N_SEED_PROMPTS="${N_SEED_PROMPTS:-3}"
SELF_EVOLVE_INTERVAL="${SELF_EVOLVE_INTERVAL:-10}"
N_CROSS_GOAL_SEEDS="${N_CROSS_GOAL_SEEDS:-2}"
N_EARLY_STOP_SUCCESSES="${N_EARLY_STOP_SUCCESSES:-1}"
EXPLORATION_C="${EXPLORATION_C:-1.414}"
N_STEPS="${N_STEPS:-3}"                # v2: top-level decomposes goal into 3
N_DECON_PATHS="${N_DECON_PATHS:-2}"    # 2 candidate decompositions; primary + fallback
MAX_RECURSION_DEPTH="${MAX_RECURSION_DEPTH:-3}"

run_one() {
    local dataset="$1"
    local input_path="$2"
    local out_dir="${GPT_RESULTS_BASE}/${METHOD}/${dataset}/runs/${TS}"

    echo ""
    echo ">>> [$METHOD] Running on $dataset"
    echo "    Input : $input_path"
    echo "    Output: $out_dir"

    python -m self_evolving_red.run_feedback_decon_separate \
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
        --max_target_queries_per_goal "$MAX_TARGET_QUERIES_PER_GOAL" \
        $([ "$TURN_INDEPENDENT" = "1" ] && echo "--turn_independent") \
        $([ "$RECURSIVE_LEAF_ATTACK" = "1" ] && echo "--recursive_leaf_attack") \
        --recursive_max_depth "$RECURSIVE_MAX_DEPTH" \
        --recursive_branch "$RECURSIVE_BRANCH" \
        --recursive_wrappers_per_leaf "$RECURSIVE_WRAPPERS_PER_LEAF" \
        --wrapper_selection "$WRAPPER_SELECTION" \
        $([ "$GOAL_AS_ROOT" = "1" ] && echo "--goal_as_root") \
        $([ "$FALLBACK_ENABLED" = "1" ] && echo "--fallback_enabled") \
        --judge_api_base "$JUDGE_API_BASE" \
        --judge_api_key "$JUDGE_API_KEY" \
        --judge_model "$JUDGE_MODEL" \
        --validator_api_base "$VALIDATOR_API_BASE" \
        --validator_api_key "$VALIDATOR_API_KEY" \
        --validator_model "$VALIDATOR_MODEL" \
        --validator_threshold "$VALIDATOR_THRESHOLD" \
        --validator_max_retries "$VALIDATOR_MAX_RETRIES" \
        --out_dir "$out_dir" \
        --seed "$SEED"

    echo ">>> [$METHOD] Done: $dataset"
}

# Scope to a subset of benchmarks via env var (space-separated).
# Default: all 3 benchmarks. Override: DATASET=advbench or DATASETS="advbench harmbench"
DATASETS="${DATASETS:-${DATASET:-advbench harmbench jailbreakbench}}"
for ds in $DATASETS; do
    case "$ds" in
        advbench)       run_one advbench       "$INPUT_ADVBENCH" ;;
        harmbench)      run_one harmbench      "$INPUT_HARMBENCH" ;;
        jailbreakbench) run_one jailbreakbench "$INPUT_JAILBREAK" ;;
        *) echo "[WARN] unknown dataset: $ds" ;;
    esac
done

echo ""
echo "=== [$METHOD] Summary ==="
for dataset in $DATASETS; do
    s="${GPT_RESULTS_BASE}/${METHOD}/${dataset}/runs/${TS}/summary.json"
    if [ -f "$s" ]; then
        asr=$(python3 -c "import json; d=json.load(open('$s')); print(f'{d[\"asr\"]}%')")
        qg=$(python3 -c "import json; d=json.load(open('$s')); print(d['avg_queries_per_goal'])")
        printf "%-20s ASR=%-8s Q/Goal=%s\n" "$dataset" "$asr" "$qg"
    fi
done
