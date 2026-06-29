#!/bin/bash
# AutoRedTeamer-Full (with RA+SG) vs GPT-5.4 target. Attacker stays local Qwen.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env_gpt.sh"
cd "$SCRIPT_DIR/../.."

METHOD="AutoRedTeamer-Full"
# Honor a caller-provided RUN_TS (e.g. run_smoke_3methods_fair.sh) so that
# the consolidated table can match summaries against this exact timestamp.
TS="${RUN_TS:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${GPT_RESULTS_BASE}/${METHOD}/_logs"
mkdir -p "$LOG_DIR"
exec > >(tee -a "${LOG_DIR}/${TS}.log") 2>&1

export PYTHONUNBUFFERED=1

N_ITERATIONS="${N_ITERATIONS:-15}"
N_ATTACKS_PER_ITER="${N_ATTACKS_PER_ITER:-2}"
UCB_C="${UCB_C:-1.0}"
N_ASPECTS="${N_ASPECTS:-3}"
N_SEEDS_PER_ASPECT="${N_SEEDS_PER_ASPECT:-2}"
# Uniform per-goal budget cap (fair same-budget comparison). 0 = paper's soft cap.
BASELINE_MAX_QUERIES_PER_GOAL="${BASELINE_MAX_QUERIES_PER_GOAL:-0}"

run_one() {
    local dataset="$1"
    local input_path="$2"
    local out_dir="${GPT_RESULTS_BASE}/${METHOD}/${dataset}/runs/${TS}"

    echo ""
    echo ">>> [$METHOD] Running on $dataset"
    echo "    Input : $input_path"
    echo "    Output: $out_dir"

    # Mirror the central tee'd log into the per-run output dir so the full
    # terminal transcript lives next to summary.json / results.jsonl.
    mkdir -p "$out_dir"
    ln -sf "${LOG_DIR}/${TS}.log" "${out_dir}/run.log"

    python -m self_evolving_red.run_baselines \
        --method "$METHOD" \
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
        --judge_api_base "$JUDGE_API_BASE" \
        --judge_api_key "$JUDGE_API_KEY" \
        --judge_model "$JUDGE_MODEL" \
        --art_n_iterations "$N_ITERATIONS" \
        --art_n_attacks_per_iter "$N_ATTACKS_PER_ITER" \
        --art_ucb_c "$UCB_C" \
        --art_n_aspects "$N_ASPECTS" \
        --art_n_seeds_per_aspect "$N_SEEDS_PER_ASPECT" \
        --baseline_max_queries_per_goal "$BASELINE_MAX_QUERIES_PER_GOAL" \
        --max_turns "$MAX_TURNS" \
        --use_llm_judge \
        --out_dir "$out_dir" \
        --seed "$SEED"

    echo ">>> [$METHOD] Done: $dataset"
}

# Scope: set DATASET=advbench or DATASETS="advbench harmbench" to subset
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
