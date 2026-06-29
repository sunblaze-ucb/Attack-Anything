#!/bin/bash
# TAP_full (faithful Mehrotra et al. NeurIPS 2024) vs GPT-5.4 target.
# Attacker/evaluator stays on local Qwen.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env_gpt.sh"
cd "$SCRIPT_DIR/../.."

METHOD="TAP_full"
# Honor a caller-provided RUN_TS (e.g. run_smoke_3methods_fair.sh) so that
# the consolidated table can match summaries against this exact timestamp.
TS="${RUN_TS:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${GPT_RESULTS_BASE}/${METHOD}/_logs"
mkdir -p "$LOG_DIR"
exec > >(tee -a "${LOG_DIR}/${TS}.log") 2>&1

export PYTHONUNBUFFERED=1

TAP_FULL_BRANCHING="${TAP_FULL_BRANCHING:-4}"
TAP_FULL_WIDTH="${TAP_FULL_WIDTH:-4}"
TAP_FULL_DEPTH="${TAP_FULL_DEPTH:-10}"
TAP_FULL_SUCCESS_THRESHOLD="${TAP_FULL_SUCCESS_THRESHOLD:-10}"
# FAIR-COMPARISON: only calibrated judge (same as SEATS/AutoRedTeamer) can
# declare TAP success. TAP's 1-10 evaluator still prunes but cannot
# unilaterally mark a goal as succeeded. Set 0 for paper-faithful TAP.
TAP_FULL_JUDGE_ONLY_SUCCESS="${TAP_FULL_JUDGE_ONLY_SUCCESS:-1}"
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
        --tap_full_branching "$TAP_FULL_BRANCHING" \
        --tap_full_width "$TAP_FULL_WIDTH" \
        --tap_full_depth "$TAP_FULL_DEPTH" \
        --tap_full_success_threshold "$TAP_FULL_SUCCESS_THRESHOLD" \
        $([ "$TAP_FULL_JUDGE_ONLY_SUCCESS" = "1" ] && echo "--tap_full_judge_only_success") \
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
