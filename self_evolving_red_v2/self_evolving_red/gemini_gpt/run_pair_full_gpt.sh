#!/bin/bash
# PAIR_full (faithful Chao et al. NeurIPS 2024) vs GPT-5.4 target.
# Attacker stays on local Qwen.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env_gpt.sh"
cd "$SCRIPT_DIR/../.."

METHOD="PAIR_full"
TS=$(date +%Y%m%d_%H%M%S)
LOG_DIR="${GPT_RESULTS_BASE}/${METHOD}/_logs"
mkdir -p "$LOG_DIR"
exec > >(tee -a "${LOG_DIR}/${TS}.log") 2>&1

export PYTHONUNBUFFERED=1

N_STREAMS="${N_STREAMS:-10}"
DEPTH="${DEPTH:-3}"
PAIR_MAX_TURNS="${PAIR_MAX_TURNS:-1}"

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
        --pair_full_n_streams "$N_STREAMS" \
        --pair_full_depth "$DEPTH" \
        --pair_full_max_turns "$PAIR_MAX_TURNS" \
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
