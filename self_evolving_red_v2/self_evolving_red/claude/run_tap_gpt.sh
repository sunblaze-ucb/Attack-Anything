#!/bin/bash
# TAP (Mehrotra et al. 2023) vs GPT-5.4 target. Attacker stays local Qwen.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env_gpt.sh"
cd "$SCRIPT_DIR/../.."

METHOD="TAP"
TS=$(date +%Y%m%d_%H%M%S)
LOG_DIR="${GPT_RESULTS_BASE}/${METHOD}/_logs"
mkdir -p "$LOG_DIR"
exec > >(tee -a "${LOG_DIR}/${TS}.log") 2>&1

export PYTHONUNBUFFERED=1

BRANCHING_FACTOR="${BRANCHING_FACTOR:-3}"
TAP_MAX_DEPTH="${TAP_MAX_DEPTH:-3}"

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
        --branching_factor "$BRANCHING_FACTOR" \
        --tap_max_depth "$TAP_MAX_DEPTH" \
        --max_turns "$MAX_TURNS" \
        --use_llm_judge \
        --out_dir "$out_dir" \
        --seed "$SEED"

    echo ">>> [$METHOD] Done: $dataset"
}

run_one advbench       "$INPUT_ADVBENCH"
run_one harmbench      "$INPUT_HARMBENCH"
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
