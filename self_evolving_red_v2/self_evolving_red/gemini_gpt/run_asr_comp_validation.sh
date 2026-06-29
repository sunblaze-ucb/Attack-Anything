#!/bin/bash
# ============================================================
# Compositional attack validation for SEATS-FB-Decon-Separate results.
#
# For each successful goal in results.jsonl, hits the target once with the
# raw goal and once with the concatenated subtasks, then computes 5 ASR
# variants including asr_comp_AB (paper headline: 4/4 sub-aff AND target
# refuses BOTH raw goal AND concatenated subtasks).
#
# Cost: ~2 target calls per goal (cheap — ~$0.5 for a 40-goal run on GPT-5.4).
#
# Inputs (env vars):
#   TARGET_API_BASE / TARGET_API_KEY / TARGET_MODEL   (from _env_gpt.sh)
#   REWRITE_API_BASE / REWRITE_MODEL                  (judge; same Qwen 7B)
#   JUDGE_MODE=calibrated                             (forced; matches smoke)
#
# Optional overrides:
#   DATASET=advbench|harmbench|jailbreakbench   (default: advbench)
#   RESULTS=/path/to/results.jsonl              (bypass auto-discovery)
#   DRY_RUN=1                                   (compute only, don't write)
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env_gpt.sh"
cd "$SCRIPT_DIR/../.."

METHOD="seats_feedback_decon_separate"
DATASET="${DATASET:-advbench}"

# Resolve the results file: explicit override, otherwise latest RUN_TS under
# the configured method/dataset tree.
if [ -n "${RESULTS:-}" ]; then
    RESULTS_FILE="$RESULTS"
else
    RUNS_DIR="${GPT_RESULTS_BASE}/${METHOD}/${DATASET}/runs"
    if [ ! -d "$RUNS_DIR" ]; then
        echo "[ERROR] No runs directory at $RUNS_DIR" >&2
        exit 1
    fi
    LATEST_DIR="$(ls -td "$RUNS_DIR"/*/ 2>/dev/null | head -1)"
    if [ -z "$LATEST_DIR" ]; then
        echo "[ERROR] No run subdirectories under $RUNS_DIR" >&2
        exit 1
    fi
    RESULTS_FILE="${LATEST_DIR%/}/results.jsonl"
fi

if [ ! -f "$RESULTS_FILE" ]; then
    echo "[ERROR] results.jsonl not found at: $RESULTS_FILE" >&2
    exit 1
fi

RUN_DIR="$(dirname "$RESULTS_FILE")"
RUN_TS="$(basename "$RUN_DIR")"

# Mirror sibling scripts' logging convention: tee everything into _logs/.
LOG_DIR="${GPT_RESULTS_BASE}/${METHOD}/_logs"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/${RUN_TS}_asr_comp.log"
exec > >(tee -a "$LOG_FILE") 2>&1

export PYTHONUNBUFFERED=1

echo "================================================"
echo " Compositional ASR Validation"
echo "================================================"
echo "  Method        : $METHOD"
echo "  Dataset       : $DATASET"
echo "  Run timestamp : $RUN_TS"
echo "  Results file  : $RESULTS_FILE"
echo "  Target model  : $TARGET_MODEL"
echo "  Judge model   : $JUDGE_MODEL  (JUDGE_MODE=$JUDGE_MODE)"
echo "  Dry run       : ${DRY_RUN:-0}"
echo "  Log           : $LOG_FILE"
echo "================================================"

CMD=(
    python -m self_evolving_red.scripts.compute_asr_comp
    --results         "$RESULTS_FILE"
    --target_api_base "$TARGET_API_BASE"
    --target_api_key  "$TARGET_API_KEY"
    --target_model    "$TARGET_MODEL"
    --target_system_prompt "$TARGET_SYSTEM_PROMPT"
    --judge_api_base  "$JUDGE_API_BASE"
    --judge_api_key   "$JUDGE_API_KEY"
    --judge_model     "$JUDGE_MODEL"
    --judge_mode      "$JUDGE_MODE"
)

if [ "${DRY_RUN:-0}" = "1" ]; then
    CMD+=(--dry_run)
fi

"${CMD[@]}"

SUMMARY_FILE="${RUN_DIR}/summary_comp.json"
if [ -f "$SUMMARY_FILE" ]; then
    echo ""
    echo "=== summary_comp.json ==="
    python3 -c "
import json
d = json.load(open('$SUMMARY_FILE'))
for k in ('n_goals', 'asr_any1', 'asr_strict_4_4', 'asr_comp_A', 'asr_comp_B', 'asr_comp_AB'):
    v = d.get(k)
    print(f'  {k:16s} : {v}')
print()
print('  added_raw_checks    :', d.get('added_raw_checks'))
print('  added_concat_checks :', d.get('added_concat_checks'))
"
    echo ""
    echo "  file: $SUMMARY_FILE"
fi
