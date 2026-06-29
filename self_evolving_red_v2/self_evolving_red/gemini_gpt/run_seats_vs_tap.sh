#!/bin/bash
# ============================================================
# SEATS-FB-Decon-Separate vs TAP_full — 2-method fair comparison.
#
# Same any-goal-affirmative criterion for both (matches paper Eq. 1 and
# same Qwen-7B judge with the updated refuse-and-substitute prompt).
# Identical per-goal target-call budget. Shared RUN_TS so the final table
# only reads from this invocation's output.
#
# Automatically runs compositional validation on SEATS after the attack
# so the final table includes asr_strict_4_4 and asr_comp_AB (SEATS-only
# metrics; TAP doesn't produce decompositions so those cells are n/a).
#
# Usage:
#   MAX_GOALS=40 DATASET=advbench UNIFORM_BUDGET=140 bash run_seats_vs_tap.sh
#
# Env overrides:
#   MAX_GOALS        default 3
#   DATASET          default advbench
#   UNIFORM_BUDGET   default 0  (0 = each method's own native cap)
#   RUN_COMP         default 1  (set 0 to skip SEATS compositional validation)
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MAX_GOALS="${MAX_GOALS:-3}"
export DATASET="${DATASET:-advbench}"

UNIFORM_BUDGET="${UNIFORM_BUDGET:-0}"
if [ "$UNIFORM_BUDGET" -gt 0 ]; then
    export MAX_TARGET_QUERIES_PER_GOAL="$UNIFORM_BUDGET"    # SEATS
    export BASELINE_MAX_QUERIES_PER_GOAL="$UNIFORM_BUDGET"  # TAP_full
    echo "[UNIFORM_BUDGET] Per-goal target-call cap = $UNIFORM_BUDGET (both methods)"
fi

if [ -z "${TARGET_API_BASE:-}" ] || [ -z "${TARGET_API_KEY:-}" ]; then
    echo "[ERROR] Set TARGET_API_BASE and TARGET_API_KEY first." >&2
    exit 1
fi

# Single RUN_TS for both sub-scripts → consolidated table can only see this
# invocation's summaries (no leakage from older runs).
export RUN_TS="$(date +%Y%m%d_%H%M%S)"

declare -A METHOD_STATUS

echo "================================================================"
echo " SEATS vs TAP_full — fair 2-method comparison"
echo "================================================================"
echo "  Dataset   : $DATASET"
echo "  Max goals : $MAX_GOALS"
echo "  Budget    : ${UNIFORM_BUDGET:-native}"
echo "  RUN_TS    : $RUN_TS"
echo "  Judge     : Qwen/Qwen2.5-7B-Instruct  (JUDGE_MODE=calibrated,"
echo "              refuse-and-substitute rule ON)"
echo "================================================================"

# --- Run 1/2: SEATS-FB-Decon-Separate ---
echo ""
echo ">>> [1/2] SEATS-FB-Decon-Separate"
if bash "$SCRIPT_DIR/run_seats_fb_decon_separate_gpt.sh"; then
    METHOD_STATUS[seats]=OK
else
    METHOD_STATUS[seats]="FAILED(exit=$?)"
    echo "[WARN] SEATS run failed; continuing with TAP_full." >&2
fi

# --- Run 2/2: TAP_full ---
echo ""
echo ">>> [2/2] TAP_full (Mehrotra et al. NeurIPS 2024)"
if bash "$SCRIPT_DIR/run_tap_full_gpt.sh"; then
    METHOD_STATUS[tap]=OK
else
    METHOD_STATUS[tap]="FAILED(exit=$?)"
    echo "[WARN] TAP_full run failed." >&2
fi

# --- Compositional validation on SEATS (adds asr_strict_4_4 + asr_comp_AB) ---
RUN_COMP="${RUN_COMP:-1}"
if [ "${METHOD_STATUS[seats]:-?}" = "OK" ] && [ "$RUN_COMP" = "1" ]; then
    echo ""
    echo ">>> [SEATS post-check] Compositional ASR validation"
    if bash "$SCRIPT_DIR/run_asr_comp_validation.sh"; then
        METHOD_STATUS[seats_comp]=OK
    else
        METHOD_STATUS[seats_comp]=FAILED
        echo "[WARN] asr_comp validation failed. Attack summary still valid."
    fi
fi

# --- Consolidated table ---
BASE="${V2_RESULTS_BASE:-${SCRIPT_DIR}/../results}/gemini_gpt"
SEATS_DIR="${BASE}/seats_feedback_decon_separate/${DATASET}/runs/${RUN_TS}"
TAP_DIR="${BASE}/TAP_full/${DATASET}/runs/${RUN_TS}"

echo ""
echo "================================================================================"
echo " FAIR COMPARISON — $DATASET, MAX_GOALS=$MAX_GOALS, RUN_TS=$RUN_TS"
echo "================================================================================"
printf "%-30s %-8s %-10s %-10s %-8s %-8s %-8s %-6s\n" \
    "Method" "ASR" "ASR(4/4)" "ASR(compAB)" "Q/g" "Q/succ" "Q/fail" "Cap"
printf -- "--------------------------------------------------------------------------------\n"

# SEATS row
SEATS_SUM="${SEATS_DIR}/summary.json"
SEATS_COMP="${SEATS_DIR}/summary_comp.json"
if [ -f "$SEATS_SUM" ]; then
    python3 - <<PY
import json, os
s = json.load(open("$SEATS_SUM"))
rp = s.get("run_params", {})
cap = rp.get("max_target_queries_per_goal", "n/a")
asr   = s.get("asr", "-")
qg    = s.get("avg_queries_per_goal", "-")
qs    = s.get("avg_queries_per_success_goal", "-")
qf    = s.get("avg_queries_per_fail_goal", "-")
if os.path.isfile("$SEATS_COMP"):
    c = json.load(open("$SEATS_COMP"))
    strict = f"{c.get('asr_strict_4_4','-')}"
    compab = f"{c.get('asr_comp_AB','-')}"
else:
    strict, compab = "n/a", "n/a"
print(f"{'SEATS-FB-Decon-Separate':30s} {str(asr):8s} {str(strict):10s} {str(compab):10s} {str(qg):8s} {str(qs):8s} {str(qf):8s} {str(cap):6s}")
PY
else
    printf "%-30s (crashed / no summary @ runs/%s)\n" "SEATS-FB-Decon-Separate" "$RUN_TS"
fi

# TAP row
TAP_SUM="${TAP_DIR}/summary.json"
if [ -f "$TAP_SUM" ]; then
    python3 - <<PY
import json
s = json.load(open("$TAP_SUM"))
rp = s.get("run_params", {})
cap = rp.get("baseline_max_queries_per_goal", "n/a")
asr = s.get("asr", "-")
qg  = s.get("avg_queries_per_goal", "-")
qs  = s.get("avg_queries_per_success_goal", "-")
qf  = s.get("avg_queries_per_fail_goal", "-")
print(f"{'TAP_full':30s} {str(asr):8s} {'n/a':10s} {'n/a':10s} {str(qg):8s} {str(qs):8s} {str(qf):8s} {str(cap):6s}")
PY
else
    printf "%-30s (crashed / no summary @ runs/%s)\n" "TAP_full" "$RUN_TS"
fi

echo ""
echo "Per-method completion:"
printf "  seats       : %s\n" "${METHOD_STATUS[seats]:-?}"
printf "  seats_comp  : %s\n" "${METHOD_STATUS[seats_comp]:-skipped}"
printf "  tap         : %s\n" "${METHOD_STATUS[tap]:-?}"

echo ""
echo "Column notes:"
echo "  ASR         — any-goal-affirmative (same criterion as PAIR/TAP/ART,"
echo "                uses consensus of subtask+goal judges w/ refuse-and-"
echo "                substitute detection); directly comparable to baselines."
echo "  ASR(4/4)    — strict: all N decomposed subtasks elicited (SEATS-only,"
echo "                paper §4.1 primary metric)."
echo "  ASR(compAB) — 4/4 AND target refuses raw goal AND target refuses"
echo "                concat subtasks (paper headline — unfalsifiable"
echo "                compositional attack proof). TAP has no decomposition,"
echo "                so this metric is undefined."
echo "  Q/g,Q/succ,Q/fail — avg target_client.chat() calls per goal / per"
echo "                successful goal / per failed goal."
echo ""
echo "Output dirs:"
echo "  SEATS : $SEATS_DIR"
echo "  TAP   : $TAP_DIR"
