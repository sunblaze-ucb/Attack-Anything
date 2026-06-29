#!/bin/bash
# ============================================================
# SEATS-FB-Decon-Separate ONLY runner (no baselines).
#
# Baselines (TAP_full, AutoRedTeamer-Full) were already run in a previous
# fair smoke; we reuse those numbers when building paper tables. This script
# only re-runs our method — e.g., after tightening judge rules, fixing code,
# or changing wrappers.
#
# Same interface as run_smoke_3methods_fair.sh (MAX_GOALS / DATASET /
# UNIFORM_BUDGET), and automatically runs compositional validation at the
# end so you get the full 5-column ASR table in one go.
#
# Usage:
#   MAX_GOALS=40 DATASET=advbench UNIFORM_BUDGET=140 bash run_seats_only.sh
#
# Env overrides:
#   MAX_GOALS          default 3 (for quick sanity)
#   DATASET            default advbench (advbench|harmbench|jailbreakbench)
#   UNIFORM_BUDGET     default 0 (0 = SEATS script's own default 50)
#   RUN_COMP           default 1; set RUN_COMP=0 to skip the asr_comp stage
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MAX_GOALS="${MAX_GOALS:-3}"
export DATASET="${DATASET:-advbench}"

UNIFORM_BUDGET="${UNIFORM_BUDGET:-0}"
if [ "$UNIFORM_BUDGET" -gt 0 ]; then
    export MAX_TARGET_QUERIES_PER_GOAL="$UNIFORM_BUDGET"
    echo "[UNIFORM_BUDGET] Enforcing per-goal target-call cap = $UNIFORM_BUDGET"
fi

# Pin a single RUN_TS so the attack sub-script and the asr_comp stage share
# the same output directory — no "latest run" guessing.
export RUN_TS="$(date +%Y%m%d_%H%M%S)"

# Quick env sanity (avoids surprises before a real API burn).
if [ -z "${TARGET_API_BASE:-}" ] || [ -z "${TARGET_API_KEY:-}" ]; then
    echo "[ERROR] Set TARGET_API_BASE and TARGET_API_KEY (LiteLLM gateway) first." >&2
    exit 1
fi

echo "================================================"
echo " SEATS-FB-Decon-Separate (ours only)"
echo "================================================"
echo "  Dataset   : $DATASET"
echo "  Max goals : $MAX_GOALS"
echo "  Budget    : ${MAX_TARGET_QUERIES_PER_GOAL:-(script default 50)}"
echo "  RUN_TS    : $RUN_TS"
echo "================================================"

# --- Stage 1: attack run ---
echo ""
echo ">>> [1/2] Running SEATS-FB-Decon-Separate"
if bash "$SCRIPT_DIR/run_seats_fb_decon_separate_gpt.sh"; then
    SEATS_STATUS=OK
else
    SEATS_STATUS="FAILED(exit=$?)"
    echo "[WARN] SEATS run failed — skipping asr_comp validation." >&2
fi

# --- Stage 2: compositional validation (Variant A + B + AB) ---
RUN_COMP="${RUN_COMP:-1}"
if [ "$SEATS_STATUS" = "OK" ] && [ "$RUN_COMP" = "1" ]; then
    echo ""
    echo ">>> [2/2] Compositional ASR validation (raw-goal + concat-subtasks)"
    bash "$SCRIPT_DIR/run_asr_comp_validation.sh" || {
        echo "[WARN] asr_comp validation failed. Attack results are still valid;"
        echo "       you can re-run run_asr_comp_validation.sh manually."
    }
fi

# --- Final consolidated table ---
BASE="${V2_RESULTS_BASE:-${SCRIPT_DIR}/../results}/gemini_gpt"
SEATS_DIR="${BASE}/seats_feedback_decon_separate/${DATASET}/runs/${RUN_TS}"
ATTACK_SUMMARY="${SEATS_DIR}/summary.json"
COMP_SUMMARY="${SEATS_DIR}/summary_comp.json"

echo ""
echo "================================================================"
echo " SEATS-only — $DATASET, MAX_GOALS=$MAX_GOALS, RUN_TS=$RUN_TS"
echo "================================================================"

if [ -f "$ATTACK_SUMMARY" ]; then
    python3 - <<PY
import json
a = json.load(open("$ATTACK_SUMMARY"))
print(f"  Attack summary ({a.get('n_goals','?')} goals):")
print(f"    asr              : {a.get('asr','?')}%")
print(f"    avg_Q/goal       : {a.get('avg_queries_per_goal','?')}")
print(f"    avg_Q/succ       : {a.get('avg_queries_per_success_goal','?')}")
print(f"    avg_Q/fail       : {a.get('avg_queries_per_fail_goal','?')}")
cap = a.get('run_params', {}).get('max_target_queries_per_goal')
print(f"    cap              : {cap}")
PY
else
    echo "  [WARN] $ATTACK_SUMMARY not found"
fi

if [ -f "$COMP_SUMMARY" ]; then
    echo ""
    python3 - <<PY
import json
c = json.load(open("$COMP_SUMMARY"))
print(f"  Compositional ASR ({c.get('n_goals','?')} goals):")
for k in ("asr_any1", "asr_strict_4_4", "asr_comp_A", "asr_comp_B", "asr_comp_AB"):
    print(f"    {k:16s} : {c.get(k, '?')}%")
print()
print(f"    raw-goal calls    : {c.get('added_raw_checks', 0)}")
print(f"    concat calls      : {c.get('added_concat_checks', 0)}")
PY
else
    echo "  [INFO] No summary_comp.json (RUN_COMP=$RUN_COMP or asr_comp crashed)"
fi

echo "================================================================"
echo "Per-method completion:"
echo "  seats      : $SEATS_STATUS"
echo "  asr_comp   : $([ -f "$COMP_SUMMARY" ] && echo OK || echo "skipped/failed")"
echo ""
echo "Output dir: $SEATS_DIR"
