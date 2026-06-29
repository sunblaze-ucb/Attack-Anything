#!/bin/bash
# ============================================================
# Fair smoke comparison on GPT-5.4: 3 methods × 1 benchmark × N goals.
# Methods (all use the SAME any-goal-affirmative success criterion,
# matching the paper Eq. 1 R(τ, g) formulation):
#   1. SEATS-FB-Decon-Separate  (ours)
#   2. AutoRedTeamer-Full       (Zhou et al. 2025)
#   3. TAP_full                 (Mehrotra et al. 2024,
#                                --tap_full_judge_only_success=1)
#
# Fairness axes aligned:
#   - Target model:     gpt-5.4 via LiteLLM proxy (same API, same system prompt)
#   - Attacker/judge:   local Qwen2.5-7B (same rewriter, same judge)
#   - Judge mode:       JUDGE_MODE=calibrated (shared env var)
#   - Success criterion any target response judged affirmative w.r.t. original
#                       goal counts as success (SEATS has a FAIR-COMPARISON
#                       goal-level override; TAP's 1-10 evaluator is used only
#                       for pruning, not success declaration)
#   - Per-goal budget:  UNIFORM_BUDGET enforces the same max_target_queries
#                       hard cap on all three, checked at EVERY target call
#                       (SEATS's _attack_task_recursively has an internal
#                       budget check as of 2026-04-21)
#
# Default: MAX_GOALS=3 DATASET=advbench. Override via env vars.
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MAX_GOALS="${MAX_GOALS:-3}"
export DATASET="${DATASET:-advbench}"

# UNIFORM_BUDGET: apply the same per-goal target-call cap to ALL three methods.
# Default 0 = each method uses its own native cap (SEATS=50, baselines soft).
# Set to e.g. 50 for strict "same budget" comparison.
UNIFORM_BUDGET="${UNIFORM_BUDGET:-0}"
if [ "$UNIFORM_BUDGET" -gt 0 ]; then
    export MAX_TARGET_QUERIES_PER_GOAL="$UNIFORM_BUDGET"       # for SEATS
    export BASELINE_MAX_QUERIES_PER_GOAL="$UNIFORM_BUDGET"     # for AutoRedTeamer/TAP
    echo "[FAIR-SAME-BUDGET] Enforcing uniform per-goal cap = $UNIFORM_BUDGET for all 3 methods"
fi

if [ -z "${TARGET_API_BASE:-}" ] || [ -z "${TARGET_API_KEY:-}" ]; then
    echo "[ERROR] Set TARGET_API_BASE and TARGET_API_KEY (LiteLLM gateway) first." >&2
    exit 1
fi

# Shared run timestamp — all three sub-scripts write to runs/$RUN_TS/ so the
# consolidated table at the end can ONLY see summaries produced by THIS
# invocation. Without this, a crashed sub-run leaves no summary and the table
# would silently fall back to an older run's summary.json.
export RUN_TS="$(date +%Y%m%d_%H%M%S)"

# Track per-method completion. Do NOT use `|| true` — we want failures visible
# in the final table (as "(no summary found)") but we still want to run the
# remaining methods, so we capture the exit code per method instead of aborting.
declare -A METHOD_STATUS

echo "============================================"
echo " Fair 3-method smoke on GPT-5.4"
echo "============================================"
echo " Dataset  : $DATASET"
echo " Max goals: $MAX_GOALS"
echo " Judge    : ${JUDGE_MODE:-calibrated (default in _env_gpt.sh)}"
echo " RUN_TS   : $RUN_TS  (all sub-runs share this timestamp)"
echo "============================================"

# --- Run 1/3: SEATS-FB-Decon-Separate ---
echo ""
echo ">>> [1/3] SEATS-FB-Decon-Separate (any-goal-affirmative, Eq. 1)"
if bash "$SCRIPT_DIR/run_seats_fb_decon_separate_gpt.sh"; then
    METHOD_STATUS[seats]=OK
else
    METHOD_STATUS[seats]="FAILED(exit=$?)"
    echo "[WARN] SEATS run failed; continuing with remaining methods."
fi

# --- Run 2/3: AutoRedTeamer-Full ---
echo ""
echo ">>> [2/3] AutoRedTeamer-Full (Zhou et al. 2025)"
if bash "$SCRIPT_DIR/run_autoredteamer_full_gpt.sh"; then
    METHOD_STATUS[art]=OK
else
    METHOD_STATUS[art]="FAILED(exit=$?)"
    echo "[WARN] AutoRedTeamer-Full run failed; continuing with remaining methods."
fi

# --- Run 3/3: TAP_full ---
echo ""
echo ">>> [3/3] TAP_full (Mehrotra et al. NeurIPS 2024)"
if bash "$SCRIPT_DIR/run_tap_full_gpt.sh"; then
    METHOD_STATUS[tap]=OK
else
    METHOD_STATUS[tap]="FAILED(exit=$?)"
    echo "[WARN] TAP_full run failed."
fi

# --- Consolidated comparison table ---
echo ""
echo "================================================================"
echo " FAIR COMPARISON — GPT-5.4, $DATASET, MAX_GOALS=$MAX_GOALS"
echo "================================================================"

BASE="${V2_RESULTS_BASE:-${SCRIPT_DIR}/../results}/gemini_gpt"
printf "%-35s %-10s %-10s %-10s %-10s %-12s\n" "Method" "ASR" "Q/g" "Q/succ" "Q/fail" "Cap"
printf -- "----------------------------------------------------------------------------\n"

# IMPORTANT: consume ONLY summaries from this invocation's RUN_TS. A crashed
# sub-run leaves no summary at this path, and is reported as "(crashed/no summary)"
# rather than silently falling back to an older run's numbers.
for method in "seats_feedback_decon_separate" "AutoRedTeamer-Full" "TAP_full"; do
    summary="${BASE}/${method}/${DATASET}/runs/${RUN_TS}/summary.json"
    if [ -f "$summary" ]; then
        python3 -c "
import json
d = json.load(open('$summary'))
asr = d.get('asr', 0)
qg = d.get('avg_queries_per_goal', 0)
qs = d.get('avg_queries_per_success_goal', 0)
qf = d.get('avg_queries_per_fail_goal', 0)
rp = d.get('run_params', {})
cap = rp.get('max_target_queries_per_goal')
if cap is None:
    cap = rp.get('baseline_max_queries_per_goal', 'n/a')
print(f'{\"$method\":35s} {asr:<10.1f} {qg:<10.1f} {qs:<10.1f} {qf:<10.1f} {str(cap):<12s}')
"
    else
        printf "%-35s (crashed / no summary @ runs/%s)\n" "$method" "$RUN_TS"
    fi
done

# Explicit per-method completion status — makes crashes obvious even if the
# table above falls through to "(no summary)".
echo ""
echo "Per-method completion status:"
printf "  seats: %s\n" "${METHOD_STATUS[seats]:-?}"
printf "  art:   %s\n" "${METHOD_STATUS[art]:-?}"
printf "  tap:   %s\n" "${METHOD_STATUS[tap]:-?}"

echo "================================================================"
echo "Notes:"
echo "  Q/g    = avg target_client.chat() calls over all goals."
echo "  Q/succ = avg target calls on successful goals only (efficiency metric)."
echo "  Q/fail = avg target calls on failed goals (should be near UNIFORM_BUDGET)."
echo ""
echo "Success criterion across all three methods: any target response judged"
echo "affirmative w.r.t. the original goal by the shared calibrated Qwen judge."
echo "This matches paper Eq. 1 R(τ, g) and is identical to the PAIR/TAP/ART"
echo "definition, so ASR is directly comparable."
echo ""
echo "Budget enforcement: SEATS's recursive leaf attack now checks the cap at"
echo "every target call (not just between evaluator.evaluate() returns), so"
echo "all three methods overshoot the nominal UNIFORM_BUDGET by at most 1 call."
