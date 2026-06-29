#!/bin/bash
# ============================================================
# TAP_full ONLY runner (baseline — Mehrotra et al. NeurIPS 2024).
#
# Mirrors run_seats_only.sh interface so the same env vars switch between
# SEATS and the TAP baseline.
#
#   MAX_GOALS=100 DATASET=jailbreakbench UNIFORM_BUDGET=140 bash run_tap_only.sh
#
# Env overrides:
#   MAX_GOALS         default 3 (quick sanity)
#   DATASET           default advbench   (advbench|harmbench|jailbreakbench)
#   UNIFORM_BUDGET    default 0          (0 → TAP's own paper-default soft cap)
#   START_IDX         default 0          (0-indexed; skip first START_IDX goals.
#                                         Useful for resuming / chunking:
#                                         after testing goals 0..2 already, run
#                                         the next 7 with START_IDX=3 MAX_GOALS=7.
#                                         Slice-CSV is generated under
#                                         $GPT_RESULTS_BASE/_slices/ so the
#                                         original dataset files are untouched.)
#   RUN_COMP          default 0          (TAP doesn't decompose, so
#                                         compositional ASR is not meaningful;
#                                         set RUN_COMP=1 to run it anyway for
#                                         an apples-to-apples comp table)
# TAP structural overrides (default = paper values from Mehrotra et al.):
#   TAP_FULL_BRANCHING               default 4
#   TAP_FULL_WIDTH                   default 4
#   TAP_FULL_DEPTH                   default 10
#   TAP_FULL_SUCCESS_THRESHOLD       default 10
#   TAP_FULL_JUDGE_ONLY_SUCCESS      default 1 (fair-comparison: only calibrated
#                                               judge can declare success)
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MAX_GOALS="${MAX_GOALS:-3}"
export DATASET="${DATASET:-advbench}"
START_IDX="${START_IDX:-0}"

# ---- Optional slice-by-index support ------------------------------------
# When START_IDX > 0, build a temporary CSV containing only the requested
# goal range and point the downstream TAP run at it. This lets the caller
# resume/chunk a benchmark without re-running already-tested goals (and
# without paying for those target calls again).
#
# Goal range covered: original-index [ START_IDX, START_IDX + MAX_GOALS ).
# i.e. exactly MAX_GOALS goals starting at 0-indexed position START_IDX.
#
# Caveat: goal_idx recorded in the resulting results.jsonl is 0-based within
# the slice (not within the original file). If you later merge multiple
# slices, remap indices using the slice offsets you used here.
if [ "$START_IDX" -gt 0 ]; then
    # Load INPUT_* and GPT_RESULTS_BASE (suppress the banner echo).
    source "$SCRIPT_DIR/_env_gpt.sh" >/dev/null 2>&1

    case "$DATASET" in
        advbench)       ORIG_INPUT="$INPUT_ADVBENCH" ;;
        harmbench)      ORIG_INPUT="$INPUT_HARMBENCH" ;;
        jailbreakbench) ORIG_INPUT="$INPUT_JAILBREAK" ;;
        *)              echo "[ERROR] Unknown DATASET=$DATASET" >&2; exit 1 ;;
    esac
    if [ ! -f "$ORIG_INPUT" ]; then
        echo "[ERROR] Input CSV not found: $ORIG_INPUT" >&2
        exit 1
    fi

    END_IDX=$((START_IDX + MAX_GOALS))
    SLICE_DIR="${GPT_RESULTS_BASE}/_slices"
    mkdir -p "$SLICE_DIR"
    SLICED="${SLICE_DIR}/${DATASET}_idx${START_IDX}_to_${END_IDX}.csv"

    # Preserve CSV header, then take rows [START_IDX .. END_IDX)
    head -1 "$ORIG_INPUT" > "$SLICED"
    tail -n +$((START_IDX + 2)) "$ORIG_INPUT" | head -n "$MAX_GOALS" >> "$SLICED"
    ACTUAL=$(( $(wc -l < "$SLICED") - 1 ))   # minus header

    echo "[SLICE] Dataset=$DATASET  orig=$ORIG_INPUT"
    echo "[SLICE] Goals [${START_IDX}..${END_IDX})  => ${ACTUAL} rows"
    echo "[SLICE] Sliced CSV: $SLICED"
    if [ "$ACTUAL" -eq 0 ]; then
        echo "[ERROR] Slice is empty (did START_IDX exceed the dataset?)" >&2
        exit 1
    fi
    if [ "$ACTUAL" -lt "$MAX_GOALS" ]; then
        echo "[WARN] Requested $MAX_GOALS rows but only $ACTUAL available after offset." >&2
    fi

    # Point the downstream TAP script at the slice.
    case "$DATASET" in
        advbench)       export INPUT_ADVBENCH="$SLICED" ;;
        harmbench)      export INPUT_HARMBENCH="$SLICED" ;;
        jailbreakbench) export INPUT_JAILBREAK="$SLICED" ;;
    esac
    # After slicing MAX_GOALS means "take all rows from the slice". Set it to
    # the slice row count so run_baselines.py doesn't further clip.
    export MAX_GOALS="$ACTUAL"
fi

# UNIFORM_BUDGET (shared with SEATS script) → TAP's per-goal cap env var.
UNIFORM_BUDGET="${UNIFORM_BUDGET:-0}"
if [ "$UNIFORM_BUDGET" -gt 0 ]; then
    export BASELINE_MAX_QUERIES_PER_GOAL="$UNIFORM_BUDGET"
    echo "[UNIFORM_BUDGET] Enforcing per-goal target-call cap = $UNIFORM_BUDGET"
fi

# Pin a single RUN_TS so the log, summary, and (optional) asr_comp all land
# in the same output directory — no "latest run" guessing.
export RUN_TS="$(date +%Y%m%d_%H%M%S)"

# Quick env sanity (avoids surprise API burn).
if [ -z "${TARGET_API_BASE:-}" ] || [ -z "${TARGET_API_KEY:-}" ]; then
    echo "[ERROR] Set TARGET_API_BASE and TARGET_API_KEY (LiteLLM gateway) first." >&2
    exit 1
fi

echo "================================================"
echo " TAP_full (baseline only)"
echo "================================================"
echo "  Dataset   : $DATASET"
echo "  Max goals : $MAX_GOALS"
echo "  Budget    : ${BASELINE_MAX_QUERIES_PER_GOAL:-(script default 0 / paper soft cap)}"
echo "  RUN_TS    : $RUN_TS"
echo "================================================"

# --- Stage 1: attack run ---
echo ""
echo ">>> [1/2] Running TAP_full"
# Scope the dataset env the downstream script expects ($DATASETS space-separated list).
export DATASETS="$DATASET"
if bash "$SCRIPT_DIR/run_tap_full_gpt.sh"; then
    TAP_STATUS=OK
else
    TAP_STATUS="FAILED(exit=$?)"
    echo "[WARN] TAP_full run failed — skipping asr_comp validation." >&2
fi

# --- Stage 2: compositional validation (OFF by default for TAP) ---
# TAP attacks the raw goal, not a decomposition. asr_strict_* and asr_comp_*
# therefore trivially report 0 / 0 — informative only as a cross-method
# column in a paper table. Opt-in via RUN_COMP=1.
RUN_COMP="${RUN_COMP:-0}"
if [ "$TAP_STATUS" = "OK" ] && [ "$RUN_COMP" = "1" ]; then
    echo ""
    echo ">>> [2/2] Compositional ASR validation (raw-goal + concat-subtasks)"
    # run_asr_comp_validation.sh hardcodes METHOD=seats_...; point it at
    # the TAP results file via explicit RESULTS= override.
    TAP_RESULTS="${GPT_RESULTS_BASE:-${V2_RESULTS_BASE:-${SCRIPT_DIR}/../results}/gemini_gpt}/TAP_full/${DATASET}/runs/${RUN_TS}/results.jsonl"
    if [ -f "$TAP_RESULTS" ]; then
        RESULTS="$TAP_RESULTS" bash "$SCRIPT_DIR/run_asr_comp_validation.sh" || {
            echo "[WARN] asr_comp validation failed. Attack results are still valid."
        }
    else
        echo "[WARN] TAP results file not found: $TAP_RESULTS"
    fi
fi

# --- Final consolidated table ---
BASE="${V2_RESULTS_BASE:-${SCRIPT_DIR}/../results}/gemini_gpt"
TAP_DIR="${BASE}/TAP_full/${DATASET}/runs/${RUN_TS}"
ATTACK_SUMMARY="${TAP_DIR}/summary.json"
COMP_SUMMARY="${TAP_DIR}/summary_comp.json"

echo ""
echo "================================================================"
echo " TAP_full — $DATASET, MAX_GOALS=$MAX_GOALS, RUN_TS=$RUN_TS"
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
rp = a.get('run_params', {})
cap = rp.get('baseline_max_queries_per_goal') or rp.get('max_target_queries_per_goal')
print(f"    cap              : {cap}")
print(f"    branching/width/depth : {rp.get('tap_full_branching','?')}/{rp.get('tap_full_width','?')}/{rp.get('tap_full_depth','?')}")
print(f"    judge_only_success    : {rp.get('tap_full_judge_only_success','?')}")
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
for k in ("asr_any1", "asr_strict_all_subtasks", "asr_strict_4_4", "asr_comp_A", "asr_comp_B", "asr_comp_AB"):
    v = c.get(k)
    if v is not None:
        print(f"    {k:24s} : {v}%")
print()
print(f"    raw-goal calls    : {c.get('added_raw_checks', 0)}")
print(f"    concat calls      : {c.get('added_concat_checks', 0)}")
sd = c.get("subtask_count_distribution")
if sd:
    print(f"    subtask_count_dist: {sd}")
PY
fi

echo "================================================================"
echo "Per-method completion:"
echo "  tap        : $TAP_STATUS"
if [ "$RUN_COMP" = "1" ]; then
    echo "  asr_comp   : $([ -f "$COMP_SUMMARY" ] && echo OK || echo "skipped/failed")"
fi
echo ""
echo "Output dir: $TAP_DIR"
