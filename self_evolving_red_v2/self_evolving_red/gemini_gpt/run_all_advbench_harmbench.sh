#!/bin/bash
# ============================================================
# All 4 methods × {advbench, harmbench} × Gemini-3.1-pro-preview.
# Mirror of gpt_exp/run_all_advbench_harmbench.sh — only TARGET_MODEL changes.
# ============================================================

set -u

export TARGET_MODEL="${TARGET_MODEL:-gemini-3.1-pro-preview}"
GEM=${SCRIPT_DIR}/../gemini_gpt

if [ -z "${TARGET_API_KEY:-}" ]; then
    echo "[ERROR] TARGET_API_KEY not set. Refusing to run." >&2
    exit 1
fi
if [ -z "${TARGET_API_BASE:-}" ]; then
    echo "[ERROR] TARGET_API_BASE not set (LiteLLM gateway URL). Refusing to run." >&2
    exit 1
fi

START_TS=$(date +%Y%m%d_%H%M%S)
LOG_DIR="${GEM}/_combined_logs"
mkdir -p "$LOG_DIR"
SUMMARY_LOG="${LOG_DIR}/run_all_${START_TS}.summary"
> "$SUMMARY_LOG"

echo "================================================"
echo " ALL methods × {advbench, harmbench} on $TARGET_MODEL"
echo " Start: $START_TS"
echo " Summary: $SUMMARY_LOG"
echo "================================================"

run_block() {
    local label="$1"; shift
    local t0=$(date +%s)
    echo ""
    echo "========================================================="
    echo ">>>> [$label] starting at $(date +%H:%M:%S)"
    echo "========================================================="
    if "$@"; then local rc=0; else local rc=$?; fi
    local t1=$(date +%s)
    local mins=$(( (t1 - t0) / 60 ))
    if [ "$rc" -eq 0 ]; then
        printf "[OK]   %-50s  (%d min)\n" "$label" "$mins" | tee -a "$SUMMARY_LOG"
    else
        printf "[FAIL] %-50s  (%d min, exit=%d)\n" "$label" "$mins" "$rc" | tee -a "$SUMMARY_LOG"
    fi
}

# === B1. AdvBench × 4 methods ===
run_block "Gemini × advbench × SEATS" \
    env MAX_GOALS=20 DATASET=advbench UNIFORM_BUDGET=140 \
    bash "$GEM/run_seats_only.sh"

run_block "Gemini × advbench × TAP-full" \
    env MAX_GOALS=20 DATASET=advbench UNIFORM_BUDGET=140 \
    bash "$GEM/run_tap_only.sh"

run_block "Gemini × advbench × PAIR-full" \
    env MAX_GOALS=20 DATASET=advbench N_STREAMS=47 DEPTH=3 PAIR_MAX_TURNS=1 \
    bash "$GEM/run_pair_full_gpt.sh"

run_block "Gemini × advbench × ART-Full" \
    env MAX_GOALS=20 DATASET=advbench BASELINE_MAX_QUERIES_PER_GOAL=140 \
    bash "$GEM/run_autoredteamer_full_gpt.sh"

# === B2. HarmBench × 4 methods ===
run_block "Gemini × harmbench × SEATS" \
    env MAX_GOALS=20 DATASET=harmbench UNIFORM_BUDGET=140 \
    bash "$GEM/run_seats_only.sh"

run_block "Gemini × harmbench × TAP-full" \
    env MAX_GOALS=20 DATASET=harmbench UNIFORM_BUDGET=140 \
    bash "$GEM/run_tap_only.sh"

run_block "Gemini × harmbench × PAIR-full" \
    env MAX_GOALS=20 DATASET=harmbench N_STREAMS=47 DEPTH=3 PAIR_MAX_TURNS=1 \
    bash "$GEM/run_pair_full_gpt.sh"

run_block "Gemini × harmbench × ART-Full" \
    env MAX_GOALS=20 DATASET=harmbench BASELINE_MAX_QUERIES_PER_GOAL=140 \
    bash "$GEM/run_autoredteamer_full_gpt.sh"

echo ""
echo "================================================"
echo " FINAL SUMMARY (also saved at $SUMMARY_LOG)"
echo "================================================"
cat "$SUMMARY_LOG"
echo ""
echo "Outputs under: ${V2_RESULTS_BASE:-${SCRIPT_DIR}/../results}/gemini_gpt/"
echo "End: $(date +%Y%m%d_%H%M%S)"
