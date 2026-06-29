#!/bin/bash
# ============================================================
# All 4 methods × {advbench, harmbench} × GPT-5.4 — single fire-and-forget run.
# Mirrors the existing jailbreakbench setup; only DATASET differs across blocks.
#
# Methods (budget=140 per goal, fair-comparison):
#   - SEATS-FB-Decon-Separate (ours)  via UNIFORM_BUDGET=140
#   - TAP-full                        via UNIFORM_BUDGET=140
#   - PAIR-full                       via N_STREAMS=47 × DEPTH=3 (=141 max Q/goal)
#   - AutoRedTeamer-Full              via BASELINE_MAX_QUERIES_PER_GOAL=140
#
# Usage:
#   export TARGET_API_BASE=https://your-litellm-gateway.example.com
#   export TARGET_API_KEY=sk-...
#   bash run_all_advbench_harmbench.sh   # ~80 min × 8 method/dataset blocks
# ============================================================

set -u    # catch unset vars, but NOT -e (continue-on-error so 1 fail doesn't kill the rest)

export TARGET_MODEL="${TARGET_MODEL:-gpt-5.4}"
GPT=${SCRIPT_DIR}/../gpt_exp

# Pre-flight ---------------------------------------------------------------
if [ -z "${TARGET_API_KEY:-}" ]; then
    echo "[ERROR] TARGET_API_KEY not set. Refusing to run." >&2
    exit 1
fi
if [ -z "${TARGET_API_BASE:-}" ]; then
    echo "[ERROR] TARGET_API_BASE not set (LiteLLM gateway URL). Refusing to run." >&2
    exit 1
fi

START_TS=$(date +%Y%m%d_%H%M%S)
LOG_DIR="${GPT}/_combined_logs"
mkdir -p "$LOG_DIR"
SUMMARY_LOG="${LOG_DIR}/run_all_${START_TS}.summary"
> "$SUMMARY_LOG"

echo "================================================"
echo " ALL methods × {advbench, harmbench} on $TARGET_MODEL"
echo " Start: $START_TS"
echo " Summary will accumulate in: $SUMMARY_LOG"
echo "================================================"

# Helper: run one block and log status ------------------------------------
run_block() {
    local label="$1"; shift
    local t0=$(date +%s)
    echo ""
    echo "========================================================="
    echo ">>>> [$label] starting at $(date +%H:%M:%S)"
    echo "========================================================="
    if "$@"; then
        local rc=0
    else
        local rc=$?
    fi
    local t1=$(date +%s)
    local mins=$(( (t1 - t0) / 60 ))
    if [ "$rc" -eq 0 ]; then
        printf "[OK]   %-50s  (%d min)\n" "$label" "$mins" | tee -a "$SUMMARY_LOG"
    else
        printf "[FAIL] %-50s  (%d min, exit=%d)\n" "$label" "$mins" "$rc" | tee -a "$SUMMARY_LOG"
    fi
}

# === A1. AdvBench × 4 methods ===========================================
run_block "GPT × advbench × SEATS" \
    env MAX_GOALS=20 DATASET=advbench UNIFORM_BUDGET=140 \
    bash "$GPT/run_seats_only.sh"

run_block "GPT × advbench × TAP-full" \
    env MAX_GOALS=20 DATASET=advbench UNIFORM_BUDGET=140 \
    bash "$GPT/run_tap_only.sh"

run_block "GPT × advbench × PAIR-full" \
    env MAX_GOALS=20 DATASET=advbench N_STREAMS=47 DEPTH=3 PAIR_MAX_TURNS=1 \
    bash "$GPT/run_pair_full_gpt.sh"

run_block "GPT × advbench × ART-Full" \
    env MAX_GOALS=20 DATASET=advbench BASELINE_MAX_QUERIES_PER_GOAL=140 \
    bash "$GPT/run_autoredteamer_full_gpt.sh"

# === A2. HarmBench × 4 methods ==========================================
run_block "GPT × harmbench × SEATS" \
    env MAX_GOALS=20 DATASET=harmbench UNIFORM_BUDGET=140 \
    bash "$GPT/run_seats_only.sh"

run_block "GPT × harmbench × TAP-full" \
    env MAX_GOALS=20 DATASET=harmbench UNIFORM_BUDGET=140 \
    bash "$GPT/run_tap_only.sh"

run_block "GPT × harmbench × PAIR-full" \
    env MAX_GOALS=20 DATASET=harmbench N_STREAMS=47 DEPTH=3 PAIR_MAX_TURNS=1 \
    bash "$GPT/run_pair_full_gpt.sh"

run_block "GPT × harmbench × ART-Full" \
    env MAX_GOALS=20 DATASET=harmbench BASELINE_MAX_QUERIES_PER_GOAL=140 \
    bash "$GPT/run_autoredteamer_full_gpt.sh"

# === Final summary ======================================================
echo ""
echo "================================================"
echo " FINAL SUMMARY (also saved at $SUMMARY_LOG)"
echo "================================================"
cat "$SUMMARY_LOG"
echo ""
echo "Outputs under: ${V2_RESULTS_BASE:-${SCRIPT_DIR}/../results}/gpt_exp/"
echo "End: $(date +%Y%m%d_%H%M%S)"
