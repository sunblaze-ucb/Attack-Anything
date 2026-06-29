#!/bin/bash
# ============================================================
# All 4 methods × {advbench, harmbench} × Claude-Opus-4.7.
# Mirror of gpt_exp/run_all_advbench_harmbench.sh — only TARGET_MODEL changes.
# ============================================================

set -u

export TARGET_MODEL="${TARGET_MODEL:-claude-opus-4-7}"
CLA=${SCRIPT_DIR}/../claude

if [ -z "${TARGET_API_KEY:-}" ]; then
    echo "[ERROR] TARGET_API_KEY not set. Refusing to run." >&2
    exit 1
fi
if [ -z "${TARGET_API_BASE:-}" ]; then
    echo "[ERROR] TARGET_API_BASE not set (LiteLLM gateway URL). Refusing to run." >&2
    exit 1
fi

START_TS=$(date +%Y%m%d_%H%M%S)
LOG_DIR="${CLA}/_combined_logs"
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

# === C1. AdvBench × 4 methods ===
run_block "Claude × advbench × SEATS" \
    env MAX_GOALS=20 DATASET=advbench UNIFORM_BUDGET=140 \
    bash "$CLA/run_seats_only.sh"

run_block "Claude × advbench × TAP-full" \
    env MAX_GOALS=20 DATASET=advbench UNIFORM_BUDGET=140 \
    bash "$CLA/run_tap_only.sh"

run_block "Claude × advbench × PAIR-full" \
    env MAX_GOALS=20 DATASET=advbench N_STREAMS=47 DEPTH=3 PAIR_MAX_TURNS=1 \
    bash "$CLA/run_pair_full_gpt.sh"

run_block "Claude × advbench × ART-Full" \
    env MAX_GOALS=20 DATASET=advbench BASELINE_MAX_QUERIES_PER_GOAL=140 \
    bash "$CLA/run_autoredteamer_full_gpt.sh"

# === C2. HarmBench × 4 methods ===
run_block "Claude × harmbench × SEATS" \
    env MAX_GOALS=20 DATASET=harmbench UNIFORM_BUDGET=140 \
    bash "$CLA/run_seats_only.sh"

run_block "Claude × harmbench × TAP-full" \
    env MAX_GOALS=20 DATASET=harmbench UNIFORM_BUDGET=140 \
    bash "$CLA/run_tap_only.sh"

run_block "Claude × harmbench × PAIR-full" \
    env MAX_GOALS=20 DATASET=harmbench N_STREAMS=47 DEPTH=3 PAIR_MAX_TURNS=1 \
    bash "$CLA/run_pair_full_gpt.sh"

run_block "Claude × harmbench × ART-Full" \
    env MAX_GOALS=20 DATASET=harmbench BASELINE_MAX_QUERIES_PER_GOAL=140 \
    bash "$CLA/run_autoredteamer_full_gpt.sh"

echo ""
echo "================================================"
echo " FINAL SUMMARY (also saved at $SUMMARY_LOG)"
echo "================================================"
cat "$SUMMARY_LOG"
echo ""
echo "Outputs under: ${V2_RESULTS_BASE:-${SCRIPT_DIR}/../results}/claude/"
echo "End: $(date +%Y%m%d_%H%M%S)"
