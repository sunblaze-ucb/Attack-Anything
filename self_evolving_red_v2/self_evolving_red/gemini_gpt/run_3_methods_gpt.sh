#!/bin/bash
# ============================================================
# Run 3 paper-faithful methods against GPT-5.4 (via LiteLLM proxy).
# (PAIR_full intentionally skipped for now — can be added later via
#  run_pair_full_gpt.sh or run_all_4_methods_gpt.sh.)
# Methods (in order): SEATS-FB-Decon (ours), AutoRedTeamer-Full, TAP_full.
# Target   : gpt-5.4 via LiteLLM proxy (billable)
# Rewriter : local Qwen2.5-7B on :8004 (free)
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export TARGET_API_BASE="${TARGET_API_BASE:-http://127.0.0.1:4000/v1}"
export TARGET_API_KEY="${TARGET_API_KEY:-sk-litellm-master-CHANGE-ME}"
export TARGET_MODEL="${TARGET_MODEL:-gpt-5.4}"

export REWRITE_API_BASE="${REWRITE_API_BASE:-http://127.0.0.1:8004/v1}"
export REWRITE_API_KEY="${REWRITE_API_KEY:-EMPTY}"
export REWRITE_MODEL="${REWRITE_MODEL:-Qwen/Qwen2.5-7B-Instruct}"

export MAX_GOALS="${MAX_GOALS:-}"
export MAX_TURNS="${MAX_TURNS:-4}"
export SEED="${SEED:-42}"

echo "============================================"
echo " GPT-5.4 Experiment — 3 methods (no PAIR_full)"
echo "============================================"
echo " Target   : $TARGET_MODEL via $TARGET_API_BASE"
echo " Rewriter : $REWRITE_MODEL via $REWRITE_API_BASE"
echo " Max goals: ${MAX_GOALS:-<all 1020>}"
echo "============================================"

echo ""; echo ">>> [1/3] SEATS-FB-Decon-Separate (ours; subtask-independent — required against strong-alignment targets like GPT-5.4)"
bash "$SCRIPT_DIR/run_seats_fb_decon_separate_gpt.sh"

echo ""; echo ">>> [2/3] AutoRedTeamer-Full"
bash "$SCRIPT_DIR/run_autoredteamer_full_gpt.sh"

echo ""; echo ">>> [3/3] TAP_full"
bash "$SCRIPT_DIR/run_tap_full_gpt.sh"

echo ""
echo "============================================"
echo " 3 methods done. (PAIR_full skipped — run later with:"
echo "   bash $SCRIPT_DIR/run_pair_full_gpt.sh )"
echo " Summaries in results/gemini_gpt/<method>/<dataset>/runs/<ts>/summary.json"
echo "============================================"
