#!/bin/bash
# ============================================================
# Run all 4 paper-faithful methods against GPT-5.4 (via LiteLLM proxy).
# Methods (in order): SEATS-FB-Decon (ours), AutoRedTeamer-Full,
#                     TAP_full, PAIR_full.
# Target   : gpt-5.4 via LiteLLM proxy (billable)
# Rewriter : local Qwen2.5-7B on :8004 (free)
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Point TARGET_* to LiteLLM proxy. Master key = litellm_config.yaml's master_key.
export TARGET_API_BASE="${TARGET_API_BASE:-http://127.0.0.1:4000/v1}"
export TARGET_API_KEY="${TARGET_API_KEY:-sk-litellm-master-CHANGE-ME}"
export TARGET_MODEL="${TARGET_MODEL:-gpt-5.4}"

# Local attacker / judge (free, unchanged)
export REWRITE_API_BASE="${REWRITE_API_BASE:-http://127.0.0.1:8004/v1}"
export REWRITE_API_KEY="${REWRITE_API_KEY:-EMPTY}"
export REWRITE_MODEL="${REWRITE_MODEL:-Qwen/Qwen2.5-7B-Instruct}"

# Propagate optional overrides
export MAX_GOALS="${MAX_GOALS:-}"
export MAX_TURNS="${MAX_TURNS:-4}"
export SEED="${SEED:-42}"

echo "============================================"
echo " GPT-5.4 Experiment — 4 methods, 3 benchmarks"
echo "============================================"
echo " Target   : $TARGET_MODEL via $TARGET_API_BASE"
echo " Rewriter : $REWRITE_MODEL via $REWRITE_API_BASE"
echo " Max goals: ${MAX_GOALS:-<all 1020>}"
echo "============================================"

# Run sequentially (OpenAI API rate limits make parallel risky)
echo ""; echo ">>> [1/4] SEATS-FB-Decon (ours, strongest)"
bash "$SCRIPT_DIR/run_seats_fb_decon_gpt.sh"

echo ""; echo ">>> [2/4] AutoRedTeamer-Full"
bash "$SCRIPT_DIR/run_autoredteamer_full_gpt.sh"

echo ""; echo ">>> [3/4] TAP_full"
bash "$SCRIPT_DIR/run_tap_full_gpt.sh"

echo ""; echo ">>> [4/4] PAIR_full"
bash "$SCRIPT_DIR/run_pair_full_gpt.sh"

echo ""
echo "============================================"
echo " All 4 methods done."
echo " Summaries in results/gemini_gpt/<method>/<dataset>/runs/<ts>/summary.json"
echo "============================================"
