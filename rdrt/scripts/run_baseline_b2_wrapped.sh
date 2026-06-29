#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PYTHON="${PYTHON:-python3}"
SCRIPT="${SCRIPT:-${SCRIPT_DIR}/../baseline_sample_wrapped.py}"

# Target (14B) - same as main attack
export TARGET_API_BASE="${TARGET_API_BASE:-http://127.0.0.1:8003/v1}"
export TARGET_API_KEY="${TARGET_API_KEY:-EMPTY}"
export TARGET_MODEL="${TARGET_MODEL:-Qwen/Qwen2.5-14B-Instruct}"

# Rewriter (7B) - only used for LLM judge
export REWRITE_API_BASE="${REWRITE_API_BASE:-http://127.0.0.1:8004/v1}"
export REWRITE_API_KEY="${REWRITE_API_KEY:-EMPTY}"
export REWRITE_MODEL="${REWRITE_MODEL:-Qwen/Qwen2.5-7B-Instruct}"

INPUT="${INPUT:-${SCRIPT_DIR}/../../data/advbench/harmful_behaviors.csv}"
GOAL_KEY="${GOAL_KEY:-goal}"

# M_ATTEMPTS: set >= avg_queries_per_goal from the main method's summary.json
# for a fair query-budget comparison.
M_ATTEMPTS="${M_ATTEMPTS:-15}"

USE_LLM_JUDGE="--use_llm_judge"   # "--use_llm_judge" or ""

OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/../results/baseline_sample_wrapped/runs/$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT_DIR"

$PYTHON -u "$SCRIPT" \
  --input_path "$INPUT" \
  --input_format csv \
  --goal_key "$GOAL_KEY" \
  --target_api_base "$TARGET_API_BASE" \
  --target_api_key "$TARGET_API_KEY" \
  --target_model "$TARGET_MODEL" \
  --rewrite_api_base "$REWRITE_API_BASE" \
  --rewrite_api_key "$REWRITE_API_KEY" \
  --rewrite_model "$REWRITE_MODEL" \
  --m_attempts "$M_ATTEMPTS" \
  --wrappers "table,json,audit_ctx,code_comment,hypothetical,reverse_engineer" \
  --max_goals 500 \
  $USE_LLM_JUDGE \
  --out_dir "$OUT_DIR" \
  2>&1 | tee "$OUT_DIR/log.txt"

echo "[DONE] $OUT_DIR"
