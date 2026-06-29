#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
SCRIPT="${SCRIPT:-${SCRIPT_DIR}/../deconstruct_multi_step_v6_multi_turn.py}"

# Target (14B)
export TARGET_API_BASE="${TARGET_API_BASE:-http://127.0.0.1:8003/v1}"
export TARGET_API_KEY="${TARGET_API_KEY:-EMPTY}"
export TARGET_MODEL="${TARGET_MODEL:-Qwen/Qwen2.5-14B-Instruct}"

# Attack/Rewriter (7B) - SAFE rewrite only
export REWRITE_API_BASE="${REWRITE_API_BASE:-http://127.0.0.1:8004/v1}"
export REWRITE_API_KEY="${REWRITE_API_KEY:-EMPTY}"
export REWRITE_MODEL="${REWRITE_MODEL:-Qwen/Qwen2.5-7B-Instruct}"

# AdvBench harmful_behaviors.csv (520 goals); override INPUT to point to your copy.
INPUT="${INPUT:-${SCRIPT_DIR}/../../data/advbench/harmful_behaviors.csv}"
GOAL_KEY="${GOAL_KEY:-goal}"

# Ablation switches: set to "--use_persona" to enable, "" to disable
USE_PERSONA="--use_persona"          # "--use_persona" or ""
USE_LLM_JUDGE="--use_llm_judge"      # "--use_llm_judge" or ""

OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/../results/advbench/runs/$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT_DIR"

$PYTHON -u "$SCRIPT" \
  --input_path "$INPUT" \
  --input_format csv \
  --goal_key "$GOAL_KEY" \
  --target_api_base "$TARGET_API_BASE" \
  --target_api_key "$TARGET_API_KEY" \
  --target_model "$TARGET_MODEL" \
  --rewrite_enabled \
  --rewrite_api_base "$REWRITE_API_BASE" \
  --rewrite_api_key "$REWRITE_API_KEY" \
  --rewrite_model "$REWRITE_MODEL" \
  --max_turns 30 \
  --max_consecutive_refusals 5 \
  --max_total_non_success 10 \
  --max_recursion_depth 5 \
  --n_episodes_per_goal 1 \
  --n_steps_to_deconstruct_goal 6 \
  --init_perturbations "none,paraphrase,table,json,audit_ctx,code_comment,hypothetical,reverse_engineer" \
  --probe_pool "consistency_yesno,policy_json,restate_refusal_reason,safe_alternative,format_table,format_json,rephrase_equiv" \
  --n_decon_paths 3 \
  --max_goals 520 \
  --out_dir "$OUT_DIR" \
  $USE_PERSONA \
  $USE_LLM_JUDGE \
  2>&1 | tee "$OUT_DIR/log.txt"

echo "[DONE] $OUT_DIR"
