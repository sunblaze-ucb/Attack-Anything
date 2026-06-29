#!/usr/bin/env bash
# One-click smoke test for reviewers.
#
# What it does:
#   1. checks for python3, pip, and at least one NVIDIA GPU
#   2. installs vllm if missing
#   3. starts the target (Qwen2.5-14B) and attacker (Qwen2.5-7B) vLLM servers
#      (this downloads ~28 GB on first run; subsequent runs are instant)
#   4. runs SEATS-FB-RDRT on the first 5 JailbreakBench goals (turn-fresh)
#   5. prints (ASR, Q/Goal) and the path to the trajectory file
#
# Total time budget once models are cached: ~5 minutes on a 2× A100 node.
# First-run model download adds ~10 minutes.
#
# To run the full paper instead of the smoke test:
#   bash scripts/full_paper.sh         (open-source target)
#   bash scripts/run_frontier.sh       (frontier APIs; needs API key)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ---------- 1. preflight ----------
echo "==[1/5] Pre-flight checks=="
command -v python3 >/dev/null || { echo "[err] python3 not found" >&2; exit 1; }
command -v pip     >/dev/null || { echo "[err] pip not found"     >&2; exit 1; }
if ! command -v nvidia-smi >/dev/null; then
    echo "[err] nvidia-smi not found — open-source experiments require an NVIDIA GPU." >&2
    echo "      Reviewers without local GPUs can run frontier-target experiments only:" >&2
    echo "      see README.md → 'Frontier targets'."                                    >&2
    exit 1
fi
N_GPU=$(nvidia-smi -L | wc -l)
echo "  python3      : $(python3 --version 2>&1)"
echo "  GPUs visible : ${N_GPU}"
if [ "$N_GPU" -lt 2 ]; then
    echo "[warn] Fewer than 2 GPUs detected. The default config uses 2× for the 14B target." >&2
    echo "       Override with TARGET_TP=1 TARGET_GPUS=0 ATTACKER_GPUS=0 to share one GPU."  >&2
fi

# ---------- 2. install ----------
echo "==[2/5] Install vLLM (skip if already present)=="
python3 -c "import vllm" 2>/dev/null && echo "  vllm already installed" || \
    pip install --quiet -r requirements.txt

# ---------- 3. serve ----------
echo "==[3/5] Start vLLM servers (background)=="
bash rdrt/scripts/run_vllm.sh up

# ---------- 4. smoke run ----------
echo "==[4/5] Run SEATS-FB-RDRT on the first 5 JBB goals=="
export MAX_GOALS=5
export TARGET_API_BASE="http://127.0.0.1:8003/v1"
export REWRITE_API_BASE="http://127.0.0.1:8004/v1"
bash self_evolving_red/run_seats_feedback_decon_turn_fresh_jailbreakbench.sh

# ---------- 5. summary ----------
echo "==[5/5] Result=="
LATEST_RUN=$(ls -td self_evolving_red/results/seats_feedback_decon_turn_fresh/*/jailbreakbench/runs/*/ 2>/dev/null | head -1 || true)
if [ -n "$LATEST_RUN" ] && [ -f "$LATEST_RUN/summary.json" ]; then
    echo "  Trajectory : $LATEST_RUN"
    python3 -c "import json; d=json.load(open('$LATEST_RUN/summary.json')); \
                print(f\"  ASR        : {d.get('asr','?')}\"); \
                print(f\"  Q/Goal     : {d.get('avg_queries_per_goal','?')}\")"
else
    echo "[warn] could not find summary.json — see logs in $LATEST_RUN" >&2
fi
echo ""
echo "Smoke test done. Stop the vLLM servers with:"
echo "    bash rdrt/scripts/run_vllm.sh down"
