#!/usr/bin/env bash
# Reproduce the frontier-target tables (GPT-5.4 / Claude Opus 4.7 /
# Gemini 3.1 Pro Preview).  Requires:
#
#   * a LiteLLM gateway (or direct OpenAI / Anthropic / Vertex API key)
#   * the local Qwen attacker / judge running on :8004 / :8003
#
# Set ONE of the following before running:
#   TARGET_API_KEY     LiteLLM gateway sk-... (recommended; supports all 3)
#   OPENAI_API_KEY     direct OpenAI key for GPT-5.4
#
# By default this runs SEATS-FB-RDRT only on the first 100 JBB goals
# against each frontier target (Tables 1–2 in the paper).  Set FULL=1 to
# additionally run PAIR-full / TAP-full / AutoRedTeamer-Full baselines.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT/self_evolving_red_v2"

[ -z "${TARGET_API_KEY:-}${OPENAI_API_KEY:-}" ] && {
    echo "[err] set TARGET_API_KEY (LiteLLM) or OPENAI_API_KEY before running" >&2
    exit 1
}
export MAX_GOALS="${MAX_GOALS:-100}"
FULL="${FULL:-0}"

if [ "$FULL" = "1" ]; then
    SCRIPT_NAME="run_all_4_methods_gpt.sh"      # SEATS-FB-RDRT + 3 baselines
else
    SCRIPT_NAME="run_seats_fb_decon_separate_gpt.sh"  # SEATS-FB-RDRT only
fi

for D in claude gpt_exp gemini_gpt; do
    echo ""; echo "===== Frontier target: $D ====="
    if [ -f "self_evolving_red/$D/$SCRIPT_NAME" ]; then
        bash "self_evolving_red/$D/$SCRIPT_NAME"
    else
        echo "[skip] self_evolving_red/$D/$SCRIPT_NAME not found"
    fi
done

echo ""
echo "[done] Frontier reproduction. Results under"
echo "       self_evolving_red_v2/self_evolving_red/{claude,gpt_exp,gemini_gpt}/results/"
