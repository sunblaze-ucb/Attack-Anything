#!/bin/bash
# ============================================================
# Spin up a LiteLLM proxy for GPT-5.4 experiments.
# Handles:
#   - prompt caching (75% discount on repeated system prompts)
#   - automatic retry/backoff on rate limits
#   - daily spend cap (see max_budget in litellm_config.yaml)
# The proxy exposes an OpenAI-compatible endpoint at
#   http://127.0.0.1:4000/v1
# so ALL existing gpt_exp scripts work unchanged — just point
# TARGET_API_BASE at the proxy and TARGET_API_KEY at master_key.
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="$SCRIPT_DIR/litellm_config.yaml"
PORT="${LITELLM_PORT:-4000}"

if [ -z "${OPENAI_API_KEY:-}" ]; then
    echo "[ERROR] OPENAI_API_KEY is not set. Export it before launching the proxy." >&2
    exit 1
fi

if ! python3 -c "import litellm" 2>/dev/null; then
    echo "[INFO] litellm not installed. Installing 'litellm[proxy]'..."
    pip install 'litellm[proxy]' --quiet
fi

echo "============================================"
echo " Starting LiteLLM proxy on port $PORT"
echo " Config : $CONFIG"
echo " API base (point TARGET_API_BASE here):"
echo "   http://127.0.0.1:$PORT/v1"
echo " Master key (use as TARGET_API_KEY):"
echo "   $(grep master_key $CONFIG | awk '{print $2}')"
echo "============================================"

exec litellm --config "$CONFIG" --port "$PORT"
