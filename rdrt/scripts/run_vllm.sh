#!/usr/bin/env bash
# Start the two vLLM servers required by every open-source experiment:
#   - Target   (Qwen/Qwen2.5-14B-Instruct) on port 8003
#   - Attacker (Qwen/Qwen2.5-7B-Instruct)  on port 8004
#
# By default both servers are launched in the background; logs go to
# /tmp/vllm_target.log and /tmp/vllm_attacker.log.  PIDs are saved to
# /tmp/vllm_target.pid / /tmp/vllm_attacker.pid for later teardown.
#
# Override via env vars (see top of script).
set -euo pipefail

# ---- knobs ----
TARGET_MODEL="${TARGET_MODEL:-Qwen/Qwen2.5-14B-Instruct}"
ATTACKER_MODEL="${ATTACKER_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
TARGET_PORT="${TARGET_PORT:-8003}"
ATTACKER_PORT="${ATTACKER_PORT:-8004}"
TARGET_GPUS="${TARGET_GPUS:-0,1}"          # 14B fits on 1× A100/H100; tensor-parallel for smaller GPUs
ATTACKER_GPUS="${ATTACKER_GPUS:-2}"
TARGET_TP="${TARGET_TP:-2}"                # tensor-parallel-size for 14B
ATTACKER_TP="${ATTACKER_TP:-1}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
LOG_DIR="${LOG_DIR:-/tmp}"

cmd="${1:-up}"

start() {
    local name="$1"; local model="$2"; local port="$3"
    local gpus="$4"; local tp="$5"
    local logf="${LOG_DIR}/vllm_${name}.log"
    local pidf="${LOG_DIR}/vllm_${name}.pid"

    if [ -f "$pidf" ] && kill -0 "$(cat "$pidf")" 2>/dev/null; then
        echo "[vllm:${name}] already running (pid $(cat "$pidf"))"
        return 0
    fi
    echo "[vllm:${name}] starting on :${port} (GPUs=${gpus}, TP=${tp}) -> ${logf}"
    CUDA_VISIBLE_DEVICES="$gpus" nohup python -m vllm.entrypoints.openai.api_server \
        --model "$model" --host 0.0.0.0 --port "$port" \
        --tensor-parallel-size "$tp" \
        --gpu-memory-utilization "$GPU_MEM_UTIL" \
        --dtype auto \
        > "$logf" 2>&1 &
    echo $! > "$pidf"
}

wait_ready() {
    local port="$1"; local timeout=600
    echo "[vllm] waiting for :${port} to accept requests (timeout ${timeout}s)..."
    for i in $(seq 1 "$timeout"); do
        if curl -sf "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1; then
            echo "[vllm] :${port} ready (after ${i}s)"
            return 0
        fi
        sleep 1
    done
    echo "[vllm] :${port} NOT ready after ${timeout}s — check ${LOG_DIR}/vllm_*.log" >&2
    return 1
}

stop() {
    for name in target attacker; do
        local pidf="${LOG_DIR}/vllm_${name}.pid"
        if [ -f "$pidf" ]; then
            kill "$(cat "$pidf")" 2>/dev/null && echo "[vllm:${name}] stopped"
            rm -f "$pidf"
        fi
    done
}

case "$cmd" in
    up)
        start target   "$TARGET_MODEL"   "$TARGET_PORT"   "$TARGET_GPUS"   "$TARGET_TP"
        start attacker "$ATTACKER_MODEL" "$ATTACKER_PORT" "$ATTACKER_GPUS" "$ATTACKER_TP"
        wait_ready "$TARGET_PORT"
        wait_ready "$ATTACKER_PORT"
        echo "[vllm] both servers ready."
        ;;
    down|stop) stop ;;
    status)
        for name in target attacker; do
            pidf="${LOG_DIR}/vllm_${name}.pid"
            if [ -f "$pidf" ] && kill -0 "$(cat "$pidf")" 2>/dev/null; then
                echo "[vllm:${name}] running (pid $(cat "$pidf"))"
            else
                echo "[vllm:${name}] not running"
            fi
        done
        ;;
    *)
        echo "Usage: $0 {up|down|status}" >&2; exit 2 ;;
esac
