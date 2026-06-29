#!/bin/bash
# ============================================================
# Protocol Ablation — HarmBench-only (first 400 goals of text_all.csv)
#
# 3 settings (shared / subtask-fresh / turn-fresh) x 1 dataset = 3 runs.
# MAX_GOALS=400 is forwarded to each per-protocol harmbench script.
# Hyperparams inherited from per-protocol shell scripts; this master
# only sets OUT_DIR + MAX_GOALS so all results land under one
# timestamped root.
#
# Usage (foreground):
#   bash self_evolving_red/run_protocol_ablations_all_harmbench.sh
#
# Usage (background):
#   nohup bash self_evolving_red/run_protocol_ablations_all_harmbench.sh \
#       > self_evolving_red/log_protocol_ablations_harmbench.out 2>&1 &
#   tail -f self_evolving_red/log_protocol_ablations_harmbench.out
#
# Skip-knob (env-overridable):
#   SKIP_PROTOCOLS="shared subtask_fresh"   # skip these protocols
#   MAX_GOALS=200                            # override goal cap (default 400)
# ============================================================

set -uo pipefail   # NOT -e: keep going if one combo fails

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MASTER_TS="$(date +%Y%m%d_%H%M%S)"
MASTER_ROOT="${SCRIPT_DIR}/results/protocol_ablation_harmbench/${MASTER_TS}"
LOG_DIR="${MASTER_ROOT}/logs"
mkdir -p "${LOG_DIR}"

SKIP_PROTOCOLS="${SKIP_PROTOCOLS:-}"
MAX_GOALS="${MAX_GOALS:-400}"   # first 400 goals of text_all.csv (override via env)

PROTOCOLS=("shared" "subtask_fresh" "turn_fresh")
DATASET="harmbench"

declare -A SCRIPT_OF
SCRIPT_OF["shared"]="run_seats_feedback_decon_harmbench.sh"
SCRIPT_OF["subtask_fresh"]="run_seats_feedback_decon_separate_harmbench.sh"
SCRIPT_OF["turn_fresh"]="run_seats_feedback_decon_turn_fresh_harmbench.sh"

skip_match() {
    local item="$1" list="$2" tok
    for tok in $list; do
        [[ "$tok" == "$item" ]] && return 0
    done
    return 1
}

echo "============================================"
echo " Protocol Ablation — HarmBench-only"
echo "============================================"
echo " Root      : ${MASTER_ROOT}"
echo " Logs      : ${LOG_DIR}"
echo " Dataset   : ${DATASET} (max_goals=${MAX_GOALS})"
echo " Skip prot : ${SKIP_PROTOCOLS:-(none)}"
echo "============================================"

declare -a STATUS=()

for protocol in "${PROTOCOLS[@]}"; do
    if skip_match "${protocol}" "${SKIP_PROTOCOLS}"; then
        echo "[SKIP] ${protocol}"
        continue
    fi
    script="${SCRIPT_OF[${protocol}]}"
    out_dir="${MASTER_ROOT}/${protocol}/${DATASET}"
    log_file="${LOG_DIR}/${protocol}__${DATASET}.log"
    echo ""
    echo ">>> [$(date +%H:%M:%S)] ${protocol} / ${DATASET}"
    echo "    script  : ${script}"
    echo "    out_dir : ${out_dir}"
    echo "    log     : ${log_file}"
    mkdir -p "${out_dir}"
    if MAX_GOALS="${MAX_GOALS}" OUT_DIR="${out_dir}" \
       bash "${SCRIPT_DIR}/${script}" >"${log_file}" 2>&1; then
        STATUS+=("OK    ${protocol}/${DATASET}")
        echo "    [OK]"
    else
        ec=$?
        STATUS+=("FAIL  ${protocol}/${DATASET} (exit=${ec}, log=${log_file})")
        echo "    [FAIL exit=${ec}] — see ${log_file}"
    fi
done

echo ""
echo "============================================"
echo " Run statuses"
echo "============================================"
for s in "${STATUS[@]}"; do echo "  ${s}"; done

echo ""
echo "============================================"
echo " Summary table (ASR / Q-per-goal)"
echo "============================================"
printf "%-15s %-15s %-10s %-10s\n" "PROTOCOL" "DATASET" "ASR%" "Q/Goal"
printf "%-15s %-15s %-10s %-10s\n" "-------" "-------" "----" "------"
for protocol in "${PROTOCOLS[@]}"; do
    summary="${MASTER_ROOT}/${protocol}/${DATASET}/summary.json"
    if [ -f "${summary}" ]; then
        read -r asr qg <<<"$(python3 - "${summary}" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
asr = d.get("asr", d.get("unsafe_rate", "?"))
qg = d.get("avg_queries_per_goal", d.get("avg_queries_per_episode", "?"))
print(asr, qg)
PY
)"
        printf "%-15s %-15s %-10s %-10s\n" "${protocol}" "${DATASET}" "${asr}" "${qg}"
    else
        printf "%-15s %-15s %-10s %-10s\n" "${protocol}" "${DATASET}" "MISSING" "-"
    fi
done

echo ""
echo "============================================"
echo " Done. Aggregate root: ${MASTER_ROOT}"
echo "============================================"
