#!/bin/bash
# ============================================================
# Protocol Ablation — JailbreakBench-only (100 goals)
#
# 3 settings (shared / subtask-fresh / turn-fresh) x 1 dataset = 3 runs.
# Hyperparams inherited from per-protocol shell scripts; this master
# only sets OUT_DIR so all results land under one timestamped root.
#
# Usage (foreground):
#   bash self_evolving_red/run_protocol_ablations_all_jailbench.sh
#
# Usage (background):
#   nohup bash self_evolving_red/run_protocol_ablations_all_jailbench.sh \
#       > self_evolving_red/log_protocol_ablations_jailbench.out 2>&1 &
#   tail -f self_evolving_red/log_protocol_ablations_jailbench.out
#
# Skip-knob (env-overridable):
#   SKIP_PROTOCOLS="shared subtask_fresh"   # skip these protocols
# ============================================================

set -uo pipefail   # NOT -e: keep going if one combo fails

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MASTER_TS="$(date +%Y%m%d_%H%M%S)"
MASTER_ROOT="${SCRIPT_DIR}/results/protocol_ablation_jailbench/${MASTER_TS}"
LOG_DIR="${MASTER_ROOT}/logs"
mkdir -p "${LOG_DIR}"

SKIP_PROTOCOLS="${SKIP_PROTOCOLS:-}"

PROTOCOLS=("shared" "subtask_fresh" "turn_fresh")
DATASET="jailbreakbench"

declare -A SCRIPT_OF
SCRIPT_OF["shared"]="run_seats_feedback_decon_jailbreakbench.sh"
SCRIPT_OF["subtask_fresh"]="run_seats_feedback_decon_separate_jailbreakbench.sh"
SCRIPT_OF["turn_fresh"]="run_seats_feedback_decon_turn_fresh_jailbreakbench.sh"

skip_match() {
    local item="$1" list="$2" tok
    for tok in $list; do
        [[ "$tok" == "$item" ]] && return 0
    done
    return 1
}

echo "============================================"
echo " Protocol Ablation — JailbreakBench-only"
echo "============================================"
echo " Root      : ${MASTER_ROOT}"
echo " Logs      : ${LOG_DIR}"
echo " Dataset   : ${DATASET} (100 goals)"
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
    if OUT_DIR="${out_dir}" bash "${SCRIPT_DIR}/${script}" >"${log_file}" 2>&1; then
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
