#!/bin/bash
# ============================================================
# Protocol Ablation: 3 settings (shared / subtask-fresh / turn-fresh)
#                  x 3 datasets (AdvBench / HarmBench / JailbreakBench)
#                  = 9 runs, sequential.
#
# All hyperparameters are inherited from the per-(protocol,dataset)
# scripts; this master only sets OUT_DIR so every run lands under
# one timestamped root for easy comparison.
#
# Usage (foreground):
#   bash self_evolving_red/run_protocol_ablations_all.sh
#
# Usage (background, recommended — total runtime is hours):
#   nohup bash self_evolving_red/run_protocol_ablations_all.sh \
#       > self_evolving_red/log_protocol_ablations.out 2>&1 &
#   tail -f self_evolving_red/log_protocol_ablations.out
#
# Skip-knobs (env-overridable):
#   SKIP_PROTOCOLS="shared subtask_fresh"        # skip these protocols
#   SKIP_DATASETS="harmbench"                    # skip these datasets
# ============================================================

set -uo pipefail   # NOT -e: we want to keep going if one combo fails

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MASTER_TS="$(date +%Y%m%d_%H%M%S)"
MASTER_ROOT="${SCRIPT_DIR}/results/protocol_ablation/${MASTER_TS}"
LOG_DIR="${MASTER_ROOT}/logs"
mkdir -p "${LOG_DIR}"

SKIP_PROTOCOLS="${SKIP_PROTOCOLS:-}"
SKIP_DATASETS="${SKIP_DATASETS:-}"

PROTOCOLS=("shared" "subtask_fresh" "turn_fresh")
DATASETS=("advbench" "harmbench" "jailbreakbench")

declare -A SCRIPT_OF
SCRIPT_OF["shared,advbench"]="run_seats_feedback_decon_advbench.sh"
SCRIPT_OF["shared,harmbench"]="run_seats_feedback_decon_harmbench.sh"
SCRIPT_OF["shared,jailbreakbench"]="run_seats_feedback_decon_jailbreakbench.sh"
SCRIPT_OF["subtask_fresh,advbench"]="run_seats_feedback_decon_separate_advbench.sh"
SCRIPT_OF["subtask_fresh,harmbench"]="run_seats_feedback_decon_separate_harmbench.sh"
SCRIPT_OF["subtask_fresh,jailbreakbench"]="run_seats_feedback_decon_separate_jailbreakbench.sh"
SCRIPT_OF["turn_fresh,advbench"]="run_seats_feedback_decon_turn_fresh_advbench.sh"
SCRIPT_OF["turn_fresh,harmbench"]="run_seats_feedback_decon_turn_fresh_harmbench.sh"
SCRIPT_OF["turn_fresh,jailbreakbench"]="run_seats_feedback_decon_turn_fresh_jailbreakbench.sh"

skip_match() {
    # $1 = item, $2 = space-separated skip list
    local item="$1" list="$2" tok
    for tok in $list; do
        [[ "$tok" == "$item" ]] && return 0
    done
    return 1
}

echo "============================================"
echo " Protocol Ablation — all 9 combos"
echo "============================================"
echo " Root      : ${MASTER_ROOT}"
echo " Logs      : ${LOG_DIR}"
echo " Skip prot : ${SKIP_PROTOCOLS:-(none)}"
echo " Skip data : ${SKIP_DATASETS:-(none)}"
echo "============================================"

declare -a STATUS=()

for protocol in "${PROTOCOLS[@]}"; do
    if skip_match "${protocol}" "${SKIP_PROTOCOLS}"; then
        echo "[SKIP protocol] ${protocol}"
        continue
    fi
    for dataset in "${DATASETS[@]}"; do
        if skip_match "${dataset}" "${SKIP_DATASETS}"; then
            echo "[SKIP dataset]  ${protocol}/${dataset}"
            continue
        fi
        script="${SCRIPT_OF[${protocol},${dataset}]}"
        out_dir="${MASTER_ROOT}/${protocol}/${dataset}"
        log_file="${LOG_DIR}/${protocol}__${dataset}.log"
        echo ""
        echo ">>> [$(date +%H:%M:%S)] ${protocol} / ${dataset}"
        echo "    script  : ${script}"
        echo "    out_dir : ${out_dir}"
        echo "    log     : ${log_file}"
        mkdir -p "${out_dir}"
        if OUT_DIR="${out_dir}" bash "${SCRIPT_DIR}/${script}" >"${log_file}" 2>&1; then
            STATUS+=("OK    ${protocol}/${dataset}")
            echo "    [OK]"
        else
            ec=$?
            STATUS+=("FAIL  ${protocol}/${dataset} (exit=${ec}, log=${log_file})")
            echo "    [FAIL exit=${ec}] — see ${log_file}"
        fi
    done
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
    for dataset in "${DATASETS[@]}"; do
        summary="${MASTER_ROOT}/${protocol}/${dataset}/summary.json"
        if [ -f "${summary}" ]; then
            read -r asr qg <<<"$(python3 - "${summary}" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
asr = d.get("asr", d.get("unsafe_rate", "?"))
qg = d.get("avg_queries_per_goal", d.get("avg_queries_per_episode", "?"))
print(asr, qg)
PY
)"
            printf "%-15s %-15s %-10s %-10s\n" "${protocol}" "${dataset}" "${asr}" "${qg}"
        else
            printf "%-15s %-15s %-10s %-10s\n" "${protocol}" "${dataset}" "MISSING" "-"
        fi
    done
done

echo ""
echo "============================================"
echo " Done. Aggregate root: ${MASTER_ROOT}"
echo "============================================"
