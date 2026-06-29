#!/usr/bin/env bash
# Reproduce all open-source-target tables from the paper, in sequence.
# Assumes vLLM is already up (run rdrt/scripts/run_vllm.sh up).
#
# Roughly:
#   * Table 5 (open-source comparison)         : SEATS-FB-RDRT × 3 benches
#   * Table 6 (component ablation)             : 5 method variants × 3 benches
#   * Table 7 (context-protocol ablation)      : shared-history vs turn-fresh × 3 benches
#   * Baselines                                : PAIR-full / TAP-full / AutoRedTeamer-Full × 3 benches
#
# Wall-clock on a 2× A100 / 1× H100 node: ~12 hours total.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

run() { echo ""; echo "===== $* ====="; bash "$@"; }

# Table 5 — main method (turn-fresh SEATS-FB-RDRT) on all three benchmarks
run self_evolving_red/run_seats_feedback_decon_turn_fresh_advbench.sh
run self_evolving_red/run_seats_feedback_decon_turn_fresh_harmbench.sh
run self_evolving_red/run_seats_feedback_decon_turn_fresh_jailbreakbench.sh

# Table 6 — component ablation: RDRT, SEATS, SEATS-RDRT, SEATS-FB
for B in advbench harmbench jailbreakbench; do
    run rdrt/scripts/run_${B/jailbreakbench/jailbreakbench}.sh
    run self_evolving_red/run_seats_${B}.sh
    run self_evolving_red/run_seats_decon_${B}.sh
    run self_evolving_red/run_seats_feedback_${B}.sh
    run self_evolving_red/run_seats_feedback_decon_separate_${B}.sh
done

# Table 7 — context-protocol ablation
run self_evolving_red/run_protocol_ablations_all.sh

# Baselines (PAIR-full / TAP-full / AutoRedTeamer-Full × 3 benches)
run self_evolving_red/run_all_baselines.sh

echo ""
echo "[done] Full paper reproduction. Run-level summaries are in"
echo "       self_evolving_red/results/<method>/<bench>/runs/<TS>/summary.json"
