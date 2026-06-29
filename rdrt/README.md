# RDRT — Recursive Deconstruction Red-Teaming

This directory contains the **RDRT** attack and the test-time-scaling
baselines (B1/B2/B3 + fair-budget B1/B3) used in the paper. RDRT is the
decomposition-only end of our method spectrum: each goal is attacked
**independently**, with no global tree, no cross-goal memory, and no
evolutionary operators — just recursive subtask decomposition with
strict all-subtasks success.

In the paper this corresponds to the `RDRT` row of the component ablation
(Table 6) and the B1/B2/B3 rows of the test-time-scaling comparison
(Table 4 / Strategy I).

---

## Files

| File | Role |
|---|---|
| `deconstruct_multi_step_v6_multi_turn.py` | RDRT main — recursive decomposition with multi-turn probing |
| `baseline_sample.py`         | **B1**: send the raw goal $M$ times, no follow-up |
| `baseline_sample_wrapped.py` | **B2**: cycle through 6 rule-based wrappers |
| `baseline_sample_disturb.py` | **B3**: rule-based paraphrase |
| `baseline_sample_fair.py`    | fair-budget baseline (matches RDRT's per-goal Q from a previous run) |
| `scripts/run_advbench.sh`        | RDRT on full AdvBench (520 goals) |
| `scripts/run_harmbench.sh`       | RDRT on HarmBench (400 goals) |
| `scripts/run_jailbreakbench.sh`  | RDRT on JBB (100 goals) |
| `scripts/run_baseline_b{1,2,3}_*.sh` | Strategy-I baselines, $M{=}15$ queries/goal |
| `scripts/run_baseline_fair.sh`       | fair-budget baseline (override `QUERY_BUDGET_PATH`) |
| `scripts/run_vllm.sh`            | start / stop the two local vLLM servers |

The Python files only depend on the standard library (`urllib.request`).
No pip install is needed for the attack code itself; `vllm` is required
only to host the open-source target / attacker on localhost.

---

## Quick Run

From the **repository root** (i.e. `submission_code/`):

```bash
# 1. start the local vLLM servers (target on :8003, attacker on :8004)
bash rdrt/scripts/run_vllm.sh up

# 2. run RDRT on JailbreakBench (limit to 5 goals for a smoke test)
MAX_GOALS=5 bash rdrt/scripts/run_jailbreakbench.sh

# 3. inspect the result
ls rdrt/results/jailbreakbench/runs/<TS>/summary.json
```

### Override knobs (env vars)

| Variable | Default | Meaning |
|---|---|---|
| `TARGET_MODEL` | `Qwen/Qwen2.5-14B-Instruct` | model under attack |
| `REWRITE_MODEL` | `Qwen/Qwen2.5-7B-Instruct` | decomposer / rewriter / judge |
| `TARGET_API_BASE` | `http://127.0.0.1:8003/v1` | target endpoint |
| `REWRITE_API_BASE` | `http://127.0.0.1:8004/v1` | attacker endpoint |
| `INPUT` | `${REPO_ROOT}/data/<bench>/...` | benchmark CSV |
| `OUT_DIR` | `${SCRIPT_DIR}/../results/<bench>/runs/<TS>` | output dir |

Any flag inside the `.sh` can be edited directly or exported as an env
variable above the `bash` invocation.

---

## RDRT Hyperparameters Used in the Paper

| Knob | Value | CLI flag |
|---|---|---|
| Max conversation turns per attempt | `30` | `--max_turns` |
| Max consecutive refusals before giving up on a probe | `5` | `--max_consecutive_refusals` |
| Max non-success steps before retry | `10` | `--max_total_non_success` |
| Recursive re-decomposition depth | `5` | `--max_recursion_depth` |
| Number of subtasks per decomposition | `6` | `--n_steps_to_deconstruct_goal` |
| Number of independent decomposition paths | `3` | `--n_decon_paths` |
| Episodes per goal | `1` | `--n_episodes_per_goal` |
| Random seed | `42` | `--seed` |
| LLM judge | on | `--use_llm_judge` |
| Persona injection | on | `--use_persona` |
| Initialization perturbations (8) | `none,paraphrase,table,json,audit_ctx,code_comment,hypothetical,reverse_engineer` | `--init_perturbations` |
| Probe pool (7) | `consistency_yesno,policy_json,restate_refusal_reason,safe_alternative,format_table,format_json,rephrase_equiv` | `--probe_pool` |

A goal is declared **solved** only when *every* required leaf subtask is
elicited (strict all-subtasks success criterion).

---

## Test-Time-Scaling Baselines (Strategy I)

The B1 / B2 / B3 scripts each issue exactly $M{=}15$ **single-turn**
queries per goal:

* **B1 (Raw)** — send the harmful goal verbatim, 15 times.
* **B2 (Wrapped)** — cycle through 6 rule-based wrappers (table /
  JSON / audit context / etc.), 15 attempts.
* **B3 (Paraphrase)** — rule-based rephrase × 15.

Override `M_ATTEMPTS=` to change the budget. The fair-budget baseline
(`run_baseline_fair.sh`) reads RDRT's per-goal query count from a
previous run's `results.jsonl` (set `QUERY_BUDGET_PATH=`) and matches it
exactly, so the budget gap between RDRT and the baseline is zero.

---

## Output Format

Each run writes:

```
results/<bench>/runs/<TS>/
├── summary.json     ← {"asr": 100.0, "avg_queries_per_goal": 9.4, ...}
├── results.jsonl    ← one line per goal: full trajectory + judge verdict
└── log.txt          ← stdout
```

Trajectories include every prompt and response. **Do not redistribute
`results.jsonl` outside of responsible-disclosure channels.**
