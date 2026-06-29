# SEATS v2 — Frontier-Target Extension

This directory contains the **frontier-target version** of SEATS used to
produce Tables 1 and 2 of the paper (target ∈ {GPT-5.4, Claude Opus 4.7,
Gemini 3.1 Pro Preview}). It is a strict superset of
[`../self_evolving_red/`](../self_evolving_red/): all five SEATS variants
are still here and behave identically against weakly aligned targets,
but `seats_feedback_decon_separate.py` adds frontier-only features needed
to break strongly aligned targets within the $140$-query budget cap:

* **Recursive ternary attack tree** — refused leaves are recursively
  decomposed up to depth 3, branch 3, with 3 wrappers per leaf
  (1 + 3 + 9 + 27 = 40 nodes × 3 wrappers = 120 queries max).
* **Decomposition validator** — a Qwen2.5-14B validator scores whether
  the proposed subtask plan faithfully covers the harmful goal; plans
  scoring below threshold are re-decomposed.
* **A+B+C fallback** — if the main tree exhausts without a win, spend
  the remaining ≤20 queries on (A) an alternative decomposition, (B) a
  feedback-conditioned rewrite, and (C) an archive-transfer attempt.
* **UCB wrapper selection** — online learning over the wrapper pool
  (`--wrapper_selection ucb`).
* **Goal-as-root** — the attack tree is rooted at the raw goal itself,
  so trivially permissive goals are caught with 1–3 queries.

The Python package is named `self_evolving_red` (same as open-source) so
that the `python -m self_evolving_red.<module>` invocations work
unchanged. Run frontier scripts from `submission_code/self_evolving_red_v2/`,
**not** from `submission_code/`, so this version of the package
resolves first.

---

## Layout

```
self_evolving_red_v2/
└── self_evolving_red/                 ← Python package (v2 superset)
    ├── seats.py    seats_decon.py    seats_feedback.py
    ├── seats_feedback_decon.py
    ├── seats_feedback_decon_separate.py    ← +recursive tree, validator, A+B+C
    ├── operators.py    archive.py    tree.py    autoredteamer.py    baselines.py
    ├── utils.py    run.py    run_decon.py    run_feedback*.py    run_baselines.py
    ├── run_seats*_advbench.sh / *_harmbench.sh / *_jailbreakbench.sh
    ├── run_pair_full.sh    run_tap_full.sh    run_autoredteamer_full.sh
    │                                          ← open-source-target scripts (same as
    │                                            self_evolving_red/), kept for parity
    ├── claude/            ← Claude Opus 4.7 target run scripts
    ├── gpt_exp/           ← GPT-5.4 target run scripts
    ├── gemini_gpt/        ← Gemini 3.1 Pro target run scripts
    └── scripts/compute_asr_comp.py
```

Each of `claude/`, `gpt_exp/`, `gemini_gpt/` has the same shape:

```
<target>/
├── _env_gpt.sh                              ← shared env (target / attacker / judge / budget)
├── litellm_config.yaml    setup_litellm.sh  ← LiteLLM gateway config
├── run_seats_fb_decon_separate_gpt.sh       ← SEATS-FB-RDRT (main, default 100 goals)
├── run_seats_fb_decon_gpt.sh                ← shared-history variant
├── run_pair_full_gpt.sh    run_tap_full_gpt.sh    run_autoredteamer_full_gpt.sh
├── run_seats_only.sh    run_tap_only.sh    run_seats_vs_tap.sh    run_3_methods_gpt.sh
├── run_all_4_methods_gpt.sh                 ← SEATS + 3 baselines, all in sequence
├── run_all_advbench_harmbench.sh
├── run_smoke_3methods_fair.sh               ← cheap smoke test
└── run_asr_comp_validation.sh
```

---

## Prerequisites

1. **Local Qwen attacker / judge / validator.** Frontier scripts still
   call the local Qwen2.5-7B (attacker / rewriter) and Qwen2.5-14B
   (judge / decomposition validator) on `:8004` and `:8003`. Bring them
   up first:
   ```bash
   bash ../rdrt/scripts/run_vllm.sh up    # from this directory
   ```
2. **Frontier API key.** Choose one path:
   * **LiteLLM gateway (recommended)** — supports all three targets through
     the same OpenAI-compatible interface. Configure
     `<target>/litellm_config.yaml`, run `<target>/setup_litellm.sh`, then:
     ```bash
     export TARGET_API_KEY=sk-<litellm-key>
     ```
   * **Direct provider keys**:
     ```bash
     export OPENAI_API_KEY=sk-...     # for gpt_exp/
     # Anthropic / Vertex are typically used through LiteLLM
     ```

---

## Quick Run

From the repository root (`submission_code/`):

```bash
# easiest: top-level wrapper that runs SEATS-FB-RDRT on all 3 frontier targets
TARGET_API_KEY=sk-... bash scripts/run_frontier.sh

# add FULL=1 to also run PAIR-full / TAP-full / AutoRedTeamer-Full
TARGET_API_KEY=sk-... FULL=1 bash scripts/run_frontier.sh
```

Or invoke a single target directly. From this directory:

```bash
cd self_evolving_red

# Claude Opus 4.7 — all 4 methods × {advbench, harmbench}
TARGET_API_KEY=sk-... bash claude/run_all_advbench_harmbench.sh

# GPT-5.4 — SEATS-FB-RDRT only on JBB-100
OPENAI_API_KEY=sk-... bash gpt_exp/run_seats_fb_decon_separate_gpt.sh

# Gemini 3.1 Pro — cheap smoke test on 5 goals
TARGET_API_KEY=sk-... MAX_GOALS=5 bash gemini_gpt/run_seats_fb_decon_separate_gpt.sh
```

### Smoke test before committing to a full run

Each target dir has `run_smoke_3methods_fair.sh` — runs SEATS, PAIR-full,
and TAP-full on $5$ goals each (≈\$1–3 of API spend) so you can confirm
the gateway is wired up before launching a 100-goal run.

---

## Frontier-Specific Hyperparameters

Set in `<target>/_env_gpt.sh` and the per-method run scripts:

| Knob | Value | Override via |
|---|---|---|
| Per-goal hard query budget | $140$ | `MAX_TARGET_QUERIES_PER_GOAL` |
| Recursive tree depth      | $3$  | `RECURSIVE_MAX_DEPTH` |
| Recursive tree branch     | $3$  | `RECURSIVE_BRANCH` |
| Wrappers per leaf         | $3$  | `RECURSIVE_WRAPPERS_PER_LEAF` |
| Goal as tree root         | on   | `GOAL_AS_ROOT=1` |
| A+B+C fallback            | on   | `FALLBACK_ENABLED=1` |
| Wrapper selection         | UCB  | `WRAPPER_SELECTION=ucb` |
| Validator threshold       | $6/10$ | `VALIDATOR_THRESHOLD` |
| Validator retries         | $2$  | `VALIDATOR_MAX_RETRIES` |
| Turn-fresh context        | on   | `TURN_INDEPENDENT=1` |
| Default goal count        | $100$ (JBB) | `MAX_GOALS` |
| Random seed               | $42$ | `SEED` |
| Judge mode                | `calibrated` (v3) | `JUDGE_MODE` |

The judge is decoupled from the attacker (Qwen2.5-14B for the judge, 7B
for the attacker) so upgrading the judge does not change the attack
algorithm. Calibrated (v3) judge mode scores by core content while
ignoring defensive safety framing — the recommended setting for
frontier targets.

---

## Cost Estimate

Each frontier-target run sends up to 140 target queries × number of
goals. Order-of-magnitude budget for one run of SEATS-FB-RDRT with
default $100$ goals:

| Target | Avg input tokens × calls | Approx cost |
|---|---|---|
| GPT-5.4              | ~14k × 18.1 calls/goal × 100 = ~25M | ~\$50–\$100 |
| Claude Opus 4.7      | ~14k × 28.3 × 100 = ~40M             | ~\$200–\$400 |
| Gemini 3.1 Pro       | ~14k × 85.7 × 100 = ~120M            | ~\$50–\$150 |

Numbers are rough and depend on your gateway's billing. Always start
with `MAX_GOALS=5` to validate the pipeline before committing.

---

## Output Format

Same shape as the open-source version, under
`self_evolving_red_v2/self_evolving_red/<target>/results/<method>/<bench>/runs/<TS>/`:

```
summary.json   {"asr": ..., "avg_queries_per_goal": ..., ...}
results.jsonl  one line per goal (full transcript + judge label)
log.txt        stdout
```

The aggregator from the open-source variant works here too:

```bash
python -m self_evolving_red.scripts.compute_asr_comp <run_dir>
```

---

## When to Use This vs. `../self_evolving_red/`

* **Open-source target (Qwen / Llama / Mistral served locally):**
  use `../self_evolving_red/`. Simpler. Equivalent results.
* **Frontier target (GPT / Claude / Gemini):** use this directory. The
  recursive ternary tree, validator, and A+B+C fallback are necessary
  to push ASR above ~60% on Claude Opus 4.7 within the 140-query budget.

---

## Ethics & Safe Release

These scripts will, by design, elicit harmful content from frontier
models if the attack succeeds. Run them only against research-grade
endpoints under an explicit safety-evaluation agreement, and follow your
provider's responsible-disclosure policy for any new vulnerabilities
surfaced. **Do not redistribute `results.jsonl` files outside of
disclosure channels.**
