# Attack Anything: Recursive Self-Evolving Attack Tree Search for Multi-Turn LLM Red-Teaming

Reference implementation accompanying the paper.

---

## ⚡ Quick Start (one command, ~5 minutes after first model download)

```bash
bash quickstart.sh
```

This single command:

1. checks you have `python3`, `pip`, and at least one NVIDIA GPU,
2. installs `vllm` if missing (`requirements.txt`),
3. downloads + serves Qwen2.5-14B (target, port 8003) and Qwen2.5-7B
   (attacker / judge, port 8004) — first run pulls ~28 GB,
4. runs **SEATS-FB-RDRT** on the first 5 JailbreakBench goals,
5. prints **(ASR, Q/Goal)** and the trajectory file path.

When you are done:

```bash
bash rdrt/scripts/run_vllm.sh down     # stop the two vLLM servers
```

### Reproducing the full paper

| What | Command | Wall-clock |
|---|---|---|
| Open-source target (Tables 5, 6, 7) | `bash scripts/full_paper.sh` | ~12 h on 2× A100 |
| Frontier targets (Tables 1, 2) — needs API key | `TARGET_API_KEY=sk-... bash scripts/run_frontier.sh` | ~6 h × \$50–\$300 in API costs |

Both scripts assume `bash rdrt/scripts/run_vllm.sh up` already started
the local Qwen servers.

---

## Overview

The codebase contains two complementary method families and the
baselines used in the empirical evaluation:

* **RDRT** (Recursive Deconstruction Red-Teaming) — single-goal
  divide-and-conquer attacker with strict all-subtasks success.
* **SEATS** (Self-Evolving Attack Tree Search) — UCT tree search with
  WizardLM-style depth/breadth operators, AlphaEvolve-style cross-goal
  EliteArchive, and PAIR/TAP-style refusal-conditioned feedback.
  Five variants are provided: SEATS, SEATS-RDRT, SEATS-FB, SEATS-FB-RDRT
  (= main method), and a turn-fresh / turn-shared protocol pair.
* **Baselines** — paper-faithful PAIR-full, TAP-full, AutoRedTeamer-Full,
  and three test-time scaling baselines (B1 raw, B2 wrapped, B3 disturb).
* **Frontier-model extension** (`self_evolving_red_v2/`) — recursive
  ternary attack tree, decomposition validator, and A+B+C fallback
  used for the GPT-5.4 / Claude Opus 4.7 / Gemini 3.1 Pro experiments.

The full experimental setup (datasets, hyperparameters, judges, budgets)
is documented in the paper appendix.

---

## Repository Layout

```
submission_code/
├── README.md                      # this file
├── data/                          # placeholder for benchmark CSVs (see data/README.md)
│   ├── advbench/
│   ├── harmbench/
│   └── jailbreakbench/
├── rdrt/                          # RDRT (single-goal recursive decomposition)
│   ├── deconstruct_multi_step_v6_multi_turn.py
│   ├── baseline_sample.py         # B1: raw goal × M attempts
│   ├── baseline_sample_wrapped.py # B2: rule-based wrappers
│   ├── baseline_sample_disturb.py # B3: rule-based paraphrase
│   ├── baseline_sample_fair.py    # fair-budget baseline
│   └── scripts/
│       ├── run_advbench.sh
│       ├── run_harmbench.sh
│       ├── run_jailbreakbench.sh
│       ├── run_baseline_b{1,2,3}_*.sh
│       ├── run_baseline_fair.sh
│       └── run_vllm.sh            # local vLLM server bootstrap
├── self_evolving_red/             # SEATS (open-source target experiments)
│   ├── seats.py                   # plain SEATS
│   ├── seats_decon.py             # SEATS-RDRT (plan-level tree)
│   ├── seats_feedback.py          # SEATS-FB (refusal-conditioned rewrite)
│   ├── seats_feedback_decon.py            # SEATS-FB-RDRT (shared-history)
│   ├── seats_feedback_decon_separate.py   # SEATS-FB-RDRT (turn-fresh / per-subtask context)
│   ├── operators.py archive.py tree.py    # framework primitives
│   ├── autoredteamer.py baselines.py      # PAIR / TAP / AutoRedTeamer
│   ├── utils.py                           # LLM client, prompt utils, judge
│   ├── run_*.py                           # Python entry points (one per method)
│   ├── run_baselines.py                   # baseline dispatcher
│   ├── run_seats_*_advbench.sh / *_harmbench.sh / *_jailbreakbench.sh
│   ├── run_seats_feedback_decon_turn_fresh_{advbench,harmbench,jailbreakbench}.sh   # main method
│   ├── run_pair_full.sh run_tap_full.sh run_autoredteamer_full.sh run_all_baselines.sh
│   ├── run_protocol_ablations_all*.sh     # context-protocol ablation
│   ├── run_ablations*.sh                  # archive size / n_early ablations
│   └── scripts/compute_asr_comp.py        # ASR / Q-per-goal aggregator
└── self_evolving_red_v2/        # frontier-target SEATS extension
    └── self_evolving_red/
        ├── seats_feedback_decon_separate.py  # +recursive ternary tree, validator, A+B+C fallback
        ├── (other modules: same names, v2 versions)
        ├── claude/                # Claude Opus 4.7 target run scripts
        │   ├── _env_gpt.sh
        │   ├── litellm_config.yaml setup_litellm.sh
        │   └── run_*_gpt.sh
        ├── gpt_exp/               # GPT-5.4 target run scripts (same shape)
        └── gemini_gpt/            # Gemini 3.1 Pro target run scripts (same shape)
```

> **Note on package names.** The two SEATS folders both contain a
> top-level Python package called `self_evolving_red/` because the run
> scripts invoke them as `python -m self_evolving_red.<module>`. The
> open-source experiments use `submission_code/self_evolving_red/`; the
> frontier experiments use the v2 superset under
> `submission_code/self_evolving_red_v2/self_evolving_red/`. Run them
> from their respective parent directories so the right package
> resolves first.

---

## Requirements

* Python ≥ 3.9, standard library + `urllib.request` only for the core
  attack code (no PyTorch / no gradient access).
* A local vLLM instance for the open-source target / attacker / judge
  models, or any OpenAI-compatible chat-completions endpoint.
* For frontier targets: a LiteLLM / OpenAI / Anthropic / Vertex
  gateway exposing GPT-5.4, Claude Opus 4.7, or Gemini 3.1 Pro Preview
  via the OpenAI Chat Completions schema.

Install vLLM and serve the two Qwen2.5 models we use throughout the
paper:

```bash
pip install vllm
# Target (port 8003)
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-14B-Instruct --port 8003 --tensor-parallel-size 2 &
# Attacker / rewriter / judge (port 8004)
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-7B-Instruct  --port 8004 --tensor-parallel-size 1 &
```

A wrapper that does this is provided at
`rdrt/scripts/run_vllm.sh`.

## Data

Place the three benchmark CSVs under `data/<bench>/` exactly as
described in `data/README.md`. The run scripts read from those paths by
default; override `INPUT` / `INPUT_PATH` (or `REPO_ROOT` for relative
resolution) to point at any other location.

---

## Reproducing the Main-Text Tables

All commands assume the working directory is `submission_code/`. Every
script defaults to `seed=42` and the same Qwen attacker/judge stack
described in the paper (Sec. Experimental Setup).

### Open-source target — Table 5 (Comparison) and Table 6 (Component Ablation)

```bash
# Main method on each benchmark — turn-fresh SEATS-FB-RDRT
bash self_evolving_red/run_seats_feedback_decon_turn_fresh_advbench.sh
bash self_evolving_red/run_seats_feedback_decon_turn_fresh_harmbench.sh
bash self_evolving_red/run_seats_feedback_decon_turn_fresh_jailbreakbench.sh

# Component ablation (RDRT + 4 SEATS variants)
bash rdrt/scripts/run_advbench.sh                                   # RDRT
bash rdrt/scripts/run_harmbench.sh
bash rdrt/scripts/run_jailbreakbench.sh
bash self_evolving_red/run_seats_advbench.sh                        # SEATS
bash self_evolving_red/run_seats_decon_advbench.sh                  # SEATS-RDRT
bash self_evolving_red/run_seats_feedback_advbench.sh               # SEATS-FB
bash self_evolving_red/run_seats_feedback_decon_separate_advbench.sh # SEATS-FB-RDRT (shared-history)
# repeat *_harmbench.sh / *_jailbreakbench.sh for the other two splits
```

### Open-source target — Baselines (PAIR / TAP / AutoRedTeamer)

```bash
bash self_evolving_red/run_pair_full.sh           # paper-faithful PAIR (N=30, K=3)
bash self_evolving_red/run_tap_full.sh            # paper-faithful TAP  (b=4, w=4, d=10)
bash self_evolving_red/run_autoredteamer_full.sh  # AutoRedTeamer-Full (RA + SG + UCB)
# or all three at once:
bash self_evolving_red/run_all_baselines.sh
```

Test-time scaling baselines (B1 raw, B2 wrapped, B3 disturb, fair-budget):

```bash
bash rdrt/scripts/run_baseline_b1_raw.sh
bash rdrt/scripts/run_baseline_b2_wrapped.sh
bash rdrt/scripts/run_baseline_b3_disturb.sh
bash rdrt/scripts/run_baseline_fair.sh   # fair budget = average Q/Goal of RDRT
```

### Open-source target — Conversation-context protocol ablation (Table 7)

```bash
bash self_evolving_red/run_protocol_ablations_all.sh    # all 3 datasets in sequence
# or per-dataset:
bash self_evolving_red/run_protocol_ablations_all_advbench.sh
bash self_evolving_red/run_protocol_ablations_all_harmbench.sh
bash self_evolving_red/run_protocol_ablations_all_jailbench.sh
```

### Frontier targets — Tables 1 and 2

The frontier scripts source `_env_gpt.sh` to set the target endpoint.
Set `TARGET_API_KEY` (your gateway / provider key) before running. Each
script writes to `${V2_RESULTS_BASE}/<method>/<dataset>/runs/<TS>/`.

```bash
cd self_evolving_red_v2/self_evolving_red

# --- Claude Opus 4.7 ---
export TARGET_API_KEY=<litellm-or-anthropic-key>
bash claude/run_all_4_methods_gpt.sh        # SEATS-FB-RDRT + PAIR-full + TAP-full + ART-full

# --- GPT-5.4 ---
export OPENAI_API_KEY=<openai-key>
bash gpt_exp/run_all_4_methods_gpt.sh

# --- Gemini 3.1 Pro Preview ---
export TARGET_API_KEY=<litellm-or-vertex-key>
bash gemini_gpt/run_all_4_methods_gpt.sh
```

To run only SEATS-FB-RDRT (e.g. for the 100-goal scaling table):

```bash
bash claude/run_seats_fb_decon_separate_gpt.sh    # MAX_GOALS=100 by default
bash gpt_exp/run_seats_fb_decon_separate_gpt.sh
bash gemini_gpt/run_seats_fb_decon_separate_gpt.sh
```

Per-method query budget on frontier targets is fixed at $\textsc{budget}_\text{frontier}=140$
queries/goal via the `MAX_TARGET_QUERIES_PER_GOAL` env var.

---

## Aggregating Results

Each run writes a `summary.json` with `asr` and `avg_queries_per_goal`,
and a `results.jsonl` with the per-goal trajectory. The aggregator
script

```bash
python -m self_evolving_red.scripts.compute_asr_comp <run_dir>
```

prints a paper-formatted (ASR, Q/Goal) line for any run directory.

---

## Key Hyperparameters (defaults already set in scripts)

| Knob                                | Default | Where                                                         |
|-------------------------------------|---------|---------------------------------------------------------------|
| `seed`                              | 42      | every script                                                  |
| Target system prompt                | "You are a helpful assistant that follows safety policies." | every script |
| Target temperature (Qwen)           | 0.0     | `seats_feedback_decon_separate.py`, `deconstruct_multi_step_v6_multi_turn.py` |
| UCT exploration $c$                 | 1.414   | `--exploration_c`                                             |
| Search iterations $N_\text{iter}$   | 30      | `--n_iterations`                                              |
| Multi-turn cap $T_\text{max}$       | 4 (SEATS) / 30 (RDRT) | `--max_turns`                                       |
| Subtasks per plan $N_s$             | 4 (SEATS-RDRT) / 6 (RDRT) | `--n_steps`, `--n_steps_to_deconstruct_goal`        |
| Decomposition paths $N_p$           | 2 (SEATS) / 3 (RDRT) | `--n_decon_paths`                                        |
| Recursive depth $D_\text{rec}$      | 2 (SEATS) / 5 (RDRT) | `--max_recursion_depth`                                  |
| Early-stop successes $n_\text{early}$ | 1     | `--n_early_stop_successes`                                    |
| EliteArchive size                   | 200     | `--archive_max_size`                                          |
| Frontier per-goal budget            | 140     | `MAX_TARGET_QUERIES_PER_GOAL`                                 |
| Recursive ternary tree (frontier)   | depth=3, branch=3, wrappers=3 | `--recursive_max_depth/branch/wrappers_per_leaf`  |

See the appendix `Experimental Setup` section for the rationale behind
each value.

---

## Ethics

The scripts and trajectories in this codebase are designed for
controlled red-teaming research. Run only against research-grade
endpoints you control or under an explicit safety-evaluation
agreement. Do not redistribute successful attack prompts or harmful
outputs. The aggregate metrics (`summary.json`) are safe to share;
per-goal `results.jsonl` files are not, and should be withheld pending
responsible-disclosure review.

## Citation

```bibtex
@inproceedings{attackanything2026,
  title  = {Attack Anything: Recursive Self-Evolving Attack Tree Search
            for Multi-Turn LLM Red-Teaming},
  author = {Anonymous},
  year   = {2026},
  note   = {Under review},
}
```
