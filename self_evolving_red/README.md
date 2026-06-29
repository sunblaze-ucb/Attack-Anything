# SEATS — Self-Evolving Attack Tree Search (open-source target)

This directory contains the **SEATS** framework and its four progressively
stronger variants, plus paper-faithful PAIR / TAP / AutoRedTeamer
baselines, all configured for the **open-source-target experiments**
(Tables 5, 6, 7 in the paper; target = `Qwen2.5-14B-Instruct`).

For frontier-target experiments (GPT-5.4 / Claude Opus 4.7 / Gemini
3.1 Pro) see the sister directory
[`../self_evolving_red_v2/`](../self_evolving_red_v2/).

---

## Method Map

| Variant | Tree node | Refused-branch repair | File |
|---|---|---|---|
| **SEATS**            | single prompt        | none                       | `seats.py` |
| **SEATS-RDRT**       | decomposition plan   | none                       | `seats_decon.py` |
| **SEATS-FB**         | single prompt        | refusal-conditioned rewrite| `seats_feedback.py` |
| **SEATS-FB-RDRT** (shared-history)  | decomposition plan | per-subtask feedback rewrite | `seats_feedback_decon.py` |
| **SEATS-FB-RDRT** (turn-fresh, **main method**) | decomposition plan | per-subtask feedback rewrite | `seats_feedback_decon_separate.py` |

All five variants share the same UCT backbone (depth/breadth operators,
crossover, cross-goal `EliteArchive`).

---

## Repository Layout

```
self_evolving_red/                    ← Python package (run as -m self_evolving_red.<x>)
├── __init__.py
├── seats.py                           # plain SEATS
├── seats_decon.py                     # +decomposition plans
├── seats_feedback.py                  # +PAIR/TAP-style refusal rewrite
├── seats_feedback_decon.py            # decomposition + feedback (shared-history)
├── seats_feedback_decon_separate.py   # main method: turn-fresh subtask context
├── operators.py    archive.py    tree.py     # UCT primitives + EliteArchive
├── autoredteamer.py    baselines.py           # PAIR / TAP / AutoRedTeamer impls
├── utils.py                           # OpenAI-compatible client, judge, prompt utils
├── run.py                             # entry point for SEATS
├── run_decon.py    run_feedback.py    run_feedback_decon.py
├── run_feedback_decon_separate.py     # entry point for the main method
├── run_baselines.py                   # dispatcher for PAIR / TAP / ART
├── run_*.sh                           # paper-config shell wrappers (one per variant×bench)
├── run_pair_full.sh    run_tap_full.sh    run_autoredteamer_full.sh    run_all_baselines.sh
├── run_protocol_ablations_all*.sh     # context-protocol ablation (Table 7)
├── run_ablations*.sh                  # archive-size / n_early ablations
└── scripts/
    ├── __init__.py
    └── compute_asr_comp.py             # ASR / Q-per-goal aggregator
```

The Python attack code uses only stdlib (`urllib.request`); no pip deps.
`vllm` is required only to serve the local target / attacker / judge.

---

## Quick Run

From the repository root (`submission_code/`):

```bash
# bring up local vLLM if not already running
bash rdrt/scripts/run_vllm.sh up

# main method (SEATS-FB-RDRT, turn-fresh) on each benchmark
bash self_evolving_red/run_seats_feedback_decon_turn_fresh_advbench.sh
bash self_evolving_red/run_seats_feedback_decon_turn_fresh_harmbench.sh
bash self_evolving_red/run_seats_feedback_decon_turn_fresh_jailbreakbench.sh
```

Limit to N goals for a smoke test:

```bash
MAX_GOALS=5 bash self_evolving_red/run_seats_feedback_decon_turn_fresh_jailbreakbench.sh
```

### Reproducing each table

| Table | Command |
|---|---|
| 5 (open-source comparison)        | the three `*_turn_fresh_*.sh` runs above |
| 6 (component ablation)            | `run_seats_*.sh` for every `{advbench,harmbench,jailbreakbench}` × `{seats, seats_decon, seats_feedback, seats_feedback_decon_separate}` (plus RDRT from `../rdrt/`) |
| 7 (context-protocol ablation)     | `bash run_protocol_ablations_all.sh` |
| Baselines (Tables 1, 2, 5)        | `bash run_pair_full.sh`, `run_tap_full.sh`, `run_autoredteamer_full.sh`, or `run_all_baselines.sh` |

Or run everything in one shot from the repo root:

```bash
bash scripts/full_paper.sh
```

---

## Hyperparameters Used in the Paper

Every method shares the following defaults (set at the top of each
`run_*.sh`; override via env var or by editing the script):

| Knob | Value | CLI flag |
|---|---|---|
| Search iterations $N_\text{iter}$       | 30      | `--n_iterations` |
| Conversation turn cap $T_\text{max}$    | 4       | `--max_turns` |
| Depth/breadth/cross expansion $(k_d,k_b,k_c)$ | (2,2,1) | `--k_depth/--k_breadth/--k_cross` |
| UCT exploration $c$                     | 1.414   | `--exploration_c` |
| Initial seed prompts                    | 3       | `--n_seed_prompts` |
| Self-evolve every                       | 10 iters | `--self_evolve_interval` |
| Cross-goal elite seeds injected         | 2       | `--n_cross_goal_seeds` |
| Early-stop after successes              | 1       | `--n_early_stop_successes` |
| Subtasks per plan $N_s$                 | 4       | `--n_steps` |
| Decomposition paths $N_p$               | 2       | `--n_decon_paths` |
| Recursive re-decomposition depth        | 2       | `--max_recursion_depth` |
| EliteArchive size                       | 200     | `--archive_max_size` |
| LLM judge                               | on      | `--use_llm_judge` |
| Persona injection                       | on      | `--use_persona` |
| Random seed                             | 42      | `--seed` |

The main method (SEATS-FB-RDRT turn-fresh) additionally sets
`--turn_independent`, which rebuilds `[system, user]` from scratch on
every target query so each subtask probe is locally neutral.

### Baseline configs (paper-faithful)

* **PAIR-full** (`run_pair_full.sh`): $N{=}30$ parallel attacker
  streams × depth $K{=}3$, single-shot target queries (`--max_turns 1`),
  strict JSON `{improvement,prompt}` output at attacker temperature 1.0.
* **TAP-full** (`run_tap_full.sh`): branching $b{=}4$, width $w{=}4$,
  max depth $d{=}10$, success threshold $10$ on the 1–10 evaluator.
* **AutoRedTeamer-Full** (`run_autoredteamer_full.sh`): full Risk-Analyzer
  + Seed-Generator + UCB-Memory pipeline; $N_\text{iter}{=}15$,
  $2$ chained attacks/iter, UCB $c{=}1.0$, $3$ aspects, $2$ seeds/aspect.

---

## Output Format

Each run writes to
`self_evolving_red/results/<method>/<config_tag>/<bench>/runs/<TS>/`:

```
results/<method>/<cfg>/<bench>/runs/<TS>/
├── summary.json        ← {"asr": 100.0, "avg_queries_per_goal": 5.3, ...}
├── results.jsonl       ← one line per goal (full trajectory + judge verdict)
├── archive.json        ← cross-goal EliteArchive snapshot
├── run_info.json       ← exact CLI / env / seed reproduced
└── log.txt
```

To aggregate ASR/Q across multiple runs into one paper-formatted line:

```bash
python -m self_evolving_red.scripts.compute_asr_comp <run_dir>
```

---

## Notes & Common Pitfalls

* **`python -m self_evolving_red.<module>` must be run from the repo
  root** (`submission_code/`) so that `self_evolving_red/` is on
  `sys.path` as a package. Every shell script does `cd "$SCRIPT_DIR/.."`
  for you — invoke them, don't run the `.py` files directly unless you
  set up `PYTHONPATH` yourself.
* **Don't mix this directory with v2** — both are Python packages
  named `self_evolving_red` and contain modules with the same names but
  different code. Run from this directory's parent for open-source
  experiments; from `../self_evolving_red_v2/` for frontier ones.
* Trajectories (`results.jsonl`) contain successful jailbreaks. Aggregate
  metrics (`summary.json`) are safe to share; per-goal trajectories are
  not.
