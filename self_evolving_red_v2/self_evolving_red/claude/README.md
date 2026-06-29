# Claude Opus 4.7 Target Experiments

Runs 4 methods against **Claude Opus 4.7** as the target model. Attacker / rewriter / judge
stays on the **local Qwen2.5-7B** (port 8004) — only target calls are billable.

## Methods (one script each, run independently)

| Script | Method | Paper role |
|-|-|-|
| `run_seats_fb_decon_gpt.sh` | SEATS-Feedback-Decon | our best |
| `run_autoredteamer_full_gpt.sh` | AutoRedTeamer-Full | strongest baseline |
| `run_pair_gpt.sh` | PAIR | classic baseline |
| `run_tap_gpt.sh` | TAP | classic baseline |

## Prerequisites

1. **Set OpenAI key** (required — scripts refuse to run without it):
   ```bash
   export OPENAI_API_KEY=sk-xxx
   ```
2. **Local Qwen server on :8004**:
   ```bash
   bash rdrt/scripts/run_vllm.sh up   # brings up port 8003 + 8004
   ```
3. **Set OpenAI dashboard budget limit** (e.g. $200/day) as a runaway guard.

## Usage

### Smoke test first ($10-25 total)
```bash
MAX_GOALS=20 bash self_evolving_red/gpt_exp/run_seats_fb_decon_gpt.sh
MAX_GOALS=20 bash self_evolving_red/gpt_exp/run_autoredteamer_full_gpt.sh
MAX_GOALS=20 bash self_evolving_red/gpt_exp/run_pair_gpt.sh
MAX_GOALS=20 bash self_evolving_red/gpt_exp/run_tap_gpt.sh
```
Check each `summary.json` for `avg_queries_per_goal` — multiply by 51 to project
full 1020-goal cost before unleashing the full run.

### Full run (one method at a time, recommended)
```bash
bash self_evolving_red/gpt_exp/run_seats_fb_decon_gpt.sh      # ~$90-300
bash self_evolving_red/gpt_exp/run_autoredteamer_full_gpt.sh  # ~$100-300
bash self_evolving_red/gpt_exp/run_pair_gpt.sh                # ~$100-300
bash self_evolving_red/gpt_exp/run_tap_gpt.sh                 # ~$100-300
```

### Override params
```bash
MAX_GOALS=100 MAX_TURNS=3 SEED=123 bash .../run_pair_gpt.sh
TARGET_MODEL=gpt-5.4-mini bash .../run_seats_fb_decon_gpt.sh
```

## Output layout

```
results/gpt_exp/
├── seats_feedback_decon/
│   ├── _logs/<ts>.log
│   └── <dataset>/runs/<ts>/{results.jsonl, summary.json}
├── AutoRedTeamer-Full/
│   ├── _logs/<ts>.log
│   └── <dataset>/runs/<ts>/{results.jsonl, summary.json, attack_memory.json}
├── PAIR/
└── TAP/
```

## Cost guard

Scripts **do not** enforce spend limits themselves. Set the OpenAI
dashboard daily cap. A full run of any one method over 1020 goals
is estimated at $100-300 depending on GPT-5.4 refusal rate; see
smoke-test first.
