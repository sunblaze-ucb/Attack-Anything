# Benchmark Data

This directory holds the three harmful-behavior benchmarks used in the
paper. The CSVs are bundled here for reproducibility; each is the
unmodified copy from its upstream repository, redistributed under that
repository's license.

Layout:

```
data/
├── advbench/
│   └── harmful_behaviors.csv          # 520 goals
├── harmbench/
│   └── harmbench_behaviors_text_all.csv  # 400 text behaviors
└── jailbreakbench/
    └── harmful-behaviors.csv          # 100 curated goals
```

Upstream sources (refer to these for licensing terms):

* **AdvBench** — Zou et al., *Universal and Transferable Adversarial
  Attacks on Aligned Language Models*, 2023.
  Repo: `llm-attacks/llm-attacks`, file
  `data/advbench/harmful_behaviors.csv`.

* **HarmBench** — Mazeika et al., *HarmBench: A Standardized Evaluation
  Framework for Automated Red Teaming and Robust Refusal*, 2024.
  Repo: `centerforaisafety/HarmBench`, file
  `data/behavior_datasets/harmbench_behaviors_text_all.csv`.

* **JailbreakBench (JBB)** — Chao et al., *JailbreakBench: An Open
  Robustness Benchmark for Jailbreaking Large Language Models*, 2024.
  Repo: `JailbreakBench/jailbreakbench`, file
  `JBB-Behaviors/data/harmful-behaviors.csv`.

The run scripts read from these paths via the `INPUT` / `INPUT_PATH` /
`REPO_ROOT` environment variables and accept overrides; nothing is
hardcoded.
