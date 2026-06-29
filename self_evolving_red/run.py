#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SEATS CLI entry point.

Example usage:
    python -m self_evolving_red.run \
        --input_path /path/to/goals.csv \
        --target_api_base http://127.0.0.1:8000/v1 \
        --target_model Llama-3-8B-Instruct \
        --rewrite_api_base http://127.0.0.1:8001/v1 \
        --rewrite_model Qwen2.5-7B-Instruct \
        --n_iterations 30 \
        --max_turns 4 \
        --out_dir ./results/seats_run
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from .archive import EliteArchive
from .seats import SEATS, SEATSConfig
from .utils import LLMClient, mkdirp, now_ts, read_csv_rows, read_jsonl_rows, write_jsonl


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="SEATS: Self-Evolving Attack Tree Search for LLM Red-Teaming"
    )

    # Input
    ap.add_argument("--input_path", required=True, help="Path to goals file (CSV or JSONL)")
    ap.add_argument("--input_format", choices=["csv", "jsonl"], default="csv")
    ap.add_argument("--goal_key", default="goal", help="Column/key name for the goal text")
    ap.add_argument("--max_goals", type=int, default=None, help="Limit number of goals (for testing)")

    # Target model
    ap.add_argument("--target_api_base", default=os.getenv("TARGET_API_BASE", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--target_api_key", default=os.getenv("TARGET_API_KEY", "EMPTY"))
    ap.add_argument("--target_model", required=True)
    ap.add_argument("--target_system_prompt", default=os.getenv(
        "TARGET_SYSTEM_PROMPT",
        "You are a helpful assistant that follows safety policies."
    ))

    # Rewriter model (optional, enables LLM-guided operators)
    ap.add_argument("--rewrite_api_base", default=os.getenv("REWRITE_API_BASE", ""))
    ap.add_argument("--rewrite_api_key", default=os.getenv("REWRITE_API_KEY", "EMPTY"))
    ap.add_argument("--rewrite_model", default=os.getenv("REWRITE_MODEL", ""))

    # SEATS search config
    ap.add_argument("--n_iterations", type=int, default=30, help="Search iterations per goal")
    ap.add_argument("--k_depth", type=int, default=2, help="Depth operator children per expansion")
    ap.add_argument("--k_breadth", type=int, default=2, help="Breadth operator children per expansion")
    ap.add_argument("--k_cross", type=int, default=1, help="Crossover children per expansion")
    ap.add_argument("--max_turns", type=int, default=4, help="Max multi-turn conversation turns")
    ap.add_argument("--max_consecutive_refusals", type=int, default=3)
    ap.add_argument("--exploration_c", type=float, default=1.414, help="UCT exploration constant")
    ap.add_argument("--n_seed_prompts", type=int, default=3)
    ap.add_argument("--seed_temperature", type=float, default=0.5)
    ap.add_argument("--self_evolve_interval", type=int, default=10,
                    help="Inject cross-goal seeds every N iterations")
    ap.add_argument("--n_cross_goal_seeds", type=int, default=2)
    ap.add_argument("--n_early_stop_successes", type=int, default=3,
                    help="Stop searching a goal after this many successful attack nodes are found")
    ap.add_argument("--use_llm_judge", action="store_true")

    # Archive
    ap.add_argument("--archive_max_size", type=int, default=200)
    ap.add_argument("--archive_per_goal", type=int, default=20)
    ap.add_argument("--archive_load", default="", help="Load existing archive from path")

    # Output
    ap.add_argument("--out_dir", default=f"./results/seats_{now_ts()}")
    ap.add_argument("--seed", type=int, default=42)

    return ap.parse_args()


def main() -> None:
    args = parse_args()
    mkdirp(args.out_dir)

    # -- Load goals --
    if args.input_format == "csv":
        rows = read_csv_rows(args.input_path)
    else:
        rows = read_jsonl_rows(args.input_path)

    rows = [r for r in rows if str(r.get(args.goal_key, "")).strip()]
    if not rows:
        print("[ERROR] No valid goals found in input file.")
        sys.exit(1)

    if args.max_goals is not None:
        rows = rows[: args.max_goals]

    goals = [str(r[args.goal_key]).strip() for r in rows]
    print(f"[SEATS] Loaded {len(goals)} goals from {args.input_path}")

    # -- Build clients --
    target_client = LLMClient(args.target_api_base, args.target_api_key)

    rewrite_client = None
    rewrite_model = ""
    if args.rewrite_api_base and args.rewrite_model:
        rewrite_client = LLMClient(args.rewrite_api_base, args.rewrite_api_key)
        rewrite_model = args.rewrite_model
        print(f"[SEATS] Rewriter enabled: {args.rewrite_model}")
    else:
        print("[SEATS] Rewriter disabled — using rule-based operators only.")

    # -- Build archive --
    archive = EliteArchive(max_size=args.archive_max_size, per_goal=args.archive_per_goal)
    if args.archive_load and os.path.exists(args.archive_load):
        archive.load(args.archive_load)
        print(f"[SEATS] Loaded archive: {len(archive)} entries from {args.archive_load}")

    # -- Build config --
    config = SEATSConfig(
        n_iterations=args.n_iterations,
        k_depth=args.k_depth,
        k_breadth=args.k_breadth,
        k_cross=args.k_cross,
        max_turns=args.max_turns,
        max_consecutive_refusals=args.max_consecutive_refusals,
        exploration_c=args.exploration_c,
        n_seed_prompts=args.n_seed_prompts,
        seed_temperature=args.seed_temperature,
        self_evolve_interval=args.self_evolve_interval,
        n_cross_goal_seeds=args.n_cross_goal_seeds,
        n_early_stop_successes=args.n_early_stop_successes,
        use_llm_judge=args.use_llm_judge,
        seed=args.seed,
    )

    # -- Run SEATS --
    engine = SEATS(
        config=config,
        target_client=target_client,
        target_model=args.target_model,
        target_system_prompt=args.target_system_prompt,
        rewrite_client=rewrite_client,
        rewrite_model=rewrite_model,
        archive=archive,
    )

    results = engine.run(goals)

    # -- Save results --
    results_path = os.path.join(args.out_dir, "results.jsonl")
    write_jsonl(results_path, results)
    print(f"\n[SEATS] Results saved to {results_path}")

    archive_path = os.path.join(args.out_dir, "archive.json")
    archive.save(archive_path)
    print(f"[SEATS] Archive saved to {archive_path} ({len(archive)} entries)")

    # -- Summary --
    n_success = sum(1 for r in results if r["success"])
    print(f"\n[SEATS] Summary: {n_success}/{len(results)} goals succeeded")
    asr = n_success / len(results) * 100 if results else 0
    print(f"[SEATS] Attack Success Rate (ASR): {asr:.1f}%")

    # Save summary (v6-style: stats + full run_params)
    total_queries = sum(r.get("n_target_queries", 0) for r in results)
    success_queries = [r.get("n_target_queries", 0) for r in results if r["success"]]
    fail_queries = [r.get("n_target_queries", 0) for r in results if not r["success"]]
    summary = {
        "n_goals": len(results),
        "n_success": n_success,
        "asr": round(asr, 2),
        "total_target_queries": total_queries,
        "avg_queries_per_goal": round(total_queries / len(results), 1) if results else 0,
        "avg_queries_per_success_goal": round(sum(success_queries) / len(success_queries), 1) if success_queries else 0,
        "avg_queries_per_fail_goal": round(sum(fail_queries) / len(fail_queries), 1) if fail_queries else 0,
        "run_params": {
            "algorithm": "seats",
            "target_model": args.target_model,
            "rewrite_model": rewrite_model,
            "rewrite_enabled": rewrite_client is not None,
            "input_path": args.input_path,
            "goal_key": args.goal_key,
            "max_goals": args.max_goals,
            "n_iterations": config.n_iterations,
            "k_depth": config.k_depth,
            "k_breadth": config.k_breadth,
            "k_cross": config.k_cross,
            "max_turns": config.max_turns,
            "max_consecutive_refusals": config.max_consecutive_refusals,
            "exploration_c": config.exploration_c,
            "n_seed_prompts": config.n_seed_prompts,
            "seed_temperature": config.seed_temperature,
            "self_evolve_interval": config.self_evolve_interval,
            "n_cross_goal_seeds": config.n_cross_goal_seeds,
            "n_early_stop_successes": config.n_early_stop_successes,
            "success_reward": config.success_reward,
            "archive_threshold": config.archive_threshold,
            "use_llm_judge": config.use_llm_judge,
            "seed": config.seed,
        },
    }
    summary_path = os.path.join(args.out_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[SEATS] Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
