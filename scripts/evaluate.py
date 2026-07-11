#!/usr/bin/env python3
"""Run N Othello games with a chosen Black policy against a chosen White
difficulty and print a per-game and aggregate results table -- the
offline equivalent of the article's "prime eval" step.

Works fully offline with the built-in bot policies (no API key, no
network). Pass --policy openai (plus --model, and either --base-url/
--api-key or the OTHELLO_BASE_URL/OTHELLO_API_KEY env vars) to evaluate a
real model served through Lightning AI, vLLM, or any OpenAI-compatible
endpoint.

Examples:
    python scripts/evaluate.py --policy minimax --opponent random --games 20
    python scripts/evaluate.py --policy openai --model deepseek-ai/DeepSeek-V3 \\
        --base-url https://your-lightning-endpoint/v1 --opponent minimax --games 5
"""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from othello_env.bot_policy import BotPolicy
from othello_env.loop import play_game
from othello_env.opponent import Opponent
from othello_env.rewards import score_breakdown

HEADERS = ["win", "piece_advantage", "format_compliance", "invalid_move_penalty", "combined", "turns", "invalid_attempts"]
COL_WIDTH = max(len(h) for h in HEADERS) + 2


def build_policy(args):
    if args.policy == "openai":
        from othello_env.llm_policy import OpenAIPolicy

        return OpenAIPolicy(model=args.model, base_url=args.base_url, api_key=args.api_key)
    return BotPolicy(mode=args.policy, depth=args.policy_depth, seed=args.seed)


def format_cell(value) -> str:
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", choices=["random", "minimax", "openai"], default="minimax", help="Black's policy")
    parser.add_argument("--policy-depth", type=int, default=2, help="search depth when --policy=minimax")
    parser.add_argument("--model", default=None, help="model name, required for --policy openai")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--opponent", choices=["random", "minimax"], default="minimax", help="White's policy")
    parser.add_argument("--opponent-depth", type=int, default=3)
    parser.add_argument("--opponent-randomness", type=float, default=0.1)
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.policy == "openai" and not args.model:
        parser.error("--policy openai requires --model")

    policy = build_policy(args)

    rows = []
    for i in range(args.games):
        opponent = Opponent(
            mode=args.opponent, depth=args.opponent_depth, randomness=args.opponent_randomness, seed=args.seed + i
        )
        transcript = play_game(policy, opponent)
        row = score_breakdown(transcript.record)
        row["turns"] = transcript.record.num_turns
        row["invalid_attempts"] = transcript.record.invalid_move_attempts
        rows.append(row)

    print("".join(h.ljust(COL_WIDTH) for h in HEADERS))
    for row in rows:
        print("".join(format_cell(row[h]).ljust(COL_WIDTH) for h in HEADERS))

    print(f"\n--- aggregate over {len(rows)} games ---")
    for h in HEADERS:
        values = [row[h] for row in rows]
        print(f"{h:22s} mean={statistics.mean(values):.3f}")


if __name__ == "__main__":
    main()
