#!/usr/bin/env python3
"""Self-play data generation: have a policy play N games and write the
full chat transcripts to JSONL, filtered to wins and draws by default --
per the article, "filter it down to wins and draws before training on it,
so you're not teaching the model your strongest player's mistakes
alongside its format."

Examples:
    python scripts/generate_data.py --policy minimax --games 200 --out games.jsonl
    python scripts/generate_data.py --policy openai --model <name> --base-url <url> --games 50 --out games.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from othello_env.bot_policy import BotPolicy
from othello_env.loop import play_game
from othello_env.opponent import Opponent
from othello_env.rewards import combined_reward


def build_policy(args):
    if args.policy == "openai":
        from othello_env.llm_policy import OpenAIPolicy

        return OpenAIPolicy(model=args.model, base_url=args.base_url, api_key=args.api_key)
    return BotPolicy(mode=args.policy, depth=args.policy_depth, seed=args.seed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", choices=["random", "minimax", "openai"], default="minimax")
    parser.add_argument("--policy-depth", type=int, default=2)
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--opponent", choices=["random", "minimax"], default="minimax")
    parser.add_argument("--opponent-depth", type=int, default=3)
    parser.add_argument("--opponent-randomness", type=float, default=0.1)
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="games.jsonl")
    parser.add_argument("--keep-losses", action="store_true", help="skip the win/draw filter")
    args = parser.parse_args()

    if args.policy == "openai" and not args.model:
        parser.error("--policy openai requires --model")

    policy = build_policy(args)
    kept = 0
    with open(args.out, "w") as f:
        for i in range(args.games):
            opponent = Opponent(
                mode=args.opponent, depth=args.opponent_depth, randomness=args.opponent_randomness, seed=args.seed + i
            )
            transcript = play_game(policy, opponent)
            black, white = transcript.record.black_white()
            result = "win" if black > white else "loss" if black < white else "draw"
            if not args.keep_losses and result == "loss":
                continue
            record = {
                "game_index": i,
                "messages": transcript.messages,
                "result": result,
                "black_score": black,
                "white_score": white,
                "reward": combined_reward(transcript.record),
            }
            f.write(json.dumps(record) + "\n")
            kept += 1

    print(f"Wrote {kept}/{args.games} games to {args.out} (filtered to win/draw: {not args.keep_losses})")


if __name__ == "__main__":
    main()
