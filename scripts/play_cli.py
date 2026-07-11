#!/usr/bin/env python3
"""Play Othello from the terminal: you vs. the built-in engine, or
engine-vs-engine for a no-input demo. No dependencies beyond the standard
library and this package.

Examples:
    python scripts/play_cli.py                    # you play Black, minimax White
    python scripts/play_cli.py --opponent random   # easier White
    python scripts/play_cli.py --auto              # minimax vs minimax, no stdin needed
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from othello_env.game import BLACK, WHITE, GameState, algebraic_to_move, move_to_algebraic
from othello_env.opponent import Opponent
from othello_env.rendering import render_state


def human_move(state: GameState) -> tuple[int, int]:
    legal = state.legal_moves()
    options = ", ".join(move_to_algebraic(m) for m in legal)
    while True:
        raw = input(f"Your move ({options}): ")
        move = algebraic_to_move(raw)
        if move in legal:
            return move
        print("Invalid move, try again.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--opponent", choices=["random", "minimax"], default="minimax", help="White's policy")
    parser.add_argument("--depth", type=int, default=3, help="minimax search depth for White")
    parser.add_argument("--randomness", type=float, default=0.1, help="chance White ignores search and plays random")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--auto", action="store_true", help="minimax vs minimax, no stdin needed")
    args = parser.parse_args()

    state = GameState()
    white = Opponent(mode=args.opponent, depth=args.depth, randomness=args.randomness, seed=args.seed)
    black_auto = Opponent(mode="minimax", depth=2, randomness=0.0, seed=args.seed + 1) if args.auto else None

    while not state.done():
        legal = state.legal_moves()
        if not legal:
            print(f"{state.current_player} has no legal moves -- passing.")
            state.play(None)
            continue

        print()
        print(render_state(state.board, state.current_player, legal))

        if state.current_player == BLACK:
            move = black_auto.choose_move(state.board, BLACK) if black_auto else human_move(state)
        else:
            move = white.choose_move(state.board, WHITE)
        print(f"{state.current_player} plays {move_to_algebraic(move)}")
        state.play(move)

    black, white_score, win = state.result()
    print()
    print(render_state(state.board, state.current_player))
    print(f"\nGame over. Black: {black}, White: {white_score}. ", end="")
    print("Black wins!" if win == BLACK else "White wins!" if win == WHITE else "Draw.")


if __name__ == "__main__":
    main()
