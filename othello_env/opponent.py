"""The built-in engine that plays White.

Two modes, matching the article's description:

- ``random``: picks uniformly among the legal moves.
- ``minimax``: alpha-beta search that scores each resulting position on
  corner control, static positional weight, and mobility, then plays the
  move with the best worst-case outcome. ``depth=3`` looks three plies
  ahead (White's reply, Black's best answer, White's follow-up).

A ``randomness`` parameter controls how often White ignores the search
and plays a uniformly random legal move instead -- lower randomness means
more consistent, more punishing play. Everything is drawn from a
``random.Random(seed)`` owned by the ``Opponent`` instance, so a fixed
seed reproduces the exact same sequence of White replies to a given
sequence of Black moves (the article's "same position always produces the
same response").
"""
from __future__ import annotations

import random

from .game import WHITE, Move, apply_move, opponent_of, valid_moves

# Static positional weights: corners are the most valuable squares (a
# corner disc can never be flipped back), the squares diagonally adjacent
# to a corner ("X-squares") are the most dangerous to occupy early because
# they hand the opponent an easy path to the corner, and edges are good.
_POSITION_WEIGHTS = [
    [120, -20, 20, 5, 5, 20, -20, 120],
    [-20, -40, -5, -5, -5, -5, -40, -20],
    [20, -5, 15, 3, 3, 15, -5, 20],
    [5, -5, 3, 3, 3, 3, -5, 5],
    [5, -5, 3, 3, 3, 3, -5, 5],
    [20, -5, 15, 3, 3, 15, -5, 20],
    [-20, -40, -5, -5, -5, -5, -40, -20],
    [120, -20, 20, 5, 5, 20, -20, 120],
]

CORNERS = [(0, 0), (0, 7), (7, 0), (7, 7)]


def evaluate(board, player: str) -> float:
    """Heuristic value of `board` from `player`'s perspective (higher is better for `player`)."""
    opp = opponent_of(player)

    positional = sum(
        _POSITION_WEIGHTS[r][c] for r in range(8) for c in range(8) if board[r][c] == player
    ) - sum(_POSITION_WEIGHTS[r][c] for r in range(8) for c in range(8) if board[r][c] == opp)

    corner_diff = sum(1 for r, c in CORNERS if board[r][c] == player) - sum(
        1 for r, c in CORNERS if board[r][c] == opp
    )

    mobility_diff = len(valid_moves(board, player)) - len(valid_moves(board, opp))

    return positional + 25.0 * corner_diff + 2.0 * mobility_diff


def _minimax(board, player: str, root_player: str, depth: int, alpha: float, beta: float) -> float:
    moves = valid_moves(board, player)
    opp = opponent_of(player)
    if depth == 0 or (not moves and not valid_moves(board, opp)):
        return evaluate(board, root_player)
    if not moves:
        return _minimax(board, opp, root_player, depth - 1, alpha, beta)

    maximizing = player == root_player
    best = float("-inf") if maximizing else float("inf")
    for move in moves:
        child = apply_move(board, player, move)
        value = _minimax(child, opp, root_player, depth - 1, alpha, beta)
        if maximizing:
            best = max(best, value)
            alpha = max(alpha, best)
        else:
            best = min(best, value)
            beta = min(beta, best)
        if beta <= alpha:
            break
    return best


def best_move(board, player: str, depth: int = 3) -> Move:
    """Depth-`depth` alpha-beta search; ties broken by board order for determinism."""
    moves = valid_moves(board, player)
    if not moves:
        raise ValueError("No legal moves available")
    opp = opponent_of(player)
    best_score = float("-inf")
    chosen = moves[0]
    for move in moves:
        child = apply_move(board, player, move)
        value = _minimax(child, opp, player, depth - 1, float("-inf"), float("inf"))
        if value > best_score:
            best_score = value
            chosen = move
    return chosen


class Opponent:
    """White's move policy: seeded minimax (with optional randomness) or pure random."""

    def __init__(self, mode: str = "minimax", depth: int = 3, randomness: float = 0.1, seed: int = 0):
        if mode not in ("minimax", "random"):
            raise ValueError("mode must be 'minimax' or 'random'")
        self.mode = mode
        self.depth = depth
        self.randomness = randomness
        self.seed = seed
        self._rng = random.Random(seed)

    def choose_move(self, board, player: str = WHITE) -> Move:
        moves = valid_moves(board, player)
        if not moves:
            raise ValueError("No legal moves available")
        if self.mode == "random" or self._rng.random() < self.randomness:
            return self._rng.choice(moves)
        return best_move(board, player, depth=self.depth)
