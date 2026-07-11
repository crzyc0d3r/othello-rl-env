"""The four reward signals from the article -- win, piece advantage, format
compliance, and a capped invalid-move penalty -- plus their weighted
combination. Pure functions over a small ``GameRecord``, with no
dependency on any RL framework, so they're unit-testable standalone and
reusable from both ``verifiers_env.py`` and the offline evaluation/data
scripts.

Why four signals instead of one win/loss bit: early in training most
games are losses, and to a pure win/loss reward they all look identical,
so the model has no gradient to climb. Piece advantage separates a close
loss from a blowout, format compliance is weighted low so clean tags
never outweigh good play, and the invalid-move penalty is capped so one
broken game can't drown out everything else the model did right.
"""
from __future__ import annotations

from dataclasses import dataclass

from .game import score as board_score

INVALID_MOVE_PENALTY_PER_MISS = 0.25
INVALID_MOVE_PENALTY_CAP = 1.0


@dataclass
class GameRecord:
    """Everything the reward functions need from one finished (or in-progress) game."""

    final_board: list[list[str]]
    num_turns: int = 0
    well_formatted_turns: int = 0
    invalid_move_attempts: int = 0

    def black_white(self) -> tuple[int, int]:
        return board_score(self.final_board)


def win_reward(record: GameRecord) -> float:
    """1.0 if Black wins, 0.0 for a draw or loss -- the simplest possible signal."""
    black, white = record.black_white()
    return 1.0 if black > white else 0.0


def piece_advantage_reward(record: GameRecord) -> float:
    """(black - white) / 64, in [-1, 1]. A gradient before the model starts winning outright."""
    black, white = record.black_white()
    return (black - white) / 64.0


def format_compliance_reward(record: GameRecord) -> float:
    """Fraction of turns that included a <think> block and a parseable <move>."""
    if record.num_turns == 0:
        return 0.0
    return record.well_formatted_turns / record.num_turns


def invalid_move_penalty(record: GameRecord) -> float:
    """Negative, capped penalty for moves rejected as illegal and retried."""
    penalty = record.invalid_move_attempts * INVALID_MOVE_PENALTY_PER_MISS
    return -min(penalty, INVALID_MOVE_PENALTY_CAP)


# name -> (function, weight). Win dominates, piece advantage gives partial
# credit, format compliance is low-weight, and the invalid-move penalty is
# capped rather than dominant -- matches the article's "four signals
# combine into one score" description.
REWARD_FUNCS = {
    "win": win_reward,
    "piece_advantage": piece_advantage_reward,
    "format_compliance": format_compliance_reward,
    "invalid_move_penalty": invalid_move_penalty,
}

REWARD_WEIGHTS: dict[str, float] = {
    "win": 1.0,
    "piece_advantage": 0.5,
    "format_compliance": 0.1,
    "invalid_move_penalty": 1.0,
}


def combined_reward(record: GameRecord) -> float:
    """Weighted sum of all four signals -- the final score reported per game."""
    return sum(REWARD_WEIGHTS[name] * fn(record) for name, fn in REWARD_FUNCS.items())


def score_breakdown(record: GameRecord) -> dict[str, float]:
    """Every component reward plus the combined total, for eval tables / reports."""
    breakdown = {name: fn(record) for name, fn in REWARD_FUNCS.items()}
    breakdown["combined"] = combined_reward(record)
    return breakdown
