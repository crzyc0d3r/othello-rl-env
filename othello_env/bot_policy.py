"""Reference ``Policy`` implementations that don't call any LLM.

Used to smoke-test the full game loop offline, as a zero-setup demo, and
as an evaluation baseline ("how well does the built-in engine do against
itself?"). ``BotPolicy`` reads the board straight out of the rendered
observation text -- exactly what a real model would see, nothing more --
so running it also exercises the render/parse round-trip.
"""
from __future__ import annotations

from .game import BLACK, move_to_algebraic
from .opponent import Opponent
from .rendering import parse_board


class BotPolicy:
    """Wraps ``Opponent``'s move search as a Black ``Policy``, for tests and demos."""

    def __init__(self, mode: str = "minimax", depth: int = 2, randomness: float = 0.0, seed: int = 0):
        self.chooser = Opponent(mode=mode, depth=depth, randomness=randomness, seed=seed)

    def __call__(self, messages: list[dict[str, str]]) -> str:
        observation = messages[-1]["content"]
        board = parse_board(observation)
        move = self.chooser.choose_move(board, BLACK)
        algebraic = move_to_algebraic(move)
        return (
            f"<think>Reference {self.chooser.mode} policy selects {algebraic}.</think>"
            f"<move>{algebraic}</move>"
        )
