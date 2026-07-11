"""Plays one full game between a pluggable Black ``policy`` and the
built-in White ``Opponent``, producing a transcript and a ``GameRecord``.
Shared by the CLI demo, the evaluation script, and the self-play data
generator so all three exercise exactly the same rules and turn format.

A ``Policy`` is any callable ``(messages) -> str`` where ``messages`` is
the running OpenAI-style chat history (list of ``{"role", "content"}``
dicts) -- ``bot_policy.BotPolicy`` and ``llm_policy.OpenAIPolicy`` both
implement it, and it's exactly what a real model-serving client expects.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .game import BLACK, WHITE, GameState, move_to_algebraic
from .opponent import Opponent
from .parsing import is_well_formatted, parse_move
from .rendering import SYSTEM_PROMPT, render_state
from .rewards import GameRecord

MAX_RETRIES_PER_TURN = 3

Policy = Callable[[list[dict[str, str]]], str]


@dataclass
class TurnLog:
    observation: str
    reply: str
    move: str | None
    valid: bool


@dataclass
class GameTranscript:
    turns: list[TurnLog] = field(default_factory=list)
    messages: list[dict[str, str]] = field(default_factory=list)
    record: GameRecord = field(default=None)  # type: ignore[assignment]


def play_game(policy: Policy, opponent: Opponent, max_black_turns: int = 40) -> GameTranscript:
    """Play until the game ends or Black has taken ``max_black_turns`` turns.

    Design choice beyond what the article spells out: if a policy still
    hasn't produced a valid, well-formed move after ``MAX_RETRIES_PER_TURN``
    attempts, its turn is forfeited by auto-playing the first legal move,
    so a broken policy can never hang the loop -- the game always
    terminates. That forfeit is counted the same as any other invalid
    attempt for reward purposes.
    """
    state = GameState()
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    transcript = GameTranscript(messages=messages)
    record = GameRecord(final_board=state.board)

    black_turns = 0
    while not state.done() and black_turns < max_black_turns:
        if state.current_player == WHITE:
            white_moves = state.legal_moves()
            state.play(opponent.choose_move(state.board, WHITE) if white_moves else None)
            continue

        legal = state.legal_moves()
        if not legal:
            state.play(None)
            continue

        observation = render_state(state.board, BLACK, legal)
        messages.append({"role": "user", "content": observation})

        applied = False
        for _attempt in range(MAX_RETRIES_PER_TURN):
            reply = policy(messages)
            messages.append({"role": "assistant", "content": reply})
            if is_well_formatted(reply):
                record.well_formatted_turns += 1
            move = parse_move(reply)
            if move is not None and move in legal:
                transcript.turns.append(TurnLog(observation, reply, move_to_algebraic(move), True))
                state.play(move)
                applied = True
                break
            record.invalid_move_attempts += 1
            transcript.turns.append(TurnLog(observation, reply, None, False))
            options = ", ".join(move_to_algebraic(m) for m in legal)
            messages.append({"role": "user", "content": f"That move was invalid. Choose one of: {options}."})

        if not applied:
            state.play(legal[0])  # forfeit -- see docstring

        black_turns += 1
        record.num_turns += 1

    record.final_board = state.board
    transcript.record = record
    return transcript
