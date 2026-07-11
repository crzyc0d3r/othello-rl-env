"""Turns board state into the plain-text observation the model reads, and
back again. This text is the ONLY channel of information between the
environment and the LLM -- "the board, the score, and the list of valid
moves are the entire state. Everything the model knows about the game
comes from this text."
"""
from __future__ import annotations

from .game import BLACK, EMPTY, WHITE, Move, move_to_algebraic, score, valid_moves

SYSTEM_PROMPT = """You are playing Othello (Reversi) as Black (B) against a built-in engine playing White (W).

Board coordinates use algebraic notation: columns a-h (left to right), rows 1-8 (top to bottom), e.g. "e3".
A disc you place traps every straight-line run (horizontal, vertical, or diagonal) of opposing discs it \
closes off between your new disc and another one of your discs; every trapped disc flips to your color. \
You must play one of the listed valid moves -- if you have none, you pass automatically.

On every turn, respond with your reasoning in a <think>...</think> block, followed by your chosen move in \
a <move>...</move> tag, e.g.:

<think>e3 flips two discs and stays off the edge, d3 gives White a corner next turn, so e3 is safer.</think>
<move>e3</move>

Only ever output ONE move per reply. If your move is invalid you will be told why and asked to try again."""


def render_board(board) -> str:
    header = "  " + " ".join(chr(ord("a") + c) for c in range(8))
    lines = [header]
    for r in range(8):
        lines.append(f"{r + 1} " + " ".join(board[r]))
    return "\n".join(lines)


def render_state(board, player: str, moves: list[Move] | None = None) -> str:
    if moves is None:
        moves = valid_moves(board, player)
    black_count, white_count = score(board)
    move_list = ", ".join(move_to_algebraic(m) for m in moves) if moves else "(none -- you must pass)"
    turn_label = "Black (you)" if player == BLACK else "White (engine)"
    return (
        f"{render_board(board)}\n\n"
        f"Score -- Black: {black_count}, White: {white_count}\n"
        f"To move: {turn_label}\n"
        f"Valid moves: {move_list}"
    )


def parse_board(text: str) -> list[list[str]]:
    """Inverse of render_board: reconstruct an 8x8 board from its rendered text.

    Scans for 8 lines shaped like a board row ("3 . . . W B . . .",  i.e. a
    leading row number 1-8 followed by exactly 8 cell characters) and
    raises ValueError if it can't find exactly one row per number 1-8.
    Used by ``bot_policy.BotPolicy`` so bot policies only ever see the same
    text a real model would.
    """
    rows: dict[int, list[str]] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 9 or not parts[0].isdigit():
            continue
        row_num = int(parts[0])
        cells = parts[1:]
        if 1 <= row_num <= 8 and all(c in (BLACK, WHITE, EMPTY) for c in cells):
            rows[row_num] = cells
    if len(rows) != 8:
        raise ValueError("Could not parse an 8x8 board out of the given text")
    return [rows[n] for n in range(1, 9)]
