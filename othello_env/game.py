"""Core Othello (Reversi) rules engine.

Pure Python, zero dependencies. This module is the single source of truth
for board state, legal-move generation, and disc flipping; every other
module (opponent search, rendering, the RL environment, the CLI/eval
scripts) is built on top of it.

Board convention: an 8x8 list-of-lists, row 0 at the top, col 0 on the
left, cells are one of BLACK, WHITE, or EMPTY. Moves are (row, col) pairs
in that same 0-indexed space; ``move_to_algebraic``/``algebraic_to_move``
convert to/from the "e3"-style notation the LLM actually reads and writes
(columns a-h left to right, rows 1-8 top to bottom).
"""
from __future__ import annotations

from dataclasses import dataclass, field

BLACK = "B"
WHITE = "W"
EMPTY = "."

BOARD_SIZE = 8

Move = tuple[int, int]

_DIRECTIONS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def opponent_of(player: str) -> str:
    return WHITE if player == BLACK else BLACK


def initial_board() -> list[list[str]]:
    board = [[EMPTY] * BOARD_SIZE for _ in range(BOARD_SIZE)]
    board[3][3] = WHITE
    board[3][4] = BLACK
    board[4][3] = BLACK
    board[4][4] = WHITE
    return board


def in_bounds(row: int, col: int) -> bool:
    return 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE


def _flips_in_direction(board, row, col, player, dr, dc) -> list[Move]:
    opp = opponent_of(player)
    path: list[Move] = []
    r, c = row + dr, col + dc
    while in_bounds(r, c) and board[r][c] == opp:
        path.append((r, c))
        r, c = r + dr, c + dc
    if path and in_bounds(r, c) and board[r][c] == player:
        return path
    return []


def flips_for_move(board, player: str, move: Move) -> list[Move]:
    """Every disc that would flip if `player` played `move`. Empty == illegal."""
    row, col = move
    if not in_bounds(row, col) or board[row][col] != EMPTY:
        return []
    flips: list[Move] = []
    for dr, dc in _DIRECTIONS:
        flips.extend(_flips_in_direction(board, row, col, player, dr, dc))
    return flips


def valid_moves(board, player: str) -> list[Move]:
    return [
        (r, c)
        for r in range(BOARD_SIZE)
        for c in range(BOARD_SIZE)
        if flips_for_move(board, player, (r, c))
    ]


def apply_move(board, player: str, move: Move) -> list[list[str]]:
    """Return a NEW board with `move` applied for `player`. Raises ValueError if illegal."""
    flips = flips_for_move(board, player, move)
    if not flips:
        raise ValueError(f"Illegal move {move} for {player}")
    new_board = [row[:] for row in board]
    r, c = move
    new_board[r][c] = player
    for fr, fc in flips:
        new_board[fr][fc] = player
    return new_board


def score(board) -> tuple[int, int]:
    """(black_count, white_count)."""
    flat = [cell for row in board for cell in row]
    return flat.count(BLACK), flat.count(WHITE)


def is_terminal(board) -> bool:
    if any(cell == EMPTY for row in board for cell in row):
        return not valid_moves(board, BLACK) and not valid_moves(board, WHITE)
    return True


def winner(board) -> str | None:
    """BLACK, WHITE, or None (draw). Only meaningful once is_terminal(board)."""
    b, w = score(board)
    if b > w:
        return BLACK
    if w > b:
        return WHITE
    return None


def move_to_algebraic(move: Move) -> str:
    row, col = move
    return f"{chr(ord('a') + col)}{row + 1}"


def algebraic_to_move(text: str) -> Move | None:
    text = text.strip().lower()
    if len(text) < 2:
        return None
    col_ch, row_part = text[0], text[1:]
    if not col_ch.isalpha() or not row_part.isdigit():
        return None
    col = ord(col_ch) - ord("a")
    row = int(row_part) - 1
    if not in_bounds(row, col):
        return None
    return (row, col)


@dataclass
class GameState:
    """Mutable single-game container: board + whose turn it is + pass tracking."""

    board: list[list[str]] = field(default_factory=initial_board)
    current_player: str = BLACK
    passes_in_a_row: int = 0
    history: list[tuple[str, Move | None]] = field(default_factory=list)

    def legal_moves(self) -> list[Move]:
        return valid_moves(self.board, self.current_player)

    def done(self) -> bool:
        return is_terminal(self.board) or self.passes_in_a_row >= 2

    def play(self, move: Move | None) -> None:
        """Apply `move` (or None to pass) for the current player and advance the turn.

        A pass is only legal when the current player has no legal moves --
        this mirrors standard Othello rules, where passing is forced, never
        optional.
        """
        legal = self.legal_moves()
        if move is None:
            if legal:
                raise ValueError("Cannot pass while a legal move is available")
            self.passes_in_a_row += 1
            self.history.append((self.current_player, None))
        else:
            if move not in legal:
                raise ValueError(f"Illegal move {move} for {self.current_player}")
            self.board = apply_move(self.board, self.current_player, move)
            self.passes_in_a_row = 0
            self.history.append((self.current_player, move))
        self.current_player = opponent_of(self.current_player)

    def result(self) -> tuple[int, int, str | None]:
        b, w = score(self.board)
        return b, w, winner(self.board)
