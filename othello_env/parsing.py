"""Extracts and validates the model's chosen move from its raw text reply."""
from __future__ import annotations

import re

from .game import Move, algebraic_to_move

_MOVE_RE = re.compile(r"<move>(.*?)</move>", re.IGNORECASE | re.DOTALL)
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.IGNORECASE | re.DOTALL)


def extract_move_text(reply: str) -> str | None:
    """Contents of the LAST <move>...</move> tag in `reply`, stripped, or None."""
    matches = _MOVE_RE.findall(reply)
    if not matches:
        return None
    return matches[-1].strip()


def has_think_block(reply: str) -> bool:
    return _THINK_RE.search(reply) is not None


def parse_move(reply: str) -> Move | None:
    """Full pipeline: raw reply -> algebraic token -> (row, col), or None if unparsable."""
    move_text = extract_move_text(reply)
    if move_text is None:
        return None
    return algebraic_to_move(move_text)


def is_well_formatted(reply: str) -> bool:
    """True when the reply has both a <think> block and a single parseable <move> tag.

    Backs the low-weight "format compliance" reward -- clean tags matter,
    but never enough to outweigh actually playing well.
    """
    return has_think_block(reply) and parse_move(reply) is not None
