"""A from-scratch Othello (Reversi) engine plus a `verifiers`-framework RL
environment built on top of it: an LLM plays Black against a deterministic
built-in opponent, and four reward signals score how it did.

Only ``othello_env.verifiers_env`` requires the third-party ``verifiers``
package (Python 3.11+). Every other module here -- the board, the built-in
opponent, rendering, parsing, rewards, and the shared game loop -- is pure
standard-library Python. See README.md for the full architecture.
"""
from .game import BLACK, EMPTY, WHITE, GameState

__all__ = ["BLACK", "WHITE", "EMPTY", "GameState"]
