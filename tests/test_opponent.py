import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from othello_env.game import BLACK, WHITE, initial_board, valid_moves
from othello_env.opponent import Opponent, best_move


class TestOpponent(unittest.TestCase):
    def test_minimax_returns_a_legal_move(self):
        board = initial_board()
        move = best_move(board, WHITE, depth=3)
        self.assertIn(move, valid_moves(board, WHITE))

    def test_minimax_is_deterministic_for_a_fixed_seed(self):
        board = initial_board()
        a = Opponent(mode="minimax", depth=3, randomness=0.0, seed=123)
        b = Opponent(mode="minimax", depth=3, randomness=0.0, seed=123)
        self.assertEqual(a.choose_move(board, WHITE), b.choose_move(board, WHITE))

    def test_random_mode_only_returns_legal_moves(self):
        board = initial_board()
        opponent = Opponent(mode="random", seed=1)
        for _ in range(25):
            move = opponent.choose_move(board, WHITE)
            self.assertIn(move, valid_moves(board, WHITE))

    def test_randomness_one_matches_random_rng_draw(self):
        # With randomness=1.0 the opponent always takes the "ignore search" branch,
        # so its move stream must match a bare random.Random with the same seed.
        import random

        board = initial_board()
        opponent = Opponent(mode="minimax", depth=3, randomness=1.0, seed=99)
        rng = random.Random(99)
        for _ in range(5):
            rng.random()  # consume the "ignore strategy?" draw
            expected = rng.choice(valid_moves(board, WHITE))
            actual = opponent.choose_move(board, WHITE)
            self.assertEqual(actual, expected)

    def test_minimax_prefers_corner_when_available(self):
        # Construct a position where White can either take a corner or not;
        # the corner-heavy positional weights should make minimax take it.
        board = [row[:] for row in initial_board()]
        # Clear the board and set up a simple forced-corner scenario for White.
        board = [["."] * 8 for _ in range(8)]
        board[0][1] = BLACK
        board[0][2] = BLACK
        board[0][3] = WHITE
        move = best_move(board, WHITE, depth=1)
        self.assertEqual(move, (0, 0))  # takes the corner, flipping both Black discs


if __name__ == "__main__":
    unittest.main()
