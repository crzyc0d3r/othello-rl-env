import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from othello_env.game import (
    BLACK,
    EMPTY,
    WHITE,
    GameState,
    algebraic_to_move,
    apply_move,
    initial_board,
    is_terminal,
    move_to_algebraic,
    score,
    valid_moves,
    winner,
)


class TestBoardBasics(unittest.TestCase):
    def test_initial_board_layout(self):
        board = initial_board()
        self.assertEqual(board[3][3], WHITE)
        self.assertEqual(board[3][4], BLACK)
        self.assertEqual(board[4][3], BLACK)
        self.assertEqual(board[4][4], WHITE)
        self.assertEqual(score(board), (2, 2))

    def test_initial_valid_moves_for_black(self):
        board = initial_board()
        moves = valid_moves(board, BLACK)
        # Standard Othello opening: exactly 4 legal moves for Black.
        self.assertEqual(len(moves), 4)
        for move in moves:
            self.assertGreater(len(apply_move(board, BLACK, move)), 0)

    def test_apply_move_flips_expected_discs(self):
        board = initial_board()
        # d3 (col 3, row 2) flips the White disc at d4 (col 3, row 3).
        move = algebraic_to_move("d3")
        new_board = apply_move(board, BLACK, move)
        self.assertEqual(new_board[2][3], BLACK)
        self.assertEqual(new_board[3][3], BLACK)  # flipped from White
        self.assertEqual(score(new_board), (4, 1))

    def test_apply_move_raises_on_illegal_move(self):
        board = initial_board()
        with self.assertRaises(ValueError):
            apply_move(board, BLACK, (0, 0))

    def test_algebraic_round_trip(self):
        for row in range(8):
            for col in range(8):
                move = (row, col)
                self.assertEqual(algebraic_to_move(move_to_algebraic(move)), move)

    def test_algebraic_parsing_rejects_garbage(self):
        for bad in ["", "z9", "a0", "9a", "aa", "e"]:
            self.assertIsNone(algebraic_to_move(bad))

    def test_is_terminal_on_full_board(self):
        full = [[BLACK] * 8 for _ in range(8)]
        self.assertTrue(is_terminal(full))
        self.assertEqual(winner(full), BLACK)

    def test_is_terminal_false_when_moves_remain(self):
        self.assertFalse(is_terminal(initial_board()))


class TestGameState(unittest.TestCase):
    def test_pass_only_allowed_without_legal_moves(self):
        state = GameState()
        with self.assertRaises(ValueError):
            state.play(None)  # Black has legal moves at the start

    def test_illegal_move_raises(self):
        state = GameState()
        with self.assertRaises(ValueError):
            state.play((0, 0))

    def test_full_random_self_play_terminates(self):
        rng = random.Random(42)
        state = GameState()
        safety_cap = 200
        steps = 0
        while not state.done() and steps < safety_cap:
            legal = state.legal_moves()
            state.play(rng.choice(legal) if legal else None)
            steps += 1
        self.assertTrue(state.done())
        black, white, win = state.result()
        self.assertEqual(black + white, sum(1 for r in state.board for c in r if c != EMPTY))
        self.assertLessEqual(black + white, 64)
        if win is not None:
            self.assertIn(win, (BLACK, WHITE))

    def test_many_random_games_all_terminate(self):
        for seed in range(15):
            rng = random.Random(seed)
            state = GameState()
            steps = 0
            while not state.done() and steps < 200:
                legal = state.legal_moves()
                state.play(rng.choice(legal) if legal else None)
                steps += 1
            self.assertTrue(state.done(), f"seed {seed} did not terminate")


if __name__ == "__main__":
    unittest.main()
