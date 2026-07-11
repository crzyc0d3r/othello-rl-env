import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from othello_env.game import BLACK, WHITE, initial_board
from othello_env.rewards import (
    INVALID_MOVE_PENALTY_CAP,
    GameRecord,
    combined_reward,
    format_compliance_reward,
    invalid_move_penalty,
    piece_advantage_reward,
    score_breakdown,
    win_reward,
)


def board_with_score(black: int, white: int) -> list[list[str]]:
    board = [row[:] for row in initial_board()]
    flat = []
    for r in range(8):
        for c in range(8):
            flat.append((r, c))
    idx = 0
    board = [["."] * 8 for _ in range(8)]
    for _ in range(black):
        r, c = flat[idx]
        board[r][c] = BLACK
        idx += 1
    for _ in range(white):
        r, c = flat[idx]
        board[r][c] = WHITE
        idx += 1
    return board


class TestRewardFunctions(unittest.TestCase):
    def test_win_reward(self):
        self.assertEqual(win_reward(GameRecord(final_board=board_with_score(40, 24))), 1.0)
        self.assertEqual(win_reward(GameRecord(final_board=board_with_score(24, 40))), 0.0)
        self.assertEqual(win_reward(GameRecord(final_board=board_with_score(32, 32))), 0.0)

    def test_piece_advantage_range_and_sign(self):
        adv = piece_advantage_reward(GameRecord(final_board=board_with_score(40, 24)))
        self.assertAlmostEqual(adv, 16 / 64)
        self.assertGreater(adv, 0)
        loss_adv = piece_advantage_reward(GameRecord(final_board=board_with_score(24, 40)))
        self.assertLess(loss_adv, 0)
        self.assertGreaterEqual(adv, -1.0)
        self.assertLessEqual(adv, 1.0)

    def test_format_compliance_reward(self):
        record = GameRecord(final_board=board_with_score(32, 32), num_turns=10, well_formatted_turns=7)
        self.assertAlmostEqual(format_compliance_reward(record), 0.7)

    def test_format_compliance_zero_turns_is_zero(self):
        record = GameRecord(final_board=board_with_score(32, 32), num_turns=0)
        self.assertEqual(format_compliance_reward(record), 0.0)

    def test_invalid_move_penalty_is_capped(self):
        record = GameRecord(final_board=board_with_score(32, 32), invalid_move_attempts=100)
        self.assertEqual(invalid_move_penalty(record), -INVALID_MOVE_PENALTY_CAP)

    def test_invalid_move_penalty_below_cap(self):
        record = GameRecord(final_board=board_with_score(32, 32), invalid_move_attempts=1)
        self.assertLess(invalid_move_penalty(record), 0)
        self.assertGreater(invalid_move_penalty(record), -INVALID_MOVE_PENALTY_CAP)

    def test_combined_reward_is_weighted_sum(self):
        record = GameRecord(
            final_board=board_with_score(40, 24), num_turns=10, well_formatted_turns=10, invalid_move_attempts=0
        )
        breakdown = score_breakdown(record)
        expected = breakdown["win"] * 1.0 + breakdown["piece_advantage"] * 0.5 + breakdown["format_compliance"] * 0.1
        self.assertAlmostEqual(combined_reward(record), expected)
        self.assertAlmostEqual(breakdown["combined"], combined_reward(record))


if __name__ == "__main__":
    unittest.main()
