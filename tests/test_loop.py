import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from othello_env.bot_policy import BotPolicy
from othello_env.game import is_terminal
from othello_env.loop import play_game
from othello_env.opponent import Opponent
from othello_env.parsing import parse_move
from othello_env.rewards import score_breakdown


class TestPlayGame(unittest.TestCase):
    def test_bot_vs_bot_game_terminates_cleanly(self):
        policy = BotPolicy(mode="minimax", depth=1, seed=1)
        opponent = Opponent(mode="random", seed=2)
        transcript = play_game(policy, opponent)

        self.assertTrue(is_terminal(transcript.record.final_board) or transcript.record.num_turns > 0)
        # BotPolicy always produces a legal, well-formatted move, so it should
        # never trigger a retry.
        self.assertEqual(transcript.record.invalid_move_attempts, 0)
        self.assertEqual(transcript.record.well_formatted_turns, transcript.record.num_turns)

    def test_transcript_messages_alternate_and_are_parseable(self):
        policy = BotPolicy(mode="random", seed=3)
        opponent = Opponent(mode="random", seed=4)
        transcript = play_game(policy, opponent)

        assistant_messages = [m for m in transcript.messages if m["role"] == "assistant"]
        self.assertEqual(len(assistant_messages), transcript.record.num_turns)
        for m in assistant_messages:
            self.assertIsNotNone(parse_move(m["content"]))

    def test_score_breakdown_runs_on_a_finished_game(self):
        policy = BotPolicy(mode="minimax", depth=1, seed=5)
        opponent = Opponent(mode="minimax", depth=1, randomness=0.2, seed=6)
        transcript = play_game(policy, opponent)
        breakdown = score_breakdown(transcript.record)
        self.assertIn("combined", breakdown)
        self.assertGreaterEqual(breakdown["win"], 0.0)
        self.assertLessEqual(breakdown["win"], 1.0)

    def test_max_black_turns_is_respected(self):
        policy = BotPolicy(mode="random", seed=8)
        opponent = Opponent(mode="random", seed=9)
        transcript = play_game(policy, opponent, max_black_turns=3)
        self.assertLessEqual(transcript.record.num_turns, 3)


if __name__ == "__main__":
    unittest.main()
