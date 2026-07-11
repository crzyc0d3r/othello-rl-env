import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from othello_env.game import BLACK, initial_board, algebraic_to_move
from othello_env.parsing import extract_move_text, has_think_block, is_well_formatted, parse_move
from othello_env.rendering import SYSTEM_PROMPT, parse_board, render_board, render_state


class TestParsing(unittest.TestCase):
    def test_extract_move_text_basic(self):
        self.assertEqual(extract_move_text("<think>ok</think><move>e3</move>"), "e3")

    def test_extract_move_text_uses_last_tag(self):
        text = "<move>a1</move> actually wait <move>e3</move>"
        self.assertEqual(extract_move_text(text), "e3")

    def test_extract_move_text_missing_tag(self):
        self.assertIsNone(extract_move_text("no tags here"))

    def test_extract_move_text_case_insensitive_and_multiline(self):
        text = "<THINK>\nlong reasoning\n</THINK>\n<MOVE>\n e3 \n</MOVE>"
        self.assertEqual(extract_move_text(text), "e3")

    def test_parse_move_full_pipeline(self):
        self.assertEqual(parse_move("<think>x</think><move>e3</move>"), algebraic_to_move("e3"))

    def test_parse_move_invalid_token_returns_none(self):
        self.assertIsNone(parse_move("<move>z9</move>"))

    def test_has_think_block(self):
        self.assertTrue(has_think_block("<think>hi</think><move>e3</move>"))
        self.assertFalse(has_think_block("<move>e3</move>"))

    def test_is_well_formatted(self):
        self.assertTrue(is_well_formatted("<think>hi</think><move>e3</move>"))
        self.assertFalse(is_well_formatted("<move>e3</move>"))  # no think block
        self.assertFalse(is_well_formatted("<think>hi</think>"))  # no move


class TestRendering(unittest.TestCase):
    def test_render_parse_board_round_trip_initial(self):
        board = initial_board()
        text = render_state(board, BLACK)
        parsed = parse_board(text)
        self.assertEqual(parsed, board)

    def test_render_parse_board_round_trip_after_moves(self):
        import random

        from othello_env.game import GameState

        state = GameState()
        rng = random.Random(7)
        for _ in range(10):
            if state.done():
                break
            legal = state.legal_moves()
            state.play(rng.choice(legal) if legal else None)
        text = render_board(state.board)
        parsed = parse_board(text)
        self.assertEqual(parsed, state.board)

    def test_render_state_lists_valid_moves(self):
        board = initial_board()
        text = render_state(board, BLACK)
        self.assertIn("Valid moves:", text)
        self.assertIn("d3", text)

    def test_system_prompt_mentions_tags(self):
        self.assertIn("<think>", SYSTEM_PROMPT)
        self.assertIn("<move>", SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
