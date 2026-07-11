"""The RL environment: wires the Othello game loop into the ``verifiers``
framework (https://github.com/PrimeIntellect-ai/verifiers) as a
``MultiTurnEnv`` subclass, following the same pattern the framework's own
example environments use -- override ``env_response``, mark stop
conditions with ``@vf.stop``, score with a ``Rubric`` of reward functions,
and expose a ``load_environment()`` factory that ``prime eval`` / ``vf-eval``
call by entry point name.

Requires ``pip install verifiers`` (Python 3.11+). This module is
intentionally the ONLY file in the package that imports ``verifiers`` --
the board, opponent, rendering, parsing, and reward logic it wires
together all live in plain, zero-dependency modules and are fully
unit-tested on their own (see tests/).
"""
from __future__ import annotations

try:
    import verifiers as vf
    from verifiers.types import Messages, State
except ImportError as exc:  # pragma: no cover - exercised only without the optional dep
    raise ImportError(
        "othello_env.verifiers_env requires the `verifiers` package (Python 3.11+): "
        "pip install verifiers"
    ) from exc

from datasets import Dataset

from .game import BLACK, WHITE, GameState, move_to_algebraic
from .opponent import Opponent
from .parsing import is_well_formatted, parse_move
from .rendering import SYSTEM_PROMPT, render_state
from .rewards import REWARD_FUNCS, REWARD_WEIGHTS, GameRecord


def _build_dataset(num_examples: int, seed: int) -> Dataset:
    """One row per game: the opening observation plus a per-row opponent seed,
    so training sees a spread of deterministic White behavior.
    """
    rows = []
    for i in range(num_examples):
        state = GameState()
        observation = render_state(state.board, BLACK, state.legal_moves())
        rows.append(
            {
                "prompt": [{"role": "user", "content": observation}],
                "answer": "",  # no fixed answer -- scored by the rubric, not string match
                "info": {"game_seed": seed + i},
            }
        )
    return Dataset.from_list(rows)


class OthelloEnv(vf.MultiTurnEnv):
    """LLM plays Black; the built-in engine (opponent.py) plays White.

    ``env_response`` is called by ``MultiTurnEnv`` every time the model
    sends a move: it validates the move against the legal-move list,
    applies it, lets White reply (possibly more than once, if White is
    forced to pass), and renders the next observation -- or, once the
    game ends, a final score message that ``@vf.stop game_over`` uses to
    end the rollout.
    """

    def __init__(
        self,
        opponent_mode: str = "minimax",
        opponent_depth: int = 3,
        opponent_randomness: float = 0.1,
        max_retries_per_turn: int = 3,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.opponent_mode = opponent_mode
        self.opponent_depth = opponent_depth
        self.opponent_randomness = opponent_randomness
        self.max_retries_per_turn = max_retries_per_turn

    async def setup_state(self, state: State) -> State:
        seed = state.get("info", {}).get("game_seed", 0)
        state["game"] = GameState()
        state["opponent"] = Opponent(
            mode=self.opponent_mode,
            depth=self.opponent_depth,
            randomness=self.opponent_randomness,
            seed=seed,
        )
        state["record"] = GameRecord(final_board=state["game"].board)
        state["retries_this_turn"] = 0
        state["game_over"] = False
        return state

    @vf.stop
    async def game_over(self, state: State) -> bool:
        return state.get("game_over", False)

    async def env_response(self, messages: Messages, state: State, **kwargs) -> Messages:
        game: GameState = state["game"]
        record: GameRecord = state["record"]
        last = messages[-1]
        reply = last["content"] if isinstance(last, dict) else last.content

        legal = game.legal_moves()
        if is_well_formatted(reply):
            record.well_formatted_turns += 1
        move = parse_move(reply)

        if move is None or move not in legal:
            record.invalid_move_attempts += 1
            state["retries_this_turn"] += 1
            if state["retries_this_turn"] < self.max_retries_per_turn:
                options = ", ".join(move_to_algebraic(m) for m in legal)
                return [vf.UserMessage(content=f"That move was invalid. Choose one of: {options}.")]
            # Exhausted retries: forfeit the turn so the game still terminates.
            game.play(legal[0])
            state["retries_this_turn"] = 0
        else:
            game.play(move)
            state["retries_this_turn"] = 0

        record.num_turns += 1

        # Let White respond -- possibly more than once, if White is forced
        # to pass -- until it's Black's turn again or the game has ended.
        while not game.done() and game.current_player == WHITE:
            white_moves = game.legal_moves()
            game.play(state["opponent"].choose_move(game.board, WHITE) if white_moves else None)

        record.final_board = game.board
        if game.done():
            state["game_over"] = True
            black, white, _ = game.result()
            return [vf.UserMessage(content=f"Game over. Final score -- Black: {black}, White: {white}.")]
        return [vf.UserMessage(content=render_state(game.board, BLACK, game.legal_moves()))]


def _make_reward_func(name: str):
    fn = REWARD_FUNCS[name]

    def reward_func(state: State, **kwargs) -> float:
        return fn(state["record"])

    reward_func.__name__ = name
    return reward_func


def load_environment(
    opponent_mode: str = "minimax",
    opponent_depth: int = 3,
    opponent_randomness: float = 0.1,
    num_train_examples: int = 1000,
    num_eval_examples: int = 20,
    max_turns: int = 40,
    seed: int = 0,
    **kwargs,
) -> "vf.Environment":
    """Entry point used by ``prime eval`` / ``prime rl`` and the ``vf-eval`` CLI."""
    parser = vf.XMLParser(fields=["think", "move"], answer_field="move")
    rubric = vf.Rubric(parser=parser)
    for name, weight in REWARD_WEIGHTS.items():
        rubric.add_reward_func(_make_reward_func(name), weight=weight)

    dataset = _build_dataset(num_train_examples, seed)
    eval_dataset = _build_dataset(num_eval_examples, seed + num_train_examples)

    return OthelloEnv(
        dataset=dataset,
        eval_dataset=eval_dataset,
        rubric=rubric,
        parser=parser,
        system_prompt=SYSTEM_PROMPT,
        max_turns=max_turns,
        opponent_mode=opponent_mode,
        opponent_depth=opponent_depth,
        opponent_randomness=opponent_randomness,
        **kwargs,
    )
