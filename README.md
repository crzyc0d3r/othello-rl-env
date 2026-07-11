# Othello RL Environment

A complete Othello (Reversi) implementation wired up as a reinforcement-learning
environment: an LLM plays Black against a deterministic built-in opponent, and four
reward signals score how well it played. The RL environment is built with
[Verifiers](https://github.com/PrimeIntellect-ai/verifiers), an open-source framework
for defining LLM RL environments, and is modeled on its Lightning AI Studio template,
[*Build a Custom RL Environment*](https://lightning.ai/lightning-ai/templates/build-a-custom-rl-environment).

## Why this exists

Modern LLM post-training has moved from curated conversations to **environments**:
a program that presents a task, accepts the model's actions, enforces the rules, and
produces a verifiable outcome. DeepSeek-R1 popularized training on exactly this kind
of signal (GRPO: score several rollouts against the same prompt, push the model
toward the ones that beat the group average), using a plain Python scoring function
instead of a learned reward model.

Othello is a convenient environment to learn the pattern on: the state is just an 8x8
board, the action space is a short list of legal moves, and the outcome (who owns more
discs) is trivially verifiable with no judge model required. Every part of the RL loop
has a direct home: the board is the **state**, a disc placement is the **action**, the
final score is the **reward**, and the game engine that validates moves, flips discs,
and plays the opposing side is the **environment**.

The structure here is deliberately generic. Swap the board game for a test suite, a
live API, or another model, and the same shape (`parse -> validate -> apply -> respond
-> score`) still applies -- see [Adapting this to a different task](#adapting-this-to-a-different-task).

## Architecture

```mermaid
flowchart TD
    subgraph Core["othello_env -- zero dependencies"]
        game["game.py<br/>board, legal moves, flips"]
        opp["opponent.py<br/>random / minimax White"]
        render["rendering.py<br/>board to/from text"]
        parse["parsing.py<br/>think/move tags to row,col"]
        rewards["rewards.py<br/>win / piece adv / format / penalty"]
        loop["loop.py<br/>play_game shared engine"]
        game --> loop
        opp --> loop
        render --> loop
        parse --> loop
        loop --> rewards
    end

    bot["bot_policy.py<br/>BotPolicy, no LLM"]
    llm["llm_policy.py<br/>OpenAIPolicy"]
    api["Lightning AI / vLLM /<br/>any OpenAI-compatible endpoint"]

    cli["scripts/play_cli.py"]
    ev["scripts/evaluate.py"]
    gen["scripts/generate_data.py"]

    loop --> cli
    loop --> ev
    loop --> gen

    bot --> cli
    bot --> ev
    bot --> gen
    llm --> ev
    llm --> gen
    llm --> api

    subgraph RL["verifiers_env.py -- requires the verifiers package"]
        venv["OthelloEnv MultiTurnEnv subclass<br/>+ load_environment"]
    end
    game --> venv
    opp --> venv
    render --> venv
    parse --> venv
    rewards --> venv
    train["prime eval / prime rl / vf-eval<br/>external, via verifiers"]
    venv --> train
    train --> api
```

Everything in `othello_env/` except `verifiers_env.py` is plain, dependency-free
Python: you can run the game, the built-in opponent, and every script with nothing
but the standard library. `verifiers_env.py` is the one file that plugs the same game
logic into the `verifiers` training/eval framework.

## Code map

| File | Responsibility |
|---|---|
| `othello_env/game.py` | Board representation, legal-move generation, disc-flipping, terminal/winner detection, algebraic notation ("e3") <-> (row, col), and `GameState` (the mutable single-game container). |
| `othello_env/opponent.py` | The built-in White engine: `random` (uniform legal move) or `minimax` (depth-3 alpha-beta search over corner control, static positional weight, and mobility). A seeded `randomness` parameter controls how often it ignores the search and plays randomly instead, so a fixed seed always reproduces the same game. |
| `othello_env/rendering.py` | Converts board state to the plain-text observation the model reads (`render_state`) and back (`parse_board`) -- text is the only channel between the environment and the model. Also owns `SYSTEM_PROMPT`, which specifies the `<think>...</think><move>...</move>` reply format. |
| `othello_env/parsing.py` | Extracts the last `<move>` tag from a raw model reply and converts it to a `(row, col)`; checks whether a reply is "well-formatted" (has both a `<think>` block and a parseable move). |
| `othello_env/rewards.py` | The four reward signals -- `win_reward`, `piece_advantage_reward`, `format_compliance_reward`, `invalid_move_penalty` -- plus their weighted `combined_reward`. Pure functions over a small `GameRecord`, independent of any RL framework. |
| `othello_env/loop.py` | `play_game(policy, opponent)`: plays one full game between any Black `Policy` (a `messages -> str` callable) and a White `Opponent`, producing a transcript and a `GameRecord`. Shared by the CLI, the evaluator, and the data generator so all three run identical rules. |
| `othello_env/bot_policy.py` | `BotPolicy`: a non-LLM `Policy` that reads the board straight out of the rendered text (exactly what a model would see) and picks a move via `opponent.py`'s search. Used for offline smoke-testing and as a zero-setup demo/baseline. |
| `othello_env/llm_policy.py` | `OpenAIPolicy`: a `Policy` backed by any OpenAI-compatible `chat.completions` endpoint (Lightning AI's hosted inference, a local vLLM server, or api.openai.com). Only `base_url`/`model` change between providers. |
| `othello_env/verifiers_env.py` | `OthelloEnv(vf.MultiTurnEnv)` and `load_environment()` -- the actual `verifiers` RL environment: validates/applies each move via `env_response`, drives the White reply, and scores finished games with a `Rubric` built from `rewards.py`. Requires `pip install verifiers` (Python 3.11+); every other module above has zero dependencies. |
| `scripts/play_cli.py` | Play from the terminal against the built-in engine, or run `--auto` for a no-input minimax-vs-minimax demo. |
| `scripts/evaluate.py` | Runs N games with a chosen Black policy (`random` / `minimax` / `openai`) against a chosen White difficulty and prints a per-game + aggregate results table (mirrors the article's `prime eval` step). |
| `scripts/generate_data.py` | Self-play data generation: plays N games and writes the full transcripts to JSONL, filtered to wins/draws by default (so you don't train on your strongest player's own mistakes). |
| `tests/` | Unit tests for the rules engine, the opponent's search and determinism, reward math, the render/parse round-trip, and the shared game loop. No dependencies beyond the standard library. |

## Running it

Everything below except the last section needs only Python 3.10+ and the standard
library.

```bash
# run the test suite
python -m unittest discover -s tests -v

# play in the terminal (you play Black)
python scripts/play_cli.py

# watch a no-input demo (minimax vs minimax)
python scripts/play_cli.py --auto

# evaluate the built-in minimax policy against a random opponent, 20 games
python scripts/evaluate.py --policy minimax --opponent random --games 20

# self-play data generation -> JSONL, filtered to wins/draws
python scripts/generate_data.py --policy minimax --games 200 --out games.jsonl
```

### Using a real model

`scripts/evaluate.py` and `scripts/generate_data.py` also accept `--policy openai`,
which routes through `othello_env/llm_policy.py` to any OpenAI-compatible endpoint
(Lightning AI's hosted inference API, a local vLLM server, or OpenAI itself -- only
`--base-url`/`--model` change):

```bash
pip install openai

export OTHELLO_BASE_URL="https://<your-lightning-ai-endpoint>/v1"
export OTHELLO_API_KEY="<your-api-key>"   # never commit real keys -- use env vars

python scripts/evaluate.py --policy openai --model <model-name> --opponent minimax --games 10
```

### Training / evaluating with `verifiers`

`othello_env/verifiers_env.py` exposes the environment the same way the framework's
own example environments do:

```bash
pip install verifiers datasets   # requires Python 3.11+
```

```python
from othello_env.verifiers_env import load_environment

env = load_environment(opponent_mode="minimax", opponent_depth=3, opponent_randomness=0.1)
```

From there, point `vf-eval` / `prime eval` / `prime rl` at this environment the same
way you would any other `verifiers` environment -- see the
[Verifiers repo](https://github.com/PrimeIntellect-ai/verifiers) and the
[Lightning AI Studio template](https://lightning.ai/lightning-ai/templates/build-a-custom-rl-environment)
this project is modeled on for the training-side details (data generation, supervised
fine-tuning on validated games, then GRPO).

## Adapting this to a different task

Nothing about `loop.py`, `rewards.py`, or `verifiers_env.py` is Othello-specific by
design. Swapping in a new task comes down to four pieces:

- **Task logic** (`game.py`'s role): your domain's rules for what counts as a valid
  action and how state changes -- a test suite for a coding agent, a live API for a
  support agent, a cited source for a research task.
- **Response engine** (`opponent.py`'s role): whatever the model reacts to, whether
  that's a rule-based simulator, a live API, or another model.
- **Reward functions** (`rewards.py`'s role): keep the pattern -- an outcome signal, a
  partial-credit signal, a format signal, a capped penalty -- and replace the domain
  logic underneath each one.
- **State rendering** (`rendering.py`'s role): whatever the model needs to see next,
  whether that's a file diff, a conversation transcript, or a tool's response.

The loop underneath stays the same regardless of domain: parse, validate, apply,
respond, score.

## Notes

- The article this is based on doesn't specify what happens after a policy exhausts
  its retries on an invalid move; this implementation forfeits that turn (plays the
  first legal move) so a broken policy can never hang a game, and counts the forfeit
  as an invalid attempt for reward purposes. See `loop.play_game` and
  `verifiers_env.OthelloEnv.env_response`.
- No API keys or secrets are included anywhere in this repo. `llm_policy.py` reads
  `OTHELLO_BASE_URL`/`OTHELLO_API_KEY` from the environment; pass your own via
  `--base-url`/`--api-key` or those variables.
