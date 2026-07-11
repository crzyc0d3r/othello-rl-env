"""Wraps any OpenAI-compatible chat-completions endpoint as a ``Policy``.

This is the one piece of the package that talks to a real model.
Everything else in ``othello_env`` is provider-agnostic pure Python. Swap
Lightning AI's hosted inference API, a self-hosted vLLM server, or
api.openai.com just by changing ``base_url`` and ``model`` -- "the same
code calls hosted models like Claude or DeepSeek without provider-specific
rewrites," per the article. Requires ``pip install openai``.
"""
from __future__ import annotations

import os


class OpenAIPolicy:
    """Policy backed by ``client.chat.completions.create``.

    ``base_url``/``api_key`` default to the ``OTHELLO_BASE_URL`` /
    ``OTHELLO_API_KEY`` environment variables so no secret ever needs to be
    hard-coded. Point ``base_url`` at Lightning AI's inference endpoint, a
    local vLLM server (e.g. ``http://localhost:8000/v1``), or leave it
    unset to use api.openai.com.
    """

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 512,
    ):
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - exercised only without the optional dep
            raise ImportError(
                "OpenAIPolicy requires the `openai` package: pip install openai"
            ) from exc

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.last_usage: dict[str, int] | None = None
        self.client = OpenAI(
            base_url=base_url or os.environ.get("OTHELLO_BASE_URL"),
            api_key=api_key or os.environ.get("OTHELLO_API_KEY", "not-needed"),
        )

    def __call__(self, messages: list[dict[str, str]]) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        usage = getattr(response, "usage", None)
        if usage is not None:
            self.last_usage = {
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            }
        return response.choices[0].message.content or ""
