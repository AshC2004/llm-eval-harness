"""Anthropic-backed `EvalProvider`, used only when explicitly configured.

The `anthropic` package is an optional dependency and is imported lazily so
importing this module never requires it to be installed. Tests never
exercise this class against the real API.
"""

from __future__ import annotations

import os

from eval_harness.errors import ProviderConfigurationError
from eval_harness.providers.base import EvalProvider, Judgment
from eval_harness.providers.prompt import JUDGE_PROMPT_TEMPLATE, parse_judgment


class AnthropicProvider(EvalProvider):
    """Judges groundedness by calling an Anthropic Claude model.

    Reads `ANTHROPIC_API_KEY` from the environment. Raises
    `ProviderConfigurationError` immediately if the key is absent or the
    `anthropic` package is not installed.
    """

    def __init__(self, model: str = "claude-haiku-4-5") -> None:
        # claude-haiku-4-5 is the fastest, cheapest current Claude model, a
        # sensible default for a per-case groundedness judge call.
        self._model = model

    def judge_groundedness(self, question: str, context: str, answer: str) -> Judgment:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ProviderConfigurationError(
                "ANTHROPIC_API_KEY is not set. Set it in the environment to "
                "use AnthropicProvider, or use FakeProvider/NGramOverlapScorer/"
                "TfidfSimilarityScorer instead."
            )

        try:
            import anthropic
        except ImportError as exc:
            raise ProviderConfigurationError(
                "The 'anthropic' package is not installed. Install it with "
                "`uv add anthropic` to use AnthropicProvider."
            ) from exc

        client = anthropic.Anthropic(api_key=api_key)
        prompt = JUDGE_PROMPT_TEMPLATE.format(
            question=question, context=context, answer=answer
        )
        response = client.messages.create(
            model=self._model,
            max_tokens=256,
            messages=[{"role": "user", "content": prompt}],
        )
        raw_content = "".join(
            block.text for block in response.content if hasattr(block, "text")
        )
        return parse_judgment(raw_content)
