"""OpenAI-backed `EvalProvider`, used only when explicitly configured.

The `openai` package is an optional dependency and is imported lazily so
that importing this module (and the package as a whole) never requires it
to be installed. Tests never exercise this class against the real API.
"""

from __future__ import annotations

import os

from eval_harness.errors import ProviderConfigurationError
from eval_harness.providers.base import EvalProvider, Judgment
from eval_harness.providers.prompt import JUDGE_PROMPT_TEMPLATE, parse_judgment


class OpenAIProvider(EvalProvider):
    """Judges groundedness by calling an OpenAI chat completion model.

    Reads `OPENAI_API_KEY` from the environment. Raises
    `ProviderConfigurationError` immediately if the key is absent or the
    `openai` package is not installed, rather than failing deep inside a
    network call.
    """

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        self._model = model

    def judge_groundedness(self, question: str, context: str, answer: str) -> Judgment:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ProviderConfigurationError(
                "OPENAI_API_KEY is not set. Set it in the environment to use "
                "OpenAIProvider, or use FakeProvider/NGramOverlapScorer/"
                "TfidfSimilarityScorer instead."
            )

        try:
            import openai
        except ImportError as exc:
            raise ProviderConfigurationError(
                "The 'openai' package is not installed. Install it with "
                "`uv add openai` to use OpenAIProvider."
            ) from exc

        client = openai.OpenAI(api_key=api_key)
        prompt = JUDGE_PROMPT_TEMPLATE.format(
            question=question, context=context, answer=answer
        )
        response = client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        raw_content = response.choices[0].message.content or ""
        return parse_judgment(raw_content)
