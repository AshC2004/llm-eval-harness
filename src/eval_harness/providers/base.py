"""Abstract provider interface for LLM-judge based scoring.

Any concrete provider (OpenAI, Anthropic, Groq, a test fake) implements this
single method. Scorers depend only on this interface, never on a concrete
SDK, so tests can run entirely offline with a fake provider.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class Judgment:
    """The result of asking an LLM to judge whether an answer is grounded."""

    score: float
    reasoning: str


class EvalProvider(ABC):
    """Abstract interface every LLM-judge backend must implement."""

    @abstractmethod
    def judge_groundedness(self, question: str, context: str, answer: str) -> Judgment:
        """Return a groundedness judgment (score in [0, 1] plus reasoning).

        Implementations must raise `eval_harness.errors.ProviderConfigurationError`
        if required configuration (such as an API key) is missing, rather than
        silently returning a degraded result.
        """
