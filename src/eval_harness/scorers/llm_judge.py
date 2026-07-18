"""Groundedness scorer backed by a pluggable LLM judge provider."""

from __future__ import annotations

from eval_harness.models import EvalCase, ScoreDetail
from eval_harness.providers.base import EvalProvider
from eval_harness.scorers.base import GroundednessScorer


class LLMJudgeScorer(GroundednessScorer):
    """Delegates groundedness scoring to any `EvalProvider` implementation.

    This scorer never talks to a network directly, it only calls the
    injected provider. Tests pass a `FakeProvider`; production code can pass
    `OpenAIProvider()` or `AnthropicProvider()` when an API key is set.
    """

    def __init__(self, provider: EvalProvider, name: str = "llm_judge") -> None:
        self._provider = provider
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def score(self, case: EvalCase) -> ScoreDetail:
        judgment = self._provider.judge_groundedness(
            question=case.question,
            context=case.context_text,
            answer=case.answer,
        )
        return ScoreDetail(
            scorer_name=self.name, score=judgment.score, reasoning=judgment.reasoning
        )
