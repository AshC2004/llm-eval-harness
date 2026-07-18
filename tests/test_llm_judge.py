"""Tests for the LLM-judge scorer using the fake provider (no network calls)."""

from __future__ import annotations

from eval_harness.models import EvalCase
from eval_harness.providers.fake import FakeProvider
from eval_harness.scorers.llm_judge import LLMJudgeScorer


def test_llm_judge_scorer_uses_injected_provider(grounded_case: EvalCase) -> None:
    scorer = LLMJudgeScorer(provider=FakeProvider(fixed_score=0.9))
    result = scorer.score(grounded_case)
    assert result.score == 0.9
    assert result.scorer_name == "llm_judge"
    assert "Fixed score" in (result.reasoning or "")


def test_llm_judge_scorer_custom_name(grounded_case: EvalCase) -> None:
    scorer = LLMJudgeScorer(provider=FakeProvider(fixed_score=0.5), name="my_judge")
    result = scorer.score(grounded_case)
    assert result.scorer_name == "my_judge"


def test_llm_judge_scorer_passes_case_fields_to_provider(
    grounded_case: EvalCase,
) -> None:
    captured: dict[str, str] = {}

    class RecordingProvider(FakeProvider):
        def judge_groundedness(self, question: str, context: str, answer: str):  # type: ignore[override]
            captured["question"] = question
            captured["context"] = context
            captured["answer"] = answer
            return super().judge_groundedness(question, context, answer)

    scorer = LLMJudgeScorer(provider=RecordingProvider(fixed_score=0.5))
    scorer.score(grounded_case)

    assert captured["question"] == grounded_case.question
    assert captured["answer"] == grounded_case.answer
    assert captured["context"] == grounded_case.context_text
