"""Tests for the n-gram overlap groundedness scorer."""

from __future__ import annotations

from eval_harness.models import EvalCase
from eval_harness.scorers.ngram import NGramOverlapScorer


def test_fully_grounded_answer_scores_high(grounded_case: EvalCase) -> None:
    scorer = NGramOverlapScorer(n=1)
    result = scorer.score(grounded_case)
    assert result.score == 1.0
    assert result.scorer_name == "ngram_overlap_1"


def test_hallucinated_answer_scores_low(hallucinated_case: EvalCase) -> None:
    scorer = NGramOverlapScorer(n=2)
    result = scorer.score(hallucinated_case)
    assert result.score < 0.3


def test_rejects_non_positive_n() -> None:
    import pytest

    with pytest.raises(ValueError):
        NGramOverlapScorer(n=0)


def test_empty_answer_after_tokenizing_scores_zero() -> None:
    scorer = NGramOverlapScorer(n=2)
    case = EvalCase(
        case_id="empty",
        question="Q?",
        context=("some context here",),
        answer="the a an",
    )
    result = scorer.score(case)
    assert result.score == 0.0
    assert "too short" in (result.reasoning or "")
