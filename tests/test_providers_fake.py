"""Tests for the offline FakeProvider used in place of a real LLM judge."""

from __future__ import annotations

import pytest

from eval_harness.providers.fake import FakeProvider


def test_fixed_score_is_returned_verbatim() -> None:
    provider = FakeProvider(fixed_score=0.75)
    judgment = provider.judge_groundedness(question="Q?", context="ctx", answer="ans")
    assert judgment.score == 0.75
    assert "Fixed score" in judgment.reasoning


def test_fixed_score_out_of_range_raises() -> None:
    with pytest.raises(ValueError):
        FakeProvider(fixed_score=1.5)
    with pytest.raises(ValueError):
        FakeProvider(fixed_score=-0.1)


def test_heuristic_mode_scores_grounded_answer_high() -> None:
    provider = FakeProvider()
    judgment = provider.judge_groundedness(
        question="What is the refund policy?",
        context="Refunds are issued in full within 14 days of purchase.",
        answer="Refunds are issued in full within 14 days of purchase.",
    )
    assert judgment.score > 0.5


def test_heuristic_mode_scores_unrelated_answer_low() -> None:
    provider = FakeProvider()
    judgment = provider.judge_groundedness(
        question="What database is used?",
        context="The application stores data in PostgreSQL.",
        answer="The weather today is sunny with a light breeze.",
    )
    assert judgment.score < 0.3
