"""Tests for per-sentence hallucination detection."""

from __future__ import annotations

import pytest

from eval_harness.models import EvalCase, Verdict
from eval_harness.scorers.hallucination import HallucinationDetector, hallucinated_only


def test_grounded_sentence_is_supported(grounded_case: EvalCase) -> None:
    detector = HallucinationDetector()
    attributions = detector.attribute(grounded_case)
    assert len(attributions) == 1
    assert attributions[0].verdict is Verdict.SUPPORTED
    assert not hallucinated_only(attributions)


def test_hallucinated_sentence_is_flagged(hallucinated_case: EvalCase) -> None:
    detector = HallucinationDetector()
    attributions = detector.attribute(hallucinated_case)
    assert len(attributions) == 1
    assert attributions[0].verdict is Verdict.UNSUPPORTED
    flagged = hallucinated_only(attributions)
    assert len(flagged) == 1
    assert flagged[0].sentence == hallucinated_case.answer


def test_mixed_case_flags_only_the_fabricated_sentence(mixed_case: EvalCase) -> None:
    detector = HallucinationDetector()
    attributions = detector.attribute(mixed_case)
    assert len(attributions) == 2

    supported_sentences = [
        a.sentence for a in attributions if a.verdict is Verdict.SUPPORTED
    ]
    flagged = hallucinated_only(attributions)

    assert any("SOC 2" in s for s in supported_sentences)
    assert len(flagged) == 1
    assert "money back guarantee" in flagged[0].sentence


def test_invalid_thresholds_raise() -> None:
    with pytest.raises(ValueError):
        HallucinationDetector(unsupported_threshold=0.5, supported_threshold=0.2)


def test_attribution_records_best_matching_context() -> None:
    case = EvalCase(
        case_id="c1",
        question="Q?",
        context=(
            "Paris is the capital of France.",
            "Berlin is the capital of Germany.",
        ),
        answer="Paris is the capital of France.",
    )
    detector = HallucinationDetector()
    attributions = detector.attribute(case)
    assert attributions[0].best_matching_context == "Paris is the capital of France."
