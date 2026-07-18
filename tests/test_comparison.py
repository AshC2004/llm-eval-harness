"""Tests for regression comparison between two evaluation runs."""

from __future__ import annotations

from eval_harness.comparison import DeltaStatus, compare_runs
from eval_harness.models import EvalResult, RunResult, ScoreDetail


def _result(case_id: str, score: float) -> EvalResult:
    return EvalResult(
        case_id=case_id,
        question="Q?",
        answer="A.",
        groundedness_scores=(ScoreDetail(scorer_name="dummy", score=score),),
        hallucinated_sentences=(),
        attributions=(),
    )


def _run(run_id: str, scores: dict[str, float]) -> RunResult:
    return RunResult(
        run_id=run_id,
        dataset_path="dummy.jsonl",
        created_at="2026-01-01T00:00:00+00:00",
        results=tuple(_result(case_id, score) for case_id, score in scores.items()),
    )


def test_regressed_case_is_flagged() -> None:
    baseline = _run("baseline", {"c1": 0.9})
    candidate = _run("candidate", {"c1": 0.5})

    comparison = compare_runs(baseline, candidate)

    assert len(comparison.regressions) == 1
    assert comparison.regressions[0].case_id == "c1"
    assert comparison.regressions[0].delta == -0.4
    assert comparison.has_regressions


def test_improved_case_is_flagged() -> None:
    baseline = _run("baseline", {"c1": 0.4})
    candidate = _run("candidate", {"c1": 0.9})

    comparison = compare_runs(baseline, candidate)

    assert len(comparison.improvements) == 1
    assert comparison.improvements[0].case_id == "c1"
    assert not comparison.has_regressions


def test_unchanged_case_within_threshold() -> None:
    baseline = _run("baseline", {"c1": 0.80})
    candidate = _run("candidate", {"c1": 0.81})

    comparison = compare_runs(baseline, candidate, threshold=0.02)

    assert comparison.case_deltas[0].status is DeltaStatus.UNCHANGED
    assert not comparison.regressions
    assert not comparison.improvements


def test_new_case_reported() -> None:
    baseline = _run("baseline", {})
    candidate = _run("candidate", {"c1": 0.7})

    comparison = compare_runs(baseline, candidate)

    assert len(comparison.case_deltas) == 1
    delta = comparison.case_deltas[0]
    assert delta.status is DeltaStatus.NEW
    assert delta.baseline_score is None
    assert delta.candidate_score == 0.7
    assert delta.delta is None


def test_removed_case_reported() -> None:
    baseline = _run("baseline", {"c1": 0.7})
    candidate = _run("candidate", {})

    comparison = compare_runs(baseline, candidate)

    delta = comparison.case_deltas[0]
    assert delta.status is DeltaStatus.REMOVED
    assert delta.candidate_score is None


def test_custom_threshold_changes_classification() -> None:
    baseline = _run("baseline", {"c1": 0.80})
    candidate = _run("candidate", {"c1": 0.70})

    loose = compare_runs(baseline, candidate, threshold=0.5)
    strict = compare_runs(baseline, candidate, threshold=0.05)

    assert loose.case_deltas[0].status is DeltaStatus.UNCHANGED
    assert strict.case_deltas[0].status is DeltaStatus.REGRESSED
