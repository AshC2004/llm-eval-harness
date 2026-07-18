"""Tests for the evaluation runner that orchestrates scorers over a dataset."""

from __future__ import annotations

from pathlib import Path

from eval_harness.dataset import load_dataset
from eval_harness.models import EvalCase
from eval_harness.providers.fake import FakeProvider
from eval_harness.runner import evaluate_case, evaluate_dataset
from eval_harness.scorers.hallucination import HallucinationDetector
from eval_harness.scorers.llm_judge import LLMJudgeScorer
from eval_harness.scorers.ngram import NGramOverlapScorer


def test_evaluate_case_runs_all_scorers(grounded_case: EvalCase) -> None:
    scorers = [
        NGramOverlapScorer(n=1),
        LLMJudgeScorer(provider=FakeProvider(fixed_score=0.8)),
    ]
    result = evaluate_case(grounded_case, scorers, HallucinationDetector())

    assert result.case_id == grounded_case.case_id
    assert len(result.groundedness_scores) == 2
    assert result.score_by_name("ngram_overlap_1") is not None
    assert result.score_by_name("llm_judge") == 0.8
    assert result.score_by_name("nonexistent") is None


def test_evaluate_case_flags_hallucinated_sentences(
    hallucinated_case: EvalCase,
) -> None:
    result = evaluate_case(
        hallucinated_case, [NGramOverlapScorer(n=1)], HallucinationDetector()
    )
    assert len(result.hallucinated_sentences) == 1
    assert result.hallucination_rate == 1.0


def test_evaluate_dataset_end_to_end(sample_dataset_path: Path) -> None:
    cases = load_dataset(sample_dataset_path)
    run = evaluate_dataset(cases, dataset_path=str(sample_dataset_path))

    assert len(run.results) == len(cases)
    assert run.dataset_path == str(sample_dataset_path)
    assert 0.0 <= run.mean_groundedness <= 1.0
    assert 0.0 <= run.mean_hallucination_rate <= 1.0
    assert run.result_by_case_id("case-01") is not None
    assert run.result_by_case_id("does-not-exist") is None


def test_evaluate_dataset_uses_custom_run_id(sample_dataset_path: Path) -> None:
    cases = load_dataset(sample_dataset_path)
    run = evaluate_dataset(
        cases, dataset_path=str(sample_dataset_path), run_id="my-run"
    )
    assert run.run_id == "my-run"


def test_evaluate_dataset_empty_cases_has_zeroed_aggregates() -> None:
    run = evaluate_dataset([], dataset_path="none")
    assert run.results == ()
    assert run.mean_groundedness == 0.0
    assert run.mean_hallucination_rate == 0.0
