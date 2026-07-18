"""Orchestrates running a set of scorers and the hallucination detector
over a full dataset to produce a `RunResult`.
"""

from __future__ import annotations

import uuid

from eval_harness.models import EvalCase, EvalResult, RunResult
from eval_harness.scorers.base import GroundednessScorer
from eval_harness.scorers.hallucination import HallucinationDetector, hallucinated_only


def default_scorers() -> list[GroundednessScorer]:
    """The scorer set used when the CLI is run without `--scorer` overrides."""
    from eval_harness.scorers.ngram import NGramOverlapScorer
    from eval_harness.scorers.tfidf_scorer import TfidfSimilarityScorer

    return [NGramOverlapScorer(n=1), NGramOverlapScorer(n=2), TfidfSimilarityScorer()]


def evaluate_case(
    case: EvalCase,
    scorers: list[GroundednessScorer],
    detector: HallucinationDetector,
) -> EvalResult:
    """Run every scorer and the hallucination detector against one case."""
    score_details = tuple(scorer.score(case) for scorer in scorers)
    attributions = detector.attribute(case)
    return EvalResult(
        case_id=case.case_id,
        question=case.question,
        answer=case.answer,
        groundedness_scores=score_details,
        hallucinated_sentences=hallucinated_only(attributions),
        attributions=attributions,
    )


def evaluate_dataset(
    cases: list[EvalCase],
    dataset_path: str,
    scorers: list[GroundednessScorer] | None = None,
    detector: HallucinationDetector | None = None,
    run_id: str | None = None,
) -> RunResult:
    """Evaluate every case in a dataset and package the results into a run."""
    active_scorers = scorers if scorers is not None else default_scorers()
    active_detector = detector if detector is not None else HallucinationDetector()

    results = tuple(
        evaluate_case(case, active_scorers, active_detector) for case in cases
    )
    return RunResult(
        run_id=run_id or uuid.uuid4().hex[:12],
        dataset_path=dataset_path,
        created_at=RunResult.now_timestamp(),
        results=results,
    )
