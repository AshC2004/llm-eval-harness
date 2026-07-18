"""Persist and load `RunResult` objects as JSON files on disk.

JSON (rather than SQLite) keeps run artifacts diffable in git and readable
without tooling, which matters for a project meant to demonstrate an eval
workflow end to end.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from eval_harness.errors import RunNotFoundError
from eval_harness.models import (
    EvalResult,
    RunResult,
    ScoreDetail,
    SentenceAttribution,
    Verdict,
)


def save_run(run: RunResult, output_path: str | Path) -> Path:
    """Serialize a `RunResult` to a JSON file, creating parent dirs as needed."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_run_to_dict(run), indent=2), encoding="utf-8")
    return path


def load_run(path: str | Path) -> RunResult:
    """Load a `RunResult` previously written by `save_run`."""
    run_path = Path(path)
    if not run_path.exists():
        raise RunNotFoundError(f"Run file not found: {run_path}")
    try:
        payload = json.loads(run_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RunNotFoundError(f"Run file is not valid JSON: {run_path}") from exc
    try:
        return _run_from_dict(payload)
    except (KeyError, TypeError, ValueError) as exc:
        raise RunNotFoundError(
            f"Run file does not match the expected schema: {run_path} ({exc})"
        ) from exc


def _run_to_dict(run: RunResult) -> dict[str, Any]:
    return {
        "run_id": run.run_id,
        "dataset_path": run.dataset_path,
        "created_at": run.created_at,
        "results": [_result_to_dict(result) for result in run.results],
    }


def _result_to_dict(result: EvalResult) -> dict[str, Any]:
    return {
        "case_id": result.case_id,
        "question": result.question,
        "answer": result.answer,
        "groundedness_scores": [
            _score_to_dict(score) for score in result.groundedness_scores
        ],
        "attributions": [
            _attribution_to_dict(attribution) for attribution in result.attributions
        ],
    }


def _score_to_dict(score: ScoreDetail) -> dict[str, Any]:
    return {
        "scorer_name": score.scorer_name,
        "score": score.score,
        "reasoning": score.reasoning,
    }


def _attribution_to_dict(attribution: SentenceAttribution) -> dict[str, Any]:
    return {
        "sentence": attribution.sentence,
        "verdict": attribution.verdict.value,
        "similarity": attribution.similarity,
        "best_matching_context": attribution.best_matching_context,
    }


def _run_from_dict(payload: dict[str, Any]) -> RunResult:
    results = tuple(_result_from_dict(item) for item in payload["results"])
    return RunResult(
        run_id=payload["run_id"],
        dataset_path=payload["dataset_path"],
        created_at=payload["created_at"],
        results=results,
    )


def _result_from_dict(payload: dict[str, Any]) -> EvalResult:
    attributions = tuple(
        _attribution_from_dict(item) for item in payload["attributions"]
    )
    hallucinated = tuple(a for a in attributions if a.verdict is Verdict.UNSUPPORTED)
    return EvalResult(
        case_id=payload["case_id"],
        question=payload["question"],
        answer=payload["answer"],
        groundedness_scores=tuple(
            _score_from_dict(item) for item in payload["groundedness_scores"]
        ),
        hallucinated_sentences=hallucinated,
        attributions=attributions,
    )


def _score_from_dict(payload: dict[str, Any]) -> ScoreDetail:
    return ScoreDetail(
        scorer_name=payload["scorer_name"],
        score=payload["score"],
        reasoning=payload.get("reasoning"),
    )


def _attribution_from_dict(payload: dict[str, Any]) -> SentenceAttribution:
    return SentenceAttribution(
        sentence=payload["sentence"],
        verdict=Verdict(payload["verdict"]),
        similarity=payload["similarity"],
        best_matching_context=payload.get("best_matching_context"),
    )
