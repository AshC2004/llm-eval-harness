"""Core data models shared across the evaluation harness.

These are plain, immutable dataclasses. Nothing here mutates in place: every
transformation returns a new instance via `dataclasses.replace` or a fresh
constructor call.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum


class Verdict(StrEnum):
    """Attribution verdict for a single claim/sentence in an answer."""

    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    PARTIAL = "partial"


@dataclass(frozen=True)
class EvalCase:
    """A single (question, retrieved_context, answer) evaluation example."""

    case_id: str
    question: str
    context: tuple[str, ...]
    answer: str
    ground_truth: str | None = None
    tags: tuple[str, ...] = field(default_factory=tuple)

    @property
    def context_text(self) -> str:
        """Joined context passages, used by scorers that want a single blob."""
        return "\n".join(self.context)


@dataclass(frozen=True)
class SentenceAttribution:
    """Attribution verdict for one sentence of the answer."""

    sentence: str
    verdict: Verdict
    similarity: float
    best_matching_context: str | None


@dataclass(frozen=True)
class ScoreDetail:
    """A single named score produced by one scorer."""

    scorer_name: str
    score: float
    reasoning: str | None = None


@dataclass(frozen=True)
class EvalResult:
    """Full evaluation output for one case."""

    case_id: str
    question: str
    answer: str
    groundedness_scores: tuple[ScoreDetail, ...]
    hallucinated_sentences: tuple[SentenceAttribution, ...]
    attributions: tuple[SentenceAttribution, ...]

    @property
    def mean_groundedness(self) -> float:
        """Average of all groundedness scores collected for this case."""
        if not self.groundedness_scores:
            return 0.0
        return sum(s.score for s in self.groundedness_scores) / len(
            self.groundedness_scores
        )

    @property
    def hallucination_rate(self) -> float:
        """Fraction of answer sentences flagged as unsupported by context."""
        if not self.attributions:
            return 0.0
        return len(self.hallucinated_sentences) / len(self.attributions)

    def score_by_name(self, scorer_name: str) -> float | None:
        """Look up a specific scorer's score by name, or None if absent."""
        for detail in self.groundedness_scores:
            if detail.scorer_name == scorer_name:
                return detail.score
        return None


@dataclass(frozen=True)
class RunResult:
    """The output of one full evaluation run over a dataset."""

    run_id: str
    dataset_path: str
    created_at: str
    results: tuple[EvalResult, ...]

    @staticmethod
    def now_timestamp() -> str:
        """ISO-8601 UTC timestamp used for run identifiers and metadata."""
        return datetime.now(UTC).isoformat()

    @property
    def mean_groundedness(self) -> float:
        """Average groundedness across every case in the run."""
        if not self.results:
            return 0.0
        return sum(r.mean_groundedness for r in self.results) / len(self.results)

    @property
    def mean_hallucination_rate(self) -> float:
        """Average per-case hallucination rate across the run."""
        if not self.results:
            return 0.0
        return sum(r.hallucination_rate for r in self.results) / len(self.results)

    def result_by_case_id(self, case_id: str) -> EvalResult | None:
        """Look up a case's result by id, or None if it is not in this run."""
        for result in self.results:
            if result.case_id == case_id:
                return result
        return None
