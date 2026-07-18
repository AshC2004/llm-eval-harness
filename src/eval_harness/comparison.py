"""Diff two evaluation runs to detect regressions and improvements."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from eval_harness.models import RunResult

REGRESSION_THRESHOLD = 0.02


class DeltaStatus(StrEnum):
    """Classification of how a case's score changed between two runs."""

    NEW = "new"
    REMOVED = "removed"
    REGRESSED = "regressed"
    IMPROVED = "improved"
    UNCHANGED = "unchanged"


@dataclass(frozen=True)
class CaseDelta:
    """The change in mean groundedness for a single case between two runs."""

    case_id: str
    baseline_score: float | None
    candidate_score: float | None
    status: DeltaStatus

    @property
    def delta(self) -> float | None:
        """Signed score change, or None when the case is new/removed."""
        if self.baseline_score is None or self.candidate_score is None:
            return None
        return round(self.candidate_score - self.baseline_score, 4)


@dataclass(frozen=True)
class RunComparison:
    """Full comparison report between a baseline run and a candidate run."""

    baseline_run_id: str
    candidate_run_id: str
    case_deltas: tuple[CaseDelta, ...]

    @property
    def regressions(self) -> tuple[CaseDelta, ...]:
        """Cases whose score dropped by more than the regression threshold."""
        return tuple(d for d in self.case_deltas if d.status is DeltaStatus.REGRESSED)

    @property
    def improvements(self) -> tuple[CaseDelta, ...]:
        """Cases whose score rose by more than the regression threshold."""
        return tuple(d for d in self.case_deltas if d.status is DeltaStatus.IMPROVED)

    @property
    def has_regressions(self) -> bool:
        """True if at least one case regressed beyond the threshold."""
        return len(self.regressions) > 0


def compare_runs(
    baseline: RunResult,
    candidate: RunResult,
    threshold: float = REGRESSION_THRESHOLD,
) -> RunComparison:
    """Compare a candidate run against a baseline run, case by case.

    Cases are matched by `case_id`. A case present only in one run is
    reported as `NEW` or `REMOVED` rather than silently skipped.
    """
    baseline_ids = {r.case_id for r in baseline.results}
    candidate_ids = {r.case_id for r in candidate.results}
    all_ids = sorted(baseline_ids | candidate_ids)

    deltas = tuple(
        _delta_for_case(case_id, baseline, candidate, threshold) for case_id in all_ids
    )
    return RunComparison(
        baseline_run_id=baseline.run_id,
        candidate_run_id=candidate.run_id,
        case_deltas=deltas,
    )


def _delta_for_case(
    case_id: str, baseline: RunResult, candidate: RunResult, threshold: float
) -> CaseDelta:
    baseline_result = baseline.result_by_case_id(case_id)
    candidate_result = candidate.result_by_case_id(case_id)

    if baseline_result is None:
        return CaseDelta(
            case_id=case_id,
            baseline_score=None,
            candidate_score=(
                candidate_result.mean_groundedness if candidate_result else None
            ),
            status=DeltaStatus.NEW,
        )
    if candidate_result is None:
        return CaseDelta(
            case_id=case_id,
            baseline_score=baseline_result.mean_groundedness,
            candidate_score=None,
            status=DeltaStatus.REMOVED,
        )

    baseline_score = baseline_result.mean_groundedness
    candidate_score = candidate_result.mean_groundedness
    change = candidate_score - baseline_score

    if change <= -threshold:
        status = DeltaStatus.REGRESSED
    elif change >= threshold:
        status = DeltaStatus.IMPROVED
    else:
        status = DeltaStatus.UNCHANGED

    return CaseDelta(
        case_id=case_id,
        baseline_score=baseline_score,
        candidate_score=candidate_score,
        status=status,
    )
