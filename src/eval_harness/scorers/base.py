"""Abstract interface every groundedness scorer implements."""

from __future__ import annotations

from abc import ABC, abstractmethod

from eval_harness.models import EvalCase, ScoreDetail


class GroundednessScorer(ABC):
    """A scorer answers: is this answer supported by this context?

    Implementations must be side-effect free and deterministic given the
    same inputs, with the sole exception of LLM-judge scorers whose
    underlying provider may be non-deterministic.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Short, stable identifier used as the score's key in reports."""

    @abstractmethod
    def score(self, case: EvalCase) -> ScoreDetail:
        """Produce a single groundedness score (0.0 to 1.0) for one case."""
