"""Deterministic groundedness scorer based on n-gram overlap.

Measures what fraction of the answer's n-grams also appear somewhere in the
retrieved context. Cheap, dependency-free, and a reasonable first-pass signal
before reaching for an LLM judge.
"""

from __future__ import annotations

from eval_harness.models import EvalCase, ScoreDetail
from eval_harness.scorers.base import GroundednessScorer
from eval_harness.text_utils import ngrams, tokenize


class NGramOverlapScorer(GroundednessScorer):
    """Scores groundedness as the overlap of answer n-grams with context n-grams."""

    def __init__(self, n: int = 2) -> None:
        if n <= 0:
            raise ValueError("n must be a positive integer")
        self._n = n

    @property
    def name(self) -> str:
        return f"ngram_overlap_{self._n}"

    def score(self, case: EvalCase) -> ScoreDetail:
        answer_tokens = tokenize(case.answer)
        context_tokens = tokenize(case.context_text)

        answer_ngrams = ngrams(answer_tokens, self._n)
        context_ngrams = ngrams(context_tokens, self._n)

        if not answer_ngrams:
            return ScoreDetail(
                scorer_name=self.name,
                score=0.0,
                reasoning="Answer produced no n-grams (too short after tokenizing).",
            )

        overlap = answer_ngrams & context_ngrams
        overlap_ratio = len(overlap) / len(answer_ngrams)
        reasoning = (
            f"{len(overlap)}/{len(answer_ngrams)} answer {self._n}-grams also "
            f"appear in the retrieved context."
        )
        return ScoreDetail(
            scorer_name=self.name, score=round(overlap_ratio, 4), reasoning=reasoning
        )
