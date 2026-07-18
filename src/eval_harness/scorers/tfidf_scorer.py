"""Groundedness scorer based on TF-IDF cosine similarity."""

from __future__ import annotations

from eval_harness.models import EvalCase, ScoreDetail
from eval_harness.scorers.base import GroundednessScorer
from eval_harness.scorers.tfidf import build_tfidf_vectors, cosine_similarity


class TfidfSimilarityScorer(GroundednessScorer):
    """Scores groundedness as the TF-IDF cosine similarity of answer to context."""

    @property
    def name(self) -> str:
        return "tfidf_cosine_similarity"

    def score(self, case: EvalCase) -> ScoreDetail:
        answer_vector, context_vector = build_tfidf_vectors(
            [case.answer, case.context_text]
        )
        similarity = cosine_similarity(answer_vector, context_vector)
        return ScoreDetail(
            scorer_name=self.name,
            score=round(similarity, 4),
            reasoning=(
                "Cosine similarity between the TF-IDF vector of the answer "
                "and the TF-IDF vector of the concatenated retrieved context."
            ),
        )
