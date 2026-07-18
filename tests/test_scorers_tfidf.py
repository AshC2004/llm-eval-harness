"""Tests for TF-IDF vectorization, cosine similarity, and the similarity scorer."""

from __future__ import annotations

from eval_harness.models import EvalCase
from eval_harness.scorers.tfidf import (
    best_match,
    build_tfidf_vectors,
    cosine_similarity,
)
from eval_harness.scorers.tfidf_scorer import TfidfSimilarityScorer


def test_cosine_similarity_identical_vectors_is_one() -> None:
    vectors = build_tfidf_vectors(["the cat sat on the mat", "the cat sat on the mat"])
    similarity = cosine_similarity(vectors[0], vectors[1])
    assert similarity > 0.99


def test_cosine_similarity_unrelated_text_is_low() -> None:
    vectors = build_tfidf_vectors(
        ["refund policy for subscriptions", "the database uses postgresql for storage"]
    )
    similarity = cosine_similarity(vectors[0], vectors[1])
    assert similarity < 0.3


def test_cosine_similarity_empty_vector_is_zero() -> None:
    assert cosine_similarity({}, {"a": 1.0}) == 0.0
    assert cosine_similarity({}, {}) == 0.0


def test_best_match_picks_most_similar_candidate() -> None:
    candidates = [
        "the database uses postgresql for structured data",
        "shipping takes seven to fourteen days internationally",
    ]
    matched, score = best_match("what database is used for storage", candidates)
    assert matched == candidates[0]
    assert score > 0.0


def test_best_match_no_candidates_returns_none() -> None:
    matched, score = best_match("anything", [])
    assert matched is None
    assert score == 0.0


def test_tfidf_scorer_grounded_answer_scores_high(grounded_case: EvalCase) -> None:
    scorer = TfidfSimilarityScorer()
    result = scorer.score(grounded_case)
    assert result.scorer_name == "tfidf_cosine_similarity"
    assert result.score > 0.5


def test_tfidf_scorer_hallucinated_answer_scores_low(
    hallucinated_case: EvalCase,
) -> None:
    scorer = TfidfSimilarityScorer()
    result = scorer.score(hallucinated_case)
    assert result.score < 0.5
