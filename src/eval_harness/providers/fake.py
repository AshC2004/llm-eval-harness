"""A deterministic fake `EvalProvider` used by tests and offline demos.

No network calls, no API keys. Scores are computed from simple, predictable
rules so tests can assert on exact output, and it doubles as a stand-in for
a real LLM judge when no API key is configured.
"""

from __future__ import annotations

from eval_harness.providers.base import EvalProvider, Judgment
from eval_harness.scorers.tfidf import build_tfidf_vectors, cosine_similarity


class FakeProvider(EvalProvider):
    """Approximates an LLM judge using TF-IDF similarity plus a fixed bias.

    Deterministic and network-free by construction, making it safe for
    automated tests. `fixed_score`, when set, bypasses the heuristic
    entirely so tests can pin an exact expected output.
    """

    def __init__(self, fixed_score: float | None = None) -> None:
        if fixed_score is not None and not 0.0 <= fixed_score <= 1.0:
            raise ValueError("fixed_score must be between 0.0 and 1.0")
        self._fixed_score = fixed_score

    def judge_groundedness(self, question: str, context: str, answer: str) -> Judgment:
        if self._fixed_score is not None:
            return Judgment(
                score=self._fixed_score,
                reasoning="Fixed score returned by FakeProvider for testing.",
            )

        answer_vector, context_vector = build_tfidf_vectors([answer, context])
        similarity = cosine_similarity(answer_vector, context_vector)
        return Judgment(
            score=round(similarity, 4),
            reasoning=(
                "FakeProvider heuristic: TF-IDF similarity between answer and "
                "context used as a stand-in LLM judgment (no API key configured)."
            ),
        )
