"""Per-sentence hallucination detection.

Splits the answer into sentences and attributes each one to the retrieved
context passage it matches best via TF-IDF cosine similarity. A sentence
below `unsupported_threshold` is flagged as an unsupported (likely
hallucinated) claim; between the two thresholds it is marked partial.
"""

from __future__ import annotations

from dataclasses import dataclass

from eval_harness.models import EvalCase, SentenceAttribution, Verdict
from eval_harness.scorers.tfidf import best_match
from eval_harness.text_utils import split_sentences

DEFAULT_UNSUPPORTED_THRESHOLD = 0.15
DEFAULT_SUPPORTED_THRESHOLD = 0.35


@dataclass(frozen=True)
class HallucinationDetector:
    """Attributes each answer sentence to the context passage it best matches."""

    unsupported_threshold: float = DEFAULT_UNSUPPORTED_THRESHOLD
    supported_threshold: float = DEFAULT_SUPPORTED_THRESHOLD

    def __post_init__(self) -> None:
        if not 0.0 <= self.unsupported_threshold <= self.supported_threshold <= 1.0:
            raise ValueError(
                "thresholds must satisfy 0 <= unsupported_threshold <= "
                "supported_threshold <= 1"
            )

    def attribute(self, case: EvalCase) -> tuple[SentenceAttribution, ...]:
        """Return one `SentenceAttribution` per sentence in the answer."""
        sentences = split_sentences(case.answer)
        attributions = [
            self._attribute_sentence(sentence, list(case.context))
            for sentence in sentences
        ]
        return tuple(attributions)

    def _attribute_sentence(
        self, sentence: str, context_passages: list[str]
    ) -> SentenceAttribution:
        matched_passage, similarity = best_match(sentence, context_passages)
        verdict = self._verdict_for(similarity)
        return SentenceAttribution(
            sentence=sentence,
            verdict=verdict,
            similarity=round(similarity, 4),
            best_matching_context=matched_passage,
        )

    def _verdict_for(self, similarity: float) -> Verdict:
        if similarity < self.unsupported_threshold:
            return Verdict.UNSUPPORTED
        if similarity < self.supported_threshold:
            return Verdict.PARTIAL
        return Verdict.SUPPORTED


def hallucinated_only(
    attributions: tuple[SentenceAttribution, ...],
) -> tuple[SentenceAttribution, ...]:
    """Filter attributions down to the ones flagged as unsupported."""
    return tuple(a for a in attributions if a.verdict is Verdict.UNSUPPORTED)
