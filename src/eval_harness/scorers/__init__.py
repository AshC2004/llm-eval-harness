"""Groundedness/faithfulness scorers.

Every scorer implements `GroundednessScorer` (see `base.py`) and returns a
`ScoreDetail`. Combine scorers freely: the runner applies whichever list is
configured and records each one's score independently.
"""

from eval_harness.scorers.base import GroundednessScorer
from eval_harness.scorers.hallucination import HallucinationDetector, hallucinated_only
from eval_harness.scorers.llm_judge import LLMJudgeScorer
from eval_harness.scorers.ngram import NGramOverlapScorer
from eval_harness.scorers.tfidf_scorer import TfidfSimilarityScorer

__all__ = [
    "GroundednessScorer",
    "HallucinationDetector",
    "hallucinated_only",
    "LLMJudgeScorer",
    "NGramOverlapScorer",
    "TfidfSimilarityScorer",
]
