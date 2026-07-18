"""eval-harness: an automated evaluation pipeline for RAG and agent outputs.

Scores groundedness/faithfulness of (question, context, answer) triples,
flags likely hallucinated claims via per-sentence attribution, and tracks
score regressions across evaluation runs.
"""

from eval_harness.models import EvalCase, EvalResult, RunResult, ScoreDetail
from eval_harness.runner import evaluate_case, evaluate_dataset

__version__ = "0.1.0"

__all__ = [
    "EvalCase",
    "EvalResult",
    "RunResult",
    "ScoreDetail",
    "evaluate_case",
    "evaluate_dataset",
    "__version__",
]
