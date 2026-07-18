"""Shared pytest fixtures for the eval_harness test suite."""

from __future__ import annotations

from pathlib import Path

import pytest

from eval_harness.models import EvalCase

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DATASET_PATH = REPO_ROOT / "data" / "sample_dataset.jsonl"


@pytest.fixture
def grounded_case() -> EvalCase:
    """An answer that is fully supported by its context."""
    return EvalCase(
        case_id="grounded-1",
        question="What is the refund policy?",
        context=("Refunds are issued in full within 14 days of purchase.",),
        answer="Refunds are issued in full within 14 days of purchase.",
    )


@pytest.fixture
def hallucinated_case() -> EvalCase:
    """An answer containing a claim not present anywhere in the context."""
    return EvalCase(
        case_id="hallucinated-1",
        question="What database does the product use?",
        context=("The application stores data in PostgreSQL.",),
        answer="The product uses MongoDB as its primary database.",
    )


@pytest.fixture
def mixed_case() -> EvalCase:
    """An answer with one supported sentence and one fabricated sentence."""
    return EvalCase(
        case_id="mixed-1",
        question="What certifications and support does the company offer?",
        context=("The company is SOC 2 Type II certified.",),
        answer=(
            "The company is SOC 2 Type II certified. "
            "The company also offers a lifetime money back guarantee on all plans."
        ),
    )


@pytest.fixture
def sample_dataset_path() -> Path:
    """Path to the bundled example dataset used for end-to-end tests."""
    return SAMPLE_DATASET_PATH
