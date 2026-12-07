"""Shared prompt template and response parsing for real LLM-judge providers."""

from __future__ import annotations

import json
import re

from eval_harness.errors import ProviderConfigurationError
from eval_harness.providers.base import Judgment

JUDGE_PROMPT_TEMPLATE = """You are a strict grader for a RAG system. Given a \
question, retrieved context, and a generated answer, decide how well the \
answer is supported by the context alone.

Question: {question}

Context:
{context}

Answer:
{answer}

Respond with a single JSON object of the form:
{{"score": <float between 0.0 and 1.0>, "reasoning": "<one sentence>"}}
Score 1.0 means every claim in the answer is directly supported by the \
context. Score 0.0 means the answer is unrelated to or contradicts the \
context."""


def parse_judgment(raw_content: str) -> Judgment:
    """Extract a `Judgment` from a raw LLM response containing a JSON object."""
    match = re.search(r"\{.*\}", raw_content, re.DOTALL)
    if not match:
        raise ProviderConfigurationError(
            f"LLM response did not contain a JSON object: {raw_content!r}"
        )
    try:
        payload = json.loads(match.group(0))
        score = float(payload["score"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise ProviderConfigurationError(
            f"LLM response could not be parsed as a judgment: {exc}"
        ) from exc
    if not 0.0 <= score <= 1.0:
        raise ProviderConfigurationError(
            f"LLM judge returned an out-of-range score: {score}"
        )
    return Judgment(score=score, reasoning=str(payload.get("reasoning", "")))
