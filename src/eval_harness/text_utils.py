"""Small, dependency-free text processing helpers used by the scorers.

Deliberately simple: this project avoids heavyweight NLP dependencies (spaCy,
NLTK downloads) so it installs fast and runs offline. The regex-based sentence
splitter and tokenizer are good enough for scoring RAG answers, not a general
purpose NLP toolkit.
"""

from __future__ import annotations

import re

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?。！？])\s+(?=[^\Ws])", re.UNICODE)
_TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "with",
        "as",
        "by",
        "that",
        "this",
        "it",
        "its",
        "from",
        "than",
        "then",
        "so",
        "such",
        "into",
        "about",
        "over",
        "under",
        "not",
        "no",
    }
)


def split_sentences(text: str) -> list[str]:
    """Split text into sentences using punctuation boundaries.

    Falls back to returning the whole (stripped) text as a single sentence
    when no clear boundary is found, so callers never get an empty list for
    non-empty input.
    """
    stripped = text.strip()
    if not stripped:
        return []
    pieces = [p.strip() for p in _SENTENCE_BOUNDARY.split(stripped) if p.strip()]
    return pieces or [stripped]


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    """Casefolded Unicode word tokenizer with optional stopword removal."""
    tokens = _TOKEN_PATTERN.findall(text.casefold())
    if not drop_stopwords:
        return tokens
    return [token for token in tokens if token not in _STOPWORDS]


def ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    """Return the set of contiguous n-grams from a token list."""
    if n <= 0:
        raise ValueError("n must be a positive integer")
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}
