"""Pure-Python TF-IDF vectorization and cosine similarity.

No sklearn/numpy dependency: this project keeps its scoring runtime light so
it installs and runs anywhere Python 3.11 does. The vocabulary is built fresh
per comparison (question+context+answer are a small, local corpus), which is
the right tradeoff for scoring individual eval cases rather than building a
persistent index.
"""

from __future__ import annotations

import math
from collections import Counter

from eval_harness.text_utils import tokenize

Vector = dict[str, float]


def build_tfidf_vectors(documents: list[str]) -> list[Vector]:
    """Compute TF-IDF vectors for a small set of documents sharing a corpus.

    Uses standard smoothed IDF: idf(t) = ln((1 + N) / (1 + df(t))) + 1, so
    terms present in every document still receive a positive weight.
    """
    tokenized_docs = [tokenize(doc) for doc in documents]
    doc_count = len(tokenized_docs)

    document_frequency: Counter[str] = Counter()
    for tokens in tokenized_docs:
        document_frequency.update(set(tokens))

    idf: dict[str, float] = {
        term: math.log((1 + doc_count) / (1 + df)) + 1.0
        for term, df in document_frequency.items()
    }

    vectors: list[Vector] = []
    for tokens in tokenized_docs:
        term_frequency = Counter(tokens)
        total_terms = len(tokens) or 1
        vector = {
            term: (count / total_terms) * idf[term]
            for term, count in term_frequency.items()
        }
        vectors.append(vector)
    return vectors


def cosine_similarity(vector_a: Vector, vector_b: Vector) -> float:
    """Cosine similarity between two sparse TF-IDF vectors, 0.0 if either is empty."""
    if not vector_a or not vector_b:
        return 0.0
    shared_terms = vector_a.keys() & vector_b.keys()
    dot_product = sum(vector_a[term] * vector_b[term] for term in shared_terms)
    norm_a = math.sqrt(sum(value * value for value in vector_a.values()))
    norm_b = math.sqrt(sum(value * value for value in vector_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot_product / (norm_a * norm_b)


def best_match(query: str, candidates: list[str]) -> tuple[str | None, float]:
    """Find the candidate most similar to `query` by TF-IDF cosine similarity.

    Returns (None, 0.0) when there are no candidates.
    """
    if not candidates:
        return None, 0.0
    vectors = build_tfidf_vectors([query, *candidates])
    query_vector, candidate_vectors = vectors[0], vectors[1:]
    scored = [
        (candidate, cosine_similarity(query_vector, vector))
        for candidate, vector in zip(candidates, candidate_vectors, strict=True)
    ]
    best_candidate, best_score = max(scored, key=lambda pair: pair[1])
    return best_candidate, best_score
