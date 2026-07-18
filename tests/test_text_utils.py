"""Tests for the sentence splitting and tokenizing helpers."""

from __future__ import annotations

from eval_harness.text_utils import ngrams, split_sentences, tokenize


def test_split_sentences_basic() -> None:
    text = "This is one sentence. This is another one!"
    assert split_sentences(text) == [
        "This is one sentence.",
        "This is another one!",
    ]


def test_split_sentences_empty_string() -> None:
    assert split_sentences("") == []
    assert split_sentences("   ") == []


def test_split_sentences_no_boundary_returns_whole_text() -> None:
    assert split_sentences("no punctuation here") == ["no punctuation here"]


def test_tokenize_lowercases_and_strips_punctuation() -> None:
    tokens = tokenize("Hello, World! 123", drop_stopwords=False)
    assert tokens == ["hello", "world", "123"]


def test_tokenize_drops_stopwords_by_default() -> None:
    tokens = tokenize("the cat is on the mat")
    assert "the" not in tokens
    assert "is" not in tokens
    assert "cat" in tokens
    assert "mat" in tokens


def test_ngrams_bigrams() -> None:
    tokens = ["a", "b", "c"]
    assert ngrams(tokens, 2) == {("a", "b"), ("b", "c")}


def test_ngrams_too_short_returns_empty_set() -> None:
    assert ngrams(["a"], 2) == set()


def test_ngrams_rejects_non_positive_n() -> None:
    import pytest

    with pytest.raises(ValueError):
        ngrams(["a", "b"], 0)
