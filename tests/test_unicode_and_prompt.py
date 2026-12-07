"""Unicode behavior of the tokenizer/splitter and judgment-parse error contract."""

from __future__ import annotations

import pytest

from eval_harness.errors import ProviderConfigurationError
from eval_harness.models import EvalCase
from eval_harness.providers.prompt import parse_judgment
from eval_harness.scorers.ngram import NGramOverlapScorer
from eval_harness.scorers.tfidf_scorer import TfidfSimilarityScorer
from eval_harness.text_utils import split_sentences, tokenize


def test_tokenize_keeps_cjk() -> None:
    assert tokenize("東京は日本の首都です", drop_stopwords=False) != []


def test_tokenize_keeps_accents_casefolded() -> None:
    assert tokenize("Café ÜNÏCODE Straße") == ["café", "ünïcode", "strasse"]


def test_identical_cjk_answer_scores_one() -> None:
    passage = "東京は日本の首都です。人口は約1400万人です。"
    case = EvalCase(
        case_id="cjk",
        question="東京について",
        context=(passage,),
        answer=passage,
    )
    ngram = NGramOverlapScorer(n=2).score(case)
    tfidf = TfidfSimilarityScorer().score(case)
    assert ngram.score == 1.0
    assert tfidf.score == 1.0


def test_split_sentences_accepts_lowercase_continuation() -> None:
    text = "One claim here. after that another follows."
    assert len(split_sentences(text)) == 2


def test_parse_judgment_trailing_junk_is_provider_error() -> None:
    with pytest.raises(ProviderConfigurationError):
        parse_judgment('{"score": 0.5, "reasoning": "ok"} } trailing junk {')


def test_parse_judgment_missing_score_is_provider_error() -> None:
    with pytest.raises(ProviderConfigurationError):
        parse_judgment('{"reasoning": "no score given"}')


def test_parse_judgment_non_numeric_score_is_provider_error() -> None:
    with pytest.raises(ProviderConfigurationError):
        parse_judgment('{"score": "high", "reasoning": "x"}')


def test_parse_judgment_null_payload_is_provider_error() -> None:
    with pytest.raises(ProviderConfigurationError):
        parse_judgment("null")


def test_parse_judgment_valid_still_works() -> None:
    judgment = parse_judgment('Sure! {"score": 0.75, "reasoning": "mostly"} done')
    assert judgment.score == 0.75