# llm-eval-harness

[![tests](https://github.com/AshC2004/llm-eval-harness/actions/workflows/tests.yml/badge.svg)](https://github.com/AshC2004/llm-eval-harness/actions/workflows/tests.yml)

An automated evaluation pipeline for RAG and agent outputs: groundedness scoring, hallucination detection, and regression tracking across evaluation runs. Built to be a small, honest version of what tools like Ragas or Maxim AI do for LLM evaluation.

Given a `(question, retrieved_context, answer)` triple, the harness scores whether the answer is actually supported by the context, flags individual sentences that are not attributable to any retrieved passage, and lets you diff two evaluation runs to catch regressions before they ship.

## Why this exists

Most "does my RAG answer make sense" checks are either a single opaque LLM-judge call with no baseline to compare against, or nothing at all. This harness treats evaluation as a first-class pipeline with:

- Deterministic scorers that need no API key and produce the same score every time.
- An LLM-judge scorer behind an abstract provider interface, so a real judge is opt-in and testable with a fake.
- Persisted run history so "did this change make things worse" has an actual answer, not a guess.

## Feature overview

| Capability | How it works |
|---|---|
| Groundedness scoring | N-gram overlap and TF-IDF cosine similarity between answer and context, both dependency-free |
| LLM-judge scoring | Pluggable `EvalProvider` interface; ships with a fake provider for tests plus optional OpenAI and Anthropic backends |
| Hallucination detection | Splits the answer into sentences, attributes each to its best-matching context passage, flags anything below a similarity threshold as unsupported |
| Regression tracking | Every run is persisted as JSON; `compare` diffs two runs case by case and reports score deltas |
| CLI | `eval-harness run` and `eval-harness compare`, built on Click |
| Dataset validation | JSONL schema checked at load time with line-numbered error messages, fails fast on malformed input |

## Architecture

```
dataset.jsonl
     |
     v
dataset.py ---------> EvalCase (question, context, answer, ground_truth, tags)
     |
     v
runner.py  ---------> for each case: run every configured scorer + the hallucination detector
     |                        |                              |
     |                        v                              v
     |                 scorers/ngram.py              scorers/hallucination.py
     |                 scorers/tfidf_scorer.py          (per-sentence attribution
     |                 scorers/llm_judge.py --------->     via scorers/tfidf.py)
     |                        |
     |                        v
     |                 providers/base.py (EvalProvider ABC)
     |                        |
     |          +-------------+-------------+
     |          v             v             v
     |    providers/fake  providers/openai  providers/anthropic
     v
RunResult (immutable, one EvalResult per case)
     |
     v
storage.py ----------> JSON file on disk (runs/<run_id>.json)
     |
     v
comparison.py --------> diff two RunResults into per-case score deltas
     |
     v
cli.py ----------------> eval-harness run / eval-harness compare
```

Package layout (`src/eval_harness/`):

```
models.py                 Immutable dataclasses: EvalCase, EvalResult, RunResult, ScoreDetail, SentenceAttribution
errors.py                 DatasetValidationError, RunNotFoundError, ProviderConfigurationError
dataset.py                JSONL loading and schema validation
text_utils.py             Dependency-free sentence splitting, tokenizing, n-grams
runner.py                 Orchestrates scorers + hallucination detector over a dataset
storage.py                Save/load RunResult as JSON
comparison.py             Diff two runs into per-case score deltas
cli.py                    Click CLI: run, compare
scorers/
  base.py                 GroundednessScorer ABC
  ngram.py                N-gram overlap scorer
  tfidf.py                Pure-Python TF-IDF vectorization + cosine similarity
  tfidf_scorer.py         TF-IDF based groundedness scorer
  hallucination.py        Per-sentence attribution and hallucination flagging
  llm_judge.py            Scorer that delegates to an EvalProvider
providers/
  base.py                 EvalProvider ABC + Judgment dataclass
  fake.py                 Deterministic offline provider used in tests
  prompt.py               Shared judge prompt template + response parsing
  openai_provider.py      Optional OpenAI-backed judge (lazy import, needs OPENAI_API_KEY)
  anthropic_provider.py   Optional Anthropic-backed judge (lazy import, needs ANTHROPIC_API_KEY)
```

Every module stays small and single-purpose on principle: the largest file in the package is under 200 lines.

## Scoring methodology

**N-gram overlap** (`scorers/ngram.py`): tokenizes the answer and context, builds n-gram sets from both (unigrams and bigrams by default), and scores the fraction of answer n-grams that also appear in the context. Cheap, deterministic, catches copy-paste-style groundedness well but is blind to paraphrase.

**TF-IDF cosine similarity** (`scorers/tfidf.py`, `scorers/tfidf_scorer.py`): builds TF-IDF vectors for the answer and the concatenated context over a small shared vocabulary, then scores cosine similarity between them. Handles paraphrase better than raw overlap since it weights by term rarity rather than exact match.

**Hallucination detection** (`scorers/hallucination.py`): splits the answer into sentences, and for each sentence finds the single best-matching context passage by TF-IDF cosine similarity. A sentence below `unsupported_threshold` (default 0.15) is flagged `unsupported`; between the two thresholds it is `partial`; above `supported_threshold` (default 0.35) it is `supported`. This is the same idea behind Ragas's answer-relevance and faithfulness metrics, implemented without an LLM call.

**LLM-judge scoring** (`scorers/llm_judge.py`): delegates to any `EvalProvider` implementation via a single `judge_groundedness(question, context, answer) -> Judgment` method. Automated tests always inject `FakeProvider`, which is deterministic and makes zero network calls. `OpenAIProvider` and `AnthropicProvider` are available for real use, reading `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` from the environment and raising a clear `ProviderConfigurationError` if the key or the optional SDK dependency is missing, rather than silently falling back to a stub.

### Measured: separation study, including the hard cases

`benchmarks/cross_scorer_study.py` runs three scorers on the 52 labeled (context, draft) pairs from [fin-crm](https://github.com/AshC2004/fin-crm)'s gate: 40 **easy** (grounded drafts vs foreign-vocabulary fabrications) and 12 **hard** (status-flip fabrications built from context tokens; grounded heavy paraphrases).

Easy subset — best-threshold separation:

| Scorer | Accuracy (easy) |
|---|---|
| Serve-gate token overlap | **100%** @ 0.40 |
| TF-IDF cosine | **100%** @ 0.20 |
| Bigram overlap | 95% @ 0.05 |

Hard subset — where every lexical scorer breaks:

| Scorer | Accuracy (hard) | Why |
|---|---|---|
| Serve-gate token overlap | 25% | status-flips score ~1.0, paraphrases ~0.0 — inverted |
| TF-IDF cosine | 50% | same inversion, softer margins |
| Bigram overlap | 50% | paraphrase shares no bigrams; flips share many |

The honest conclusion: **no lexical scorer separates status-flip fabrications from grounded paraphrase** — the classes overlap because the signal is semantic (did a commitment change?), not lexical. Overall accuracies land at 77/77/73%. This is the measured case for the two-layer design: cheap lexical gate at serve time for the common foreign-vocabulary failure, sentence-level attribution + human review for the rest. `ground_truth`/NLI-style checking is the upgrade path; a bigger token count is not. Regenerate: script + `benchmarks/gate_study/results.json`. 52 pairs is smoke-scale, and the split — not a single number — is the claim.

## Installation

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/AshC2004/llm-eval-harness.git
cd llm-eval-harness
uv sync --group dev
```

## Usage

Run the bundled example dataset (8 realistic RAG QA cases, three of them deliberately containing a fabricated claim):

```bash
uv run eval-harness run data/sample_dataset.jsonl --output runs/run1.json
```

```
Evaluated 8 case(s) from data/sample_dataset.jsonl
Run id: 9a3c6377df18
Mean groundedness: 0.4589
Mean hallucination rate: 0.2500
Saved to: runs/run1.json
```

Make a change (swap in a different prompt, retriever, or model), run again, then compare:

```bash
uv run eval-harness run data/sample_dataset.jsonl --output runs/run2.json --run-id after-change
uv run eval-harness compare runs/run1.json runs/run2.json
```

```
Baseline: 9a3c6377df18  Candidate: after-change

case-01: 0.6032 -> 0.6032 (+0.0000)
case-02: 0.6019 -> 0.5811 (-0.0208)
[REGRESSED] case-03: 0.0000 -> 0.0000 (+0.0000)
...

1 regression(s), 0 improvement(s)
```

`compare` exits with status code 1 if any case regressed beyond `--threshold` (default `0.02`), so it can gate a CI pipeline.

### Using the LLM-judge scorer with a real provider

```python
from eval_harness.providers.anthropic_provider import AnthropicProvider
from eval_harness.scorers.llm_judge import LLMJudgeScorer
from eval_harness.runner import evaluate_dataset
from eval_harness.dataset import load_dataset

cases = load_dataset("data/sample_dataset.jsonl")
scorers = [LLMJudgeScorer(provider=AnthropicProvider())]  # needs ANTHROPIC_API_KEY
run = evaluate_dataset(cases, dataset_path="data/sample_dataset.jsonl", scorers=scorers)
```

No API key, no problem: swap in `FakeProvider()` for the same interface with zero network calls, which is exactly what the test suite does.

### Dataset format

One JSON object per line:

```json
{"id": "case-01", "question": "...", "context": ["passage one", "passage two"], "answer": "...", "ground_truth": "...", "tags": ["billing"]}
```

`id`, `ground_truth`, and `tags` are optional. `context` accepts either a list of passages or a single string. Malformed rows fail immediately with a line-numbered error message, for example:

```
data/bad.jsonl:3: field 'answer' must be a non-empty string
```

## Tech stack

- Python 3.11, type hints throughout
- `click` for the CLI
- `uv` for dependency management and the build backend
- `pytest` + `pytest-cov` for tests, `black` + `isort` + `ruff` for formatting and linting
- No required third-party dependency for scoring: n-gram overlap and TF-IDF are implemented from scratch in the standard library
- Optional `openai` / `anthropic` extras for the real LLM-judge providers

## Development

```bash
uv run pytest                             # run the test suite (72 tests, no network calls)
uv run pytest --cov-report=term-missing   # with coverage detail
uv run black src tests                    # format
uv run isort src tests                    # sort imports
uv run ruff check src tests               # lint
```

## Design notes

- Every scorer implements the same `GroundednessScorer` abstract base class, so adding a new scoring strategy means writing one class with a `score(case) -> ScoreDetail` method and registering it in `runner.default_scorers()` or passing it explicitly.
- All data models are frozen dataclasses. Nothing in the pipeline mutates a result in place, every transformation returns a new object.
- Run artifacts are plain JSON rather than SQLite so they stay diffable in git and readable without any tooling, matching how the project wants evaluation history treated: as data worth reviewing, not a black box.
