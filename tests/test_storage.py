"""Tests for saving and loading run results as JSON."""

from __future__ import annotations

from pathlib import Path

import pytest

from eval_harness.dataset import load_dataset
from eval_harness.errors import RunNotFoundError
from eval_harness.runner import evaluate_dataset
from eval_harness.storage import load_run, save_run


def test_save_and_load_round_trip(tmp_path: Path, sample_dataset_path: Path) -> None:
    cases = load_dataset(sample_dataset_path)
    run = evaluate_dataset(
        cases, dataset_path=str(sample_dataset_path), run_id="test-run"
    )

    output_path = tmp_path / "runs" / "test-run.json"
    saved_path = save_run(run, output_path)
    assert saved_path == output_path
    assert output_path.exists()

    loaded = load_run(output_path)
    assert loaded.run_id == run.run_id
    assert loaded.dataset_path == run.dataset_path
    assert len(loaded.results) == len(run.results)
    assert loaded.mean_groundedness == pytest.approx(run.mean_groundedness)
    assert loaded.mean_hallucination_rate == pytest.approx(run.mean_hallucination_rate)

    first_loaded = loaded.results[0]
    first_original = run.results[0]
    assert first_loaded.case_id == first_original.case_id
    assert first_loaded.groundedness_scores == first_original.groundedness_scores
    assert first_loaded.attributions == first_original.attributions


def test_save_creates_parent_directories(
    tmp_path: Path, sample_dataset_path: Path
) -> None:
    cases = load_dataset(sample_dataset_path)
    run = evaluate_dataset(cases, dataset_path=str(sample_dataset_path))
    nested_path = tmp_path / "a" / "b" / "c" / "run.json"

    save_run(run, nested_path)
    assert nested_path.exists()


def test_load_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(RunNotFoundError, match="not found"):
        load_run(tmp_path / "missing.json")


def test_load_invalid_json_raises(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{not json", encoding="utf-8")
    with pytest.raises(RunNotFoundError, match="not valid JSON"):
        load_run(bad_file)


def test_load_schema_mismatch_raises(tmp_path: Path) -> None:
    bad_file = tmp_path / "wrong_schema.json"
    bad_file.write_text('{"unexpected": "shape"}', encoding="utf-8")
    with pytest.raises(RunNotFoundError, match="does not match"):
        load_run(bad_file)
