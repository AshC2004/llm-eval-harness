"""Tests for dataset loading and schema validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from eval_harness.dataset import load_dataset
from eval_harness.errors import DatasetValidationError


def test_loads_sample_dataset(sample_dataset_path: Path) -> None:
    cases = load_dataset(sample_dataset_path)
    assert len(cases) == 8
    assert cases[0].case_id == "case-01"
    assert cases[0].context == (
        "Customers who cancel within 14 days of purchase receive a full refund.",
        "After 14 days, refunds are prorated based on unused subscription time.",
    )


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(DatasetValidationError, match="not found"):
        load_dataset(tmp_path / "does_not_exist.jsonl")


def test_wrong_extension_raises(tmp_path: Path) -> None:
    bad_file = tmp_path / "dataset.txt"
    bad_file.write_text("{}", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="extension"):
        load_dataset(bad_file)


def test_empty_file_raises(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="empty"):
        load_dataset(empty_file)


def test_invalid_json_raises(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.jsonl"
    bad_file.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="invalid JSON"):
        load_dataset(bad_file)


def test_missing_required_field_raises(tmp_path: Path) -> None:
    bad_file = tmp_path / "missing_field.jsonl"
    bad_file.write_text('{"question": "Q?", "context": ["c"]}\n', encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="answer"):
        load_dataset(bad_file)


def test_missing_context_raises(tmp_path: Path) -> None:
    bad_file = tmp_path / "missing_context.jsonl"
    bad_file.write_text('{"question": "Q?", "answer": "A."}\n', encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="context"):
        load_dataset(bad_file)


def test_string_context_is_wrapped(tmp_path: Path) -> None:
    dataset_file = tmp_path / "string_context.jsonl"
    dataset_file.write_text(
        '{"question": "Q?", "context": "a single passage", "answer": "A."}\n',
        encoding="utf-8",
    )
    cases = load_dataset(dataset_file)
    assert cases[0].context == ("a single passage",)


def test_duplicate_ids_raise(tmp_path: Path) -> None:
    dataset_file = tmp_path / "dupes.jsonl"
    dataset_file.write_text(
        '{"id": "x", "question": "Q1?", "context": ["c"], "answer": "A1."}\n'
        '{"id": "x", "question": "Q2?", "context": ["c"], "answer": "A2."}\n',
        encoding="utf-8",
    )
    with pytest.raises(DatasetValidationError, match="duplicate"):
        load_dataset(dataset_file)


def test_auto_generated_ids(tmp_path: Path) -> None:
    dataset_file = tmp_path / "no_ids.jsonl"
    dataset_file.write_text(
        '{"question": "Q1?", "context": ["c"], "answer": "A1."}\n'
        '{"question": "Q2?", "context": ["c"], "answer": "A2."}\n',
        encoding="utf-8",
    )
    cases = load_dataset(dataset_file)
    assert [c.case_id for c in cases] == ["case-1", "case-2"]


def test_blank_lines_are_skipped(tmp_path: Path) -> None:
    dataset_file = tmp_path / "with_blanks.jsonl"
    dataset_file.write_text(
        '{"question": "Q1?", "context": ["c"], "answer": "A1."}\n'
        "\n"
        '{"question": "Q2?", "context": ["c"], "answer": "A2."}\n',
        encoding="utf-8",
    )
    cases = load_dataset(dataset_file)
    assert len(cases) == 2
