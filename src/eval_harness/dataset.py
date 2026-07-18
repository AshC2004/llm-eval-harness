"""Loading and validating JSONL evaluation datasets.

Expected schema, one JSON object per line:

    {
        "id": "case-1",                 # optional, auto-generated if missing
        "question": "...",               # required, non-empty string
        "context": ["...", "..."],       # required, non-empty list[str] (a
                                          # single string is also accepted and
                                          # wrapped in a one-element list)
        "answer": "...",                 # required, non-empty string
        "ground_truth": "...",           # optional string
        "tags": ["rag", "finance"]       # optional list[str]
    }
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from eval_harness.errors import DatasetValidationError
from eval_harness.models import EvalCase

_REQUIRED_STRING_FIELDS = ("question", "answer")


def load_dataset(path: str | Path) -> list[EvalCase]:
    """Load and validate a JSONL dataset file into a list of `EvalCase`.

    Raises `DatasetValidationError` with a line-numbered, human-readable
    message on the first malformed record. Fails fast rather than skipping
    bad rows, so problems in a dataset cannot silently disappear.
    """
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise DatasetValidationError(f"Dataset file not found: {dataset_path}")
    if dataset_path.suffix not in {".jsonl", ".json"}:
        raise DatasetValidationError(
            f"Dataset file must have a .jsonl or .json extension, got: "
            f"{dataset_path.suffix or '(none)'}"
        )

    raw_lines = _read_nonempty_lines(dataset_path)
    if not raw_lines:
        raise DatasetValidationError(f"Dataset file is empty: {dataset_path}")

    cases: list[EvalCase] = []
    seen_ids: set[str] = set()
    for line_number, raw_line in raw_lines:
        record = _parse_json_line(raw_line, line_number, dataset_path)
        case = _validate_record(record, line_number, dataset_path, len(cases))
        if case.case_id in seen_ids:
            raise DatasetValidationError(
                f"{dataset_path}:{line_number}: duplicate case id '{case.case_id}'"
            )
        seen_ids.add(case.case_id)
        cases.append(case)
    return cases


def _read_nonempty_lines(dataset_path: Path) -> list[tuple[int, str]]:
    with dataset_path.open("r", encoding="utf-8") as handle:
        lines = handle.readlines()
    return [
        (index + 1, line.strip()) for index, line in enumerate(lines) if line.strip()
    ]


def _parse_json_line(
    raw_line: str, line_number: int, dataset_path: Path
) -> dict[str, Any]:
    try:
        record = json.loads(raw_line)
    except json.JSONDecodeError as exc:
        raise DatasetValidationError(
            f"{dataset_path}:{line_number}: invalid JSON ({exc.msg})"
        ) from exc
    if not isinstance(record, dict):
        raise DatasetValidationError(
            f"{dataset_path}:{line_number}: expected a JSON object, got "
            f"{type(record).__name__}"
        )
    return record


def _validate_record(
    record: dict[str, Any],
    line_number: int,
    dataset_path: Path,
    index: int,
) -> EvalCase:
    location = f"{dataset_path}:{line_number}"

    for field_name in _REQUIRED_STRING_FIELDS:
        value = record.get(field_name)
        if not isinstance(value, str) or not value.strip():
            raise DatasetValidationError(
                f"{location}: field '{field_name}' must be a non-empty string"
            )

    context = _validate_context(record.get("context"), location)
    case_id = _validate_case_id(record.get("id"), index)
    ground_truth = record.get("ground_truth")
    if ground_truth is not None and not isinstance(ground_truth, str):
        raise DatasetValidationError(
            f"{location}: field 'ground_truth' must be a string if present"
        )
    tags = _validate_tags(record.get("tags"), location)

    return EvalCase(
        case_id=case_id,
        question=record["question"].strip(),
        context=context,
        answer=record["answer"].strip(),
        ground_truth=ground_truth,
        tags=tags,
    )


def _validate_context(raw_context: Any, location: str) -> tuple[str, ...]:
    if isinstance(raw_context, str):
        raw_context = [raw_context]
    if not isinstance(raw_context, list) or not raw_context:
        raise DatasetValidationError(
            f"{location}: field 'context' must be a non-empty string or "
            f"list of strings"
        )
    passages: list[str] = []
    for passage in raw_context:
        if not isinstance(passage, str) or not passage.strip():
            raise DatasetValidationError(
                f"{location}: every 'context' entry must be a non-empty string"
            )
        passages.append(passage.strip())
    return tuple(passages)


def _validate_case_id(raw_id: Any, index: int) -> str:
    if raw_id is None:
        return f"case-{index + 1}"
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise DatasetValidationError("field 'id' must be a non-empty string if present")
    return raw_id.strip()


def _validate_tags(raw_tags: Any, location: str) -> tuple[str, ...]:
    if raw_tags is None:
        return ()
    if not isinstance(raw_tags, list) or not all(
        isinstance(tag, str) for tag in raw_tags
    ):
        raise DatasetValidationError(
            f"{location}: field 'tags' must be a list of strings if present"
        )
    return tuple(raw_tags)
