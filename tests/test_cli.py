"""Tests for the eval-harness CLI (run and compare commands)."""

from __future__ import annotations

import json
from pathlib import Path

from click.testing import CliRunner

from eval_harness.cli import cli


def test_run_command_produces_output_file(
    tmp_path: Path, sample_dataset_path: Path
) -> None:
    runner = CliRunner()
    output_path = tmp_path / "run1.json"

    result = runner.invoke(
        cli, ["run", str(sample_dataset_path), "--output", str(output_path)]
    )

    assert result.exit_code == 0, result.output
    assert output_path.exists()
    assert "Mean groundedness" in result.output

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert len(payload["results"]) == 8


def test_run_command_with_malformed_dataset_fails_clearly(tmp_path: Path) -> None:
    bad_dataset = tmp_path / "bad.jsonl"
    bad_dataset.write_text('{"question": "Q?"}\n', encoding="utf-8")

    runner = CliRunner()
    result = runner.invoke(cli, ["run", str(bad_dataset)])

    assert result.exit_code != 0
    assert "answer" in result.output


def test_compare_command_reports_no_regressions_for_identical_runs(
    tmp_path: Path, sample_dataset_path: Path
) -> None:
    runner = CliRunner()
    run1 = tmp_path / "run1.json"
    run2 = tmp_path / "run2.json"

    runner.invoke(
        cli, ["run", str(sample_dataset_path), "--output", str(run1), "--run-id", "r1"]
    )
    runner.invoke(
        cli, ["run", str(sample_dataset_path), "--output", str(run2), "--run-id", "r2"]
    )

    result = runner.invoke(cli, ["compare", str(run1), str(run2)])

    assert result.exit_code == 0, result.output
    assert "0 regression(s)" in result.output


def test_compare_command_exits_nonzero_on_regression(tmp_path: Path) -> None:
    run1 = tmp_path / "run1.json"
    run2 = tmp_path / "run2.json"
    run1.write_text(
        json.dumps(
            {
                "run_id": "r1",
                "dataset_path": "d.jsonl",
                "created_at": "2026-01-01T00:00:00+00:00",
                "results": [
                    {
                        "case_id": "c1",
                        "question": "Q?",
                        "answer": "A.",
                        "groundedness_scores": [
                            {"scorer_name": "dummy", "score": 0.9, "reasoning": None}
                        ],
                        "attributions": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    run2.write_text(
        json.dumps(
            {
                "run_id": "r2",
                "dataset_path": "d.jsonl",
                "created_at": "2026-01-02T00:00:00+00:00",
                "results": [
                    {
                        "case_id": "c1",
                        "question": "Q?",
                        "answer": "A.",
                        "groundedness_scores": [
                            {"scorer_name": "dummy", "score": 0.2, "reasoning": None}
                        ],
                        "attributions": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    runner = CliRunner()
    result = runner.invoke(cli, ["compare", str(run1), str(run2)])

    assert result.exit_code == 1
    assert "REGRESSED" in result.output
    assert "1 regression(s)" in result.output


def test_compare_command_missing_run_fails_clearly(tmp_path: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["compare", str(tmp_path / "missing1.json"), str(tmp_path / "missing2.json")],
    )
    assert result.exit_code != 0
