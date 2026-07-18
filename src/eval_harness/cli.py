"""Command-line interface for the evaluation harness.

eval-harness run data/sample_dataset.jsonl --output runs/run1.json
eval-harness compare runs/run1.json runs/run2.json
"""

from __future__ import annotations

import sys

import click

from eval_harness.comparison import CaseDelta, DeltaStatus, compare_runs
from eval_harness.dataset import load_dataset
from eval_harness.errors import EvalHarnessError
from eval_harness.runner import evaluate_dataset
from eval_harness.storage import load_run, save_run


@click.group()
def cli() -> None:
    """eval-harness: groundedness scoring and regression tracking for RAG."""


@cli.command()
@click.argument("dataset_path", type=click.Path(exists=True))
@click.option(
    "--output",
    "output_path",
    default=None,
    help="Where to write the run's JSON results. Defaults to runs/<run_id>.json.",
)
@click.option("--run-id", default=None, help="Custom run identifier.")
def run(dataset_path: str, output_path: str | None, run_id: str | None) -> None:
    """Evaluate every case in DATASET_PATH and save the results."""
    try:
        cases = load_dataset(dataset_path)
        result = evaluate_dataset(cases, dataset_path=dataset_path, run_id=run_id)
    except EvalHarnessError as exc:
        raise click.ClickException(str(exc)) from exc

    destination = output_path or f"runs/{result.run_id}.json"
    saved_path = save_run(result, destination)

    click.echo(f"Evaluated {len(result.results)} case(s) from {dataset_path}")
    click.echo(f"Run id: {result.run_id}")
    click.echo(f"Mean groundedness: {result.mean_groundedness:.4f}")
    click.echo(f"Mean hallucination rate: {result.mean_hallucination_rate:.4f}")
    click.echo(f"Saved to: {saved_path}")


@cli.command()
@click.argument("baseline_path", type=click.Path(exists=True))
@click.argument("candidate_path", type=click.Path(exists=True))
@click.option(
    "--threshold",
    default=0.02,
    show_default=True,
    help="Minimum score change to count as a regression or improvement.",
)
def compare(baseline_path: str, candidate_path: str, threshold: float) -> None:
    """Diff CANDIDATE_PATH against BASELINE_PATH and report score deltas."""
    try:
        baseline = load_run(baseline_path)
        candidate = load_run(candidate_path)
    except EvalHarnessError as exc:
        raise click.ClickException(str(exc)) from exc

    comparison = compare_runs(baseline, candidate, threshold=threshold)

    click.echo(
        f"Baseline: {comparison.baseline_run_id}  "
        f"Candidate: {comparison.candidate_run_id}"
    )
    click.echo("")
    for delta in comparison.case_deltas:
        click.echo(_format_delta(delta))

    click.echo("")
    click.echo(
        f"{len(comparison.regressions)} regression(s), "
        f"{len(comparison.improvements)} improvement(s)"
    )

    if comparison.has_regressions:
        sys.exit(1)


def _format_delta(delta: CaseDelta) -> str:
    if delta.status is DeltaStatus.NEW:
        return f"[NEW]       {delta.case_id}: {delta.candidate_score:.4f}"
    if delta.status is DeltaStatus.REMOVED:
        return f"[REMOVED]   {delta.case_id}: was {delta.baseline_score:.4f}"

    arrow = "->"
    line = (
        f"{delta.case_id}: {delta.baseline_score:.4f} {arrow} "
        f"{delta.candidate_score:.4f} ({delta.delta:+.4f})"
    )
    if delta.status is DeltaStatus.REGRESSED:
        return f"[REGRESSED] {line}"
    if delta.status is DeltaStatus.IMPROVED:
        return f"[IMPROVED]  {line}"
    return f"[UNCHANGED] {line}"


if __name__ == "__main__":
    cli()
