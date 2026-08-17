"""Flaky test detection: run the suite N times, compare per-test outcomes by node ID.

The safety/correctness requirement this exists to satisfy: don't confuse genuine
flakiness (real non-determinism — timing, network, shared state, unseeded
randomness in the code under test) with order-dependent failures (a test that
fails deterministically whenever some other test runs before it, which is a real
bug but a *different* one, and would otherwise look identical to genuine flakiness
if test order shuffled between runs). We neutralize known order-randomizing pytest
plugins so order is identical across every run — anything that still disagrees
between runs despite identical order is genuine flakiness by elimination.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Protocol

from test_intelligence.db.models import FlakyReport, TestOutcome
from test_intelligence.db.queries import get_or_create_repository
from test_intelligence.db.session import session_scope
from test_intelligence.runners.pytest_runner import PytestRunFailedError, run_pytest_and_parse
from test_intelligence.safety import validate_repo_path

MIN_RUNS_FOR_COMPARISON = 2

# Passing "-p no:X" for a plugin that isn't installed in the target repo is a safe
# no-op (verified empirically) — so it's always safe to defensively neutralize both
# common test-order-randomizing plugins regardless of what's actually installed.
_FIXED_ORDER_ARGS = ["-p", "no:randomly", "-p", "no:random_order"]


class ProgressReporter(Protocol):
    """The one method we need from FastMCP's Context — kept as a narrow structural
    type so this module doesn't have to import FastMCP just to report progress,
    and can be unit-tested without a real MCP session backing it.
    """

    async def report_progress(
        self, progress: float, total: float | None = None, message: str | None = None
    ) -> None: ...


async def detect_flaky_tests_impl(
    repo_path: str, runs: int, progress: ProgressReporter | None = None
) -> dict[str, Any]:
    if runs < MIN_RUNS_FOR_COMPARISON:
        return {
            "status": "error",
            "error": "insufficient_runs",
            "message": (
                f"runs must be at least {MIN_RUNS_FOR_COMPARISON} to detect "
                f"inconsistency across runs (got {runs})."
            ),
        }

    # Validated once up front so a bad path fails immediately, not after N-1 wasted runs.
    resolved_repo = validate_repo_path(repo_path)

    observations: dict[str, list[TestOutcome]] = defaultdict(list)
    run_failures: list[str] = []

    for run_number in range(1, runs + 1):
        if progress is not None:
            await progress.report_progress(
                run_number - 1, runs, f"Running suite (run {run_number} of {runs})"
            )
        try:
            _, outcome = await run_pytest_and_parse(
                str(resolved_repo), extra_args=_FIXED_ORDER_ARGS
            )
        except PytestRunFailedError as exc:
            run_failures.append(f"run {run_number}: {exc}")
            continue

        for result in outcome.results:
            observations[result.node_id].append(result.outcome)

    if progress is not None:
        await progress.report_progress(runs, runs, "Done")

    completed_runs = runs - len(run_failures)
    if completed_runs < MIN_RUNS_FOR_COMPARISON:
        return {
            "status": "error",
            "error": "too_many_run_failures",
            "message": (
                f"Only {completed_runs} of {runs} requested runs completed "
                "successfully — need at least 2 to compare."
            ),
            "run_failures": run_failures,
        }

    flaky_tests = []
    for node_id, outcomes in observations.items():
        if len(set(outcomes)) <= 1:
            continue  # every observed outcome agreed — not flaky

        majority_outcome, majority_count = Counter(outcomes).most_common(1)[0]
        inconsistency_count = len(outcomes) - majority_count
        flaky_tests.append(
            {
                "node_id": node_id,
                "runs_observed": len(outcomes),
                "inconsistency_count": inconsistency_count,
                "flakiness_rate": round(inconsistency_count / len(outcomes), 3),
                "outcomes": [o.value for o in outcomes],
                "majority_outcome": majority_outcome.value,
            }
        )
    flaky_tests.sort(key=lambda t: t["flakiness_rate"], reverse=True)

    async with session_scope() as session:
        repo = await get_or_create_repository(session, resolved_repo)
        repo_id = repo.id
        if flaky_tests:
            session.add_all(
                [
                    FlakyReport(
                        repo_id=repo.id,
                        node_id=t["node_id"],
                        runs_observed=t["runs_observed"],
                        inconsistency_count=t["inconsistency_count"],
                    )
                    for t in flaky_tests
                ]
            )

    return {
        "status": "ok",
        "repo_id": repo_id,
        "runs_requested": runs,
        "runs_completed": completed_runs,
        "total_tests_observed": len(observations),
        "flaky_test_count": len(flaky_tests),
        "flaky_tests": flaky_tests,
        "run_failures": run_failures,
    }
