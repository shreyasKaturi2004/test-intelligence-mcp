"""The MCP server itself.

MCP (Model Context Protocol) is a wire protocol that lets an AI agent (an "MCP
client" — Claude Code, Claude Desktop, etc.) discover and call tools exposed by a
separate process (an "MCP server" — this one), mid-conversation. The client and
server talk JSON-RPC over a transport; for a locally-run server like this one, that
transport is stdio — the client launches this process and talks to it over its
stdin/stdout, no network port involved.

FastMCP is the SDK that makes writing the server side of that almost invisible:
`FastMCP(...)` creates the server, and `@mcp.tool` turns a plain typed Python
function into something a client can discover and call. FastMCP inspects the
function's type hints to build the JSON schema the client uses to know what
arguments a tool takes, and parses the docstring (Google/NumPy/Sphinx style —
we use Google style, with an "Args:" section) to attach a human/LLM-readable
description to the tool itself and to each argument. None of that schema is
hand-written; it's derived from the signature and docstring below.

This module currently registers all six tools with real, typed signatures and
docstrings, but placeholder bodies — Milestones 4 through 8 replace each
placeholder with a real implementation one at a time.
"""

from __future__ import annotations

import logging
from typing import Any

from fastmcp import Context, FastMCP

from test_intelligence.config import settings
from test_intelligence.db.queries import get_test_history as get_test_history_query
from test_intelligence.db.session import session_scope
from test_intelligence.flaky.detector import detect_flaky_tests_impl
from test_intelligence.ml.prediction import predict_pr_risk_impl
from test_intelligence.ml.training import train_risk_model_impl
from test_intelligence.runners.coverage_runner import analyze_coverage_impl
from test_intelligence.runners.record_run import record_test_run_impl

logging.basicConfig(level=settings.ti_log_level)
logger = logging.getLogger(__name__)

mcp: FastMCP = FastMCP(
    name="test-intelligence",
    instructions=(
        "Analyses Python repositories' test health: coverage, flaky tests, and "
        "ML-based pull-request risk prediction. Call record_test_run to build up "
        "history in the database before relying on get_test_history or "
        "train_risk_model — they only see what's already been recorded."
    ),
)


@mcp.tool
async def analyze_coverage(repo_path: str, test_path: str | None = None) -> dict[str, Any]:
    """Run the test suite with coverage and report real, per-file coverage numbers.

    Executes pytest with pytest-cov against the target repository, then parses the
    machine-readable coverage.json report it produces (never the human-readable
    terminal summary) to compute overall coverage percentage, per-file coverage,
    and uncovered line counts.

    Args:
        repo_path: Absolute path to the Python repository to analyse. Must resolve
            to a location under one of this server's allowed repo roots.
        test_path: Optional path, relative to repo_path, restricting which tests to
            run (e.g. "tests/unit"). Defaults to the whole test suite.

    Returns:
        Overall coverage percentage, a per-file breakdown, and uncovered line counts.
    """
    return await analyze_coverage_impl(repo_path, test_path)


@mcp.tool
async def detect_flaky_tests(
    repo_path: str, runs: int = 5, ctx: Context | None = None
) -> dict[str, Any]:
    """Run the test suite multiple times and flag tests with inconsistent outcomes.

    Runs the full suite `runs` times, comparing each test's outcome (by its stable
    pytest node ID) across runs. A test that passes in some runs and fails in
    others is reported as flaky, along with its flakiness rate. Test order and
    random seeds are controlled so genuine flakiness isn't confused with
    order-dependent or environment-dependent failures.

    Args:
        repo_path: Absolute path to the Python repository to analyse. Must resolve
            to a location under one of this server's allowed repo roots.
        runs: How many times to run the suite. Higher values give more confidence
            but take proportionally longer. Defaults to 5.

    Returns:
        The list of tests with inconsistent outcomes across runs, each with a
        flakiness rate (inconsistent runs / total runs).
    """
    return await detect_flaky_tests_impl(repo_path, runs, progress=ctx)


@mcp.tool
async def predict_pr_risk(repo_path: str, base_ref: str = "main") -> dict[str, Any]:
    """Diff the current branch against a base ref and rank changed files by predicted risk.

    Computes the file-level diff between HEAD and base_ref, extracts the same
    features the risk model was trained on for each changed file (churn, historical
    failure count, current coverage, etc.), and runs them through the trained
    GradientBoostingClassifier to produce a ranked risk score per file.

    Args:
        repo_path: Absolute path to the Python repository to analyse. Must resolve
            to a location under one of this server's allowed repo roots.
        base_ref: The git ref to diff the current branch against, e.g. "main" or a
            commit SHA. Defaults to "main".

    Returns:
        Changed files ranked by predicted risk probability, highest first.
    """
    return await predict_pr_risk_impl(repo_path, base_ref)


@mcp.tool
async def record_test_run(repo_path: str) -> dict[str, Any]:
    """Execute the test suite once and persist the results to the database.

    This is the explicit, distinct step that builds up the training data other
    tools (get_test_history, train_risk_model) rely on — it never runs implicitly
    as a side effect of another tool, so it's always clear when history is being
    written versus just read or analysed.

    Args:
        repo_path: Absolute path to the Python repository to run. Must resolve to
            a location under one of this server's allowed repo roots.

    Returns:
        The persisted test run's ID along with pass/fail/skip counts and duration.
    """
    return await record_test_run_impl(repo_path)


@mcp.tool
async def get_test_history(file_path: str | None = None, limit: int = 50) -> dict[str, Any]:
    """Query previously recorded test run history from the database.

    Reads rows written by record_test_run — this tool never triggers a new test
    run itself, it only reports on what's already been recorded.

    Args:
        file_path: Optional file path to filter history down to test runs/results
            touching that specific file. Omit to get history across the whole repo.
        limit: Maximum number of history entries to return, most recent first.
            Defaults to 50.

    Returns:
        Matching test run/result history, most recent first.
    """
    async with session_scope() as session:
        history = await get_test_history_query(session, file_path, limit)
    return {"status": "ok", "count": len(history), "history": history}


@mcp.tool
async def train_risk_model() -> dict[str, Any]:
    """Retrain the PR-risk classifier on everything currently in the database.

    Trains a GradientBoostingClassifier using file_changes/test_results history as
    labelled examples (did a test tied to this file fail within N runs after the
    file changed?), then reports accuracy, precision, recall, and F1 on a held-out
    split. When the training set is small, the returned metrics come with an
    explicit caveat that they aren't yet statistically meaningful — this tool never
    reports metrics as trustworthy without that context.

    Returns:
        Training set size and accuracy/precision/recall/F1, with an honest caveat
        attached when the training set is too small for the metrics to mean much.
    """
    return await train_risk_model_impl()


def main() -> None:
    """Entry point registered as the `test-intelligence-mcp` console script.

    mcp.run() defaults to the stdio transport, which is what Claude Code/Desktop
    expect for a locally-launched server: they start this process and speak MCP to
    it over stdin/stdout, so nothing here needs to open a network port.
    """
    mcp.run()


if __name__ == "__main__":
    main()
