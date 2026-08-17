"""Tests for the MCP server's tool registration.

Uses fastmcp.Client against the in-process `mcp` server object (no subprocess, no
stdio) — this is FastMCP's supported way to exercise a server exactly as a real MCP
client would (list tools, call tools, get the same JSON-RPC-shaped results) without
actually spawning a separate process.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastmcp import Client
from sqlalchemy import select

from test_intelligence.db.models import Repository
from test_intelligence.db.session import session_scope
from test_intelligence.server import mcp

FIXTURE_REPO = Path(__file__).resolve().parent / "fixtures" / "sample_repo"
FAILING_FIXTURE_REPO = Path(__file__).resolve().parent / "fixtures" / "failing_repo"
FLAKY_FIXTURE_REPO = Path(__file__).resolve().parent / "fixtures" / "flaky_repo"
FLAKY_COUNTER_FILE = FLAKY_FIXTURE_REPO / "tests" / ".flaky_counter"

EXPECTED_TOOLS = {
    "analyze_coverage",
    "detect_flaky_tests",
    "predict_pr_risk",
    "record_test_run",
    "get_test_history",
    "train_risk_model",
}


@pytest.fixture
async def client():
    async with Client(mcp) as c:
        yield c


async def test_all_six_tools_are_registered(client):
    tools = await client.list_tools()
    assert {t.name for t in tools} == EXPECTED_TOOLS


async def test_every_tool_has_a_nonempty_description(client):
    tools = await client.list_tools()
    for tool in tools:
        assert tool.description and len(tool.description) > 20, (
            f"{tool.name} is missing a usable docstring/description"
        )


async def test_analyze_coverage_schema_has_expected_typed_args(client):
    tools = {t.name: t for t in await client.list_tools()}
    schema = tools["analyze_coverage"].inputSchema
    assert schema["required"] == ["repo_path"]
    assert schema["properties"]["repo_path"]["type"] == "string"
    # test_path is Optional[str] with default None -> represented as a nullable string
    assert "test_path" not in schema.get("required", [])


async def test_detect_flaky_tests_runs_defaults_to_five(client):
    tools = {t.name: t for t in await client.list_tools()}
    schema = tools["detect_flaky_tests"].inputSchema
    assert schema["properties"]["runs"]["default"] == 5


async def test_train_risk_model_takes_no_arguments(client):
    tools = {t.name: t for t in await client.list_tools()}
    schema = tools["train_risk_model"].inputSchema
    assert schema["properties"] == {}


async def test_analyze_coverage_returns_real_numbers_through_the_mcp_layer(client):
    """End-to-end: MCP tool call -> real pytest+coverage subprocess -> parsed JSON,
    all the way through the same Client interface a real MCP client (Claude Code/
    Desktop) uses.
    """
    result = await client.call_tool("analyze_coverage", {"repo_path": str(FIXTURE_REPO)})
    assert not result.is_error

    payload = json.loads(result.content[0].text)
    assert payload["status"] == "ok"
    assert 0 < payload["overall_coverage_percent"] < 100


async def test_analyze_coverage_rejects_disallowed_path_through_the_mcp_layer(client):
    # call_tool raises ToolError by default when the server returns an error result
    # (raise_on_error=True) — call_tool_mcp gives the raw, unraised CallToolResult.
    result = await client.call_tool_mcp(
        "analyze_coverage", {"repo_path": r"C:\Windows\System32"}
    )
    assert result.isError
    assert "outside" in result.content[0].text.lower()


async def test_record_test_run_then_get_test_history_through_the_mcp_layer(client):
    """The realistic end-to-end flow: record a run, then read it back — both
    through the actual MCP tool-call interface, not the Python functions directly.
    """
    record_result = await client.call_tool(
        "record_test_run", {"repo_path": str(FAILING_FIXTURE_REPO)}
    )
    payload = json.loads(record_result.content[0].text)
    repo_id = payload["repo_id"]

    try:
        assert payload["status"] == "ok"
        assert payload["total_tests"] == 3

        history_result = await client.call_tool(
            "get_test_history", {"file_path": "tests/test_mixed.py", "limit": 10}
        )
        history_payload = json.loads(history_result.content[0].text)

        assert history_payload["status"] == "ok"
        assert history_payload["count"] == 3
        assert all(
            h["file_path"] == "tests/test_mixed.py" for h in history_payload["history"]
        )
    finally:
        async with session_scope() as session:
            repo = await session.get(Repository, repo_id)
            if repo is not None:
                await session.delete(repo)


async def test_detect_flaky_tests_catches_the_flaky_fixture_through_the_mcp_layer(client):
    FLAKY_COUNTER_FILE.unlink(missing_ok=True)
    try:
        progress_updates = []

        async def on_progress(progress: float, total: float | None, message: str | None) -> None:
            progress_updates.append((progress, total, message))

        result = await client.call_tool(
            "detect_flaky_tests",
            {"repo_path": str(FLAKY_FIXTURE_REPO), "runs": 4},
            progress_handler=on_progress,
        )
        payload = json.loads(result.content[0].text)

        assert payload["status"] == "ok"
        assert payload["flaky_test_count"] == 1
        assert payload["flaky_tests"][0]["node_id"].endswith("test_alternates")

        # Context.report_progress really did flow through the MCP protocol to the
        # client, not just get called on some object internal to the impl function.
        assert len(progress_updates) == 5  # 4 pre-run updates + 1 final "Done"

        async with session_scope() as session:
            repo = (
                await session.execute(
                    select(Repository).where(
                        Repository.name == str(FLAKY_FIXTURE_REPO.resolve())
                    )
                )
            ).scalar_one_or_none()
            if repo is not None:
                await session.delete(repo)
    finally:
        FLAKY_COUNTER_FILE.unlink(missing_ok=True)


async def test_detect_flaky_tests_rejects_too_few_runs_through_the_mcp_layer(client):
    result = await client.call_tool("detect_flaky_tests", {"repo_path": str(FIXTURE_REPO), "runs": 1})
    payload = json.loads(result.content[0].text)
    assert payload["status"] == "error"
    assert payload["error"] == "insufficient_runs"


async def test_train_risk_model_trains_and_reports_honestly_through_the_mcp_layer(
    client, tmp_path, monkeypatch
):
    from test_intelligence.ml import model_store

    monkeypatch.setattr(model_store.settings, "ti_model_path", str(tmp_path / "model.joblib"))

    result = await client.call_tool("train_risk_model", {})
    payload = json.loads(result.content[0].text)

    assert payload["status"] == "ok"
    assert payload["synthetic_sample_count"] > 0
    assert set(payload["metrics"]) == {"accuracy", "precision", "recall", "f1"}
    # With little to no real data recorded in this test run, the caveat about
    # synthetic-dominated metrics must be present — never silently omitted.
    assert "caveat" in payload


async def test_predict_pr_risk_end_to_end_through_the_mcp_layer(
    client, tmp_path, monkeypatch, git_history_repo
):
    """train_risk_model -> predict_pr_risk, both through the actual MCP tool-call
    interface: the realistic end-to-end flow an agent would actually drive.
    """
    from test_intelligence.ml import model_store

    monkeypatch.setattr(model_store.settings, "ti_model_path", str(tmp_path / "model.joblib"))
    repo_dir, commit1_sha, commit2_sha = git_history_repo

    train_result = await client.call_tool("train_risk_model", {})
    assert not train_result.is_error

    predict_result = await client.call_tool(
        "predict_pr_risk", {"repo_path": str(repo_dir), "base_ref": commit1_sha}
    )
    payload = json.loads(predict_result.content[0].text)

    try:
        assert payload["status"] == "ok"
        assert payload["commit_sha"] == commit2_sha
        assert len(payload["predictions"]) == 2
        assert all(
            0.0 <= p["predicted_risk_probability"] <= 1.0 for p in payload["predictions"]
        )
        probabilities = [p["predicted_risk_probability"] for p in payload["predictions"]]
        assert probabilities == sorted(probabilities, reverse=True)
    finally:
        async with session_scope() as session:
            repo = await session.get(Repository, payload["repo_id"])
            if repo is not None:
                await session.delete(repo)
