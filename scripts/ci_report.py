"""CI-only helper — not part of the installable package, invoked directly by
.github/workflows/ci.yml after the main test step.

Runs detect_flaky_tests against this project's OWN repo through the real MCP
layer (fastmcp.Client talking to the actual `mcp` server object) — the same
interface a real MCP client uses, so CI is exercising the real tool, not a
shortcut. Then combines that with the coverage.json the pytest step already
produced into one Markdown summary, used for both the GitHub step summary and the
PR comment (see ci.yml).
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from fastmcp import Client

from test_intelligence.server import mcp

REPO_ROOT = Path(__file__).resolve().parent.parent
COVERAGE_JSON_PATH = REPO_ROOT / "coverage.json"
FLAKY_REPORT_PATH = REPO_ROOT / "flaky-report.json"
SUMMARY_PATH = REPO_ROOT / "ci-summary.md"

# Kept low relative to detect_flaky_tests' own default of 5: this runs our own
# ~70-test suite (itself real subprocess/DB-backed work) as each "run", so the
# wall-clock cost compounds fast. 3 runs is enough to catch genuine flakiness
# without materially slowing down every PR.
FLAKY_CHECK_RUNS = int(os.environ.get("FLAKY_CHECK_RUNS", "3"))


async def run_flaky_check() -> dict:
    async with Client(mcp) as client:
        result = await client.call_tool_mcp(
            "detect_flaky_tests",
            {"repo_path": str(REPO_ROOT), "runs": FLAKY_CHECK_RUNS},
        )
    return json.loads(result.content[0].text)


def load_coverage_totals() -> dict:
    if not COVERAGE_JSON_PATH.exists():
        return {}
    data = json.loads(COVERAGE_JSON_PATH.read_text(encoding="utf-8"))
    return data.get("totals", {})


def build_summary_markdown(coverage_totals: dict, flaky_payload: dict) -> str:
    lines = ["## test-intelligence-mcp CI report", ""]

    if coverage_totals:
        pct = coverage_totals.get("percent_covered", 0.0)
        lines.append(f"**Coverage:** {pct:.2f}%")
    else:
        lines.append("**Coverage:** report not found (test step may have failed before generating it)")
    lines.append("")

    if flaky_payload.get("status") == "ok":
        flaky_tests = flaky_payload.get("flaky_tests", [])
        runs_completed = flaky_payload.get("runs_completed", "?")
        if flaky_tests:
            lines.append(
                f"**Flaky tests detected:** {len(flaky_tests)} "
                f"(comparing {runs_completed} runs of this project's own suite)"
            )
            lines.append("")
            lines.append("| Test | Flakiness rate |")
            lines.append("|---|---|")
            for test in flaky_tests:
                lines.append(f"| `{test['node_id']}` | {test['flakiness_rate']:.0%} |")
        else:
            lines.append(
                f"**Flaky tests detected:** none (compared {runs_completed} runs of "
                "this project's own suite)"
            )
    else:
        lines.append(
            f"**Flaky test check:** did not complete — {flaky_payload.get('message', 'unknown error')}"
        )

    lines.append("")
    return "\n".join(lines)


async def main() -> None:
    flaky_payload = await run_flaky_check()
    FLAKY_REPORT_PATH.write_text(json.dumps(flaky_payload, indent=2), encoding="utf-8")

    coverage_totals = load_coverage_totals()
    summary = build_summary_markdown(coverage_totals, flaky_payload)
    SUMMARY_PATH.write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    asyncio.run(main())
