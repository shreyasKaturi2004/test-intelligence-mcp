"""Real pytest + coverage execution for the analyze_coverage tool.

The one hard rule here: results come from parsing coverage.py's own machine-readable
`coverage.json` report, never from scraping pytest's human-readable terminal output.
Terminal formatting changes between versions and is meant for humans, not parsers;
`coverage.json` is a stable, documented schema meant for exactly this purpose.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from test_intelligence.config import settings
from test_intelligence.paths import normalize_path
from test_intelligence.runners.subprocess_utils import (
    SubprocessTimeoutError,
    resolve_python_executable,
    run_subprocess,
)
from test_intelligence.safety import validate_repo_path


async def analyze_coverage_impl(repo_path: str, test_path: str | None = None) -> dict[str, Any]:
    """Run pytest with coverage against repo_path and return parsed results.

    Requires the target repo to have `pytest` and `pytest-cov` installed in
    whatever Python environment gets resolved (see _resolve_python_executable).
    """
    resolved_repo = validate_repo_path(repo_path)
    python_exe = resolve_python_executable(resolved_repo)

    with tempfile.TemporaryDirectory() as tmp_dir:
        coverage_json_path = Path(tmp_dir) / "coverage.json"
        args = [
            python_exe,
            "-m",
            "pytest",
            *([test_path] if test_path else []),
            "--cov=.",
            f"--cov-report=json:{coverage_json_path}",
            "--tb=short",
            "-q",
            "-p",
            "no:cacheprovider",
        ]

        try:
            result = await run_subprocess(
                args,
                cwd=resolved_repo,
                timeout_seconds=settings.ti_subprocess_timeout_seconds,
            )
        except SubprocessTimeoutError as exc:
            return {
                "status": "error",
                "error": "timeout",
                "message": str(exc),
            }

        if not coverage_json_path.exists():
            return {
                "status": "error",
                "error": "no_coverage_report",
                "message": (
                    "pytest ran but produced no coverage.json. This usually means "
                    "pytest-cov isn't installed in the target repo's environment, or "
                    "pytest failed before collecting any tests — see stderr_tail."
                ),
                "pytest_returncode": result.returncode,
                "stdout_tail": result.stdout[-2000:],
                "stderr_tail": result.stderr[-2000:],
            }

        coverage_data = json.loads(coverage_json_path.read_text(encoding="utf-8"))

    return _parse_coverage_json(coverage_data, tests_passed=result.returncode == 0)


def _parse_coverage_json(coverage_data: dict[str, Any], *, tests_passed: bool) -> dict[str, Any]:
    """Translate coverage.py's JSON schema into this tool's return shape.

    coverage.json layout (coverage.py's own documented format):
      {
        "totals": {"num_statements", "covered_lines", "missing_lines", "percent_covered", ...},
        "files": {
          "<path>": {
            "summary": {"num_statements", "covered_lines", "missing_lines", "percent_covered"},
            "missing_lines": [12, 13, 47, ...]
          },
          ...
        }
      }
    """
    totals = coverage_data.get("totals", {})
    files = coverage_data.get("files", {})

    per_file = [
        {
            "file": normalize_path(file_path),
            "coverage_percent": round(file_data.get("summary", {}).get("percent_covered", 0.0), 2),
            "num_statements": file_data.get("summary", {}).get("num_statements", 0),
            "covered_lines": file_data.get("summary", {}).get("covered_lines", 0),
            "uncovered_line_count": len(file_data.get("missing_lines", [])),
            "uncovered_lines": file_data.get("missing_lines", []),
        }
        for file_path, file_data in files.items()
    ]
    per_file.sort(key=lambda entry: entry["coverage_percent"])

    return {
        "status": "ok",
        "tests_passed": tests_passed,
        "overall_coverage_percent": round(totals.get("percent_covered", 0.0), 2),
        "total_statements": totals.get("num_statements", 0),
        "total_covered_lines": totals.get("covered_lines", 0),
        "total_uncovered_lines": totals.get("missing_lines", 0),
        "files": per_file,
    }
