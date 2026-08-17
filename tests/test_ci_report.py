"""Tests for the pure summary-building logic in scripts/ci_report.py.

scripts/ isn't part of the installable package (it's a CI-only helper invoked
directly by .github/workflows/ci.yml), so it's imported here by path rather than
as a normal `test_intelligence.*` module.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_ci_report_module():
    spec = importlib.util.spec_from_file_location(
        "ci_report", PROJECT_ROOT / "scripts" / "ci_report.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["ci_report"] = module
    spec.loader.exec_module(module)
    return module


ci_report = _load_ci_report_module()


def test_summary_reports_coverage_and_zero_flaky_tests():
    coverage_totals = {"percent_covered": 93.333}
    flaky_payload = {"status": "ok", "runs_completed": 3, "flaky_tests": []}

    summary = ci_report.build_summary_markdown(coverage_totals, flaky_payload)

    assert "93.33%" in summary
    assert "none" in summary
    assert "3 runs" in summary


def test_summary_lists_each_detected_flaky_test():
    coverage_totals = {"percent_covered": 80.0}
    flaky_payload = {
        "status": "ok",
        "runs_completed": 5,
        "flaky_tests": [
            {"node_id": "tests/test_x.py::test_flaky", "flakiness_rate": 0.4},
        ],
    }

    summary = ci_report.build_summary_markdown(coverage_totals, flaky_payload)

    assert "1" in summary
    assert "tests/test_x.py::test_flaky" in summary
    assert "40%" in summary


def test_summary_handles_a_failed_flaky_check_gracefully():
    flaky_payload = {"status": "error", "message": "insufficient_runs"}

    summary = ci_report.build_summary_markdown({}, flaky_payload)

    assert "did not complete" in summary
    assert "insufficient_runs" in summary
    assert "report not found" in summary


def test_load_coverage_totals_returns_empty_dict_when_file_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(ci_report, "COVERAGE_JSON_PATH", tmp_path / "does-not-exist.json")
    assert ci_report.load_coverage_totals() == {}


def test_load_coverage_totals_reads_real_json(monkeypatch, tmp_path):
    import json

    coverage_file = tmp_path / "coverage.json"
    coverage_file.write_text(json.dumps({"totals": {"percent_covered": 77.5}}))
    monkeypatch.setattr(ci_report, "COVERAGE_JSON_PATH", coverage_file)

    assert ci_report.load_coverage_totals() == {"percent_covered": 77.5}
