"""Tests for the repo-path allowlist gate — the one safety mechanism every
subprocess-executing tool depends on, so it earns tests of its own beyond whatever
individual tools happen to exercise incidentally.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from test_intelligence.safety import RepoPathNotAllowedError, validate_repo_path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_path_under_an_allowed_root_is_accepted():
    # conftest.py's DATABASE_URL override doesn't touch TI_ALLOWED_REPO_ROOTS, so
    # this relies on the real .env — see README for the expected default.
    resolved = validate_repo_path(str(PROJECT_ROOT))
    assert resolved == PROJECT_ROOT


def test_path_outside_every_allowed_root_is_rejected():
    with pytest.raises(RepoPathNotAllowedError):
        validate_repo_path(r"C:\Windows\System32")


def test_nonexistent_path_under_an_allowed_root_raises_file_not_found():
    with pytest.raises(FileNotFoundError):
        validate_repo_path(str(PROJECT_ROOT / "this-directory-does-not-exist"))


def test_relative_and_absolute_forms_of_the_same_path_both_resolve_the_same():
    resolved = validate_repo_path(str(PROJECT_ROOT) + "\\.")
    assert resolved == PROJECT_ROOT
