"""Tests for the git commit/branch metadata helper used by record_test_run."""

from __future__ import annotations

from pathlib import Path

import git

from test_intelligence.git.repo_info import get_git_info

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SAMPLE_REPO = PROJECT_ROOT / "tests" / "fixtures" / "sample_repo"


async def test_get_git_info_returns_real_commit_and_branch_for_a_real_repo(tmp_path):
    # A self-contained throwaway repo, not this project's own — this project's repo
    # may or may not have any commits yet depending on developer workflow, which
    # would make a test that depends on it non-hermetic.
    repo = git.Repo.init(tmp_path, initial_branch="main")
    with repo.config_writer() as cfg:
        cfg.set_value("user", "name", "Test Runner")
        cfg.set_value("user", "email", "test-runner@example.com")
    (tmp_path / "file.txt").write_text("content")
    repo.index.add(["file.txt"])
    commit = repo.index.commit("initial commit")

    commit_sha, branch = await get_git_info(tmp_path)

    assert commit_sha == commit.hexsha
    assert branch == "main"


async def test_get_git_info_returns_none_for_a_repo_with_no_commits_yet(tmp_path):
    git.Repo.init(tmp_path, initial_branch="main")
    commit_sha, _branch = await get_git_info(tmp_path)
    assert commit_sha is None


async def test_get_git_info_does_not_leak_the_parent_repos_identity():
    # sample_repo has no .git of its own but sits inside this project's real git
    # repo — must report (None, None), never this project's own commit/branch.
    commit_sha, branch = await get_git_info(SAMPLE_REPO)
    assert commit_sha is None
    assert branch is None
