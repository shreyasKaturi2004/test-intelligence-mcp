"""Best-effort git metadata (current commit SHA, current branch) for a repo_path.

Used by record_test_run to tag each persisted run with what code it actually ran
against. A target repo not being a git repo at all (or not having any commits yet)
is a normal, non-fatal case — callers get (None, None), not an exception.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import git


def _get_git_info_sync(repo_path: Path) -> tuple[str | None, str | None]:
    try:
        # search_parent_directories=False is deliberate: without it, GitPython walks
        # UP the filesystem looking for a .git directory, so a repo_path that isn't
        # itself version-controlled but happens to be nested inside one (e.g. this
        # project's own tests/fixtures/sample_repo, sitting inside this project's
        # own git repo) would silently report the *parent* repo's commit/branch —
        # the exact same class of accidental-parent-leakage bug the fixture repo's
        # pytest rootdir needed a fix for.
        repo = git.Repo(repo_path, search_parent_directories=False)
    except git.InvalidGitRepositoryError:
        return None, None

    try:
        commit_sha = repo.head.commit.hexsha
    except (ValueError, git.exc.GitError):
        commit_sha = None  # e.g. a git repo with no commits yet

    try:
        branch = repo.active_branch.name
    except TypeError:
        branch = None  # detached HEAD
    except git.exc.GitError:
        branch = None

    return commit_sha, branch


async def get_git_info(repo_path: Path) -> tuple[str | None, str | None]:
    """Return (commit_sha, branch) for repo_path, or (None, None) if unavailable.

    Runs GitPython's (blocking, subprocess-backed) calls on a worker thread so the
    event loop stays free — same reasoning as run_subprocess for pytest itself.
    """
    return await asyncio.to_thread(_get_git_info_sync, repo_path)
