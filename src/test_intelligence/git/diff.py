"""File-level diff stats between two git refs — shared by record_test_run (diffing
HEAD~1..HEAD, i.e. "what did the commit just tested actually change") and
predict_pr_risk (diffing base_ref..HEAD, Milestone 8).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path

import git

from test_intelligence.paths import normalize_path


@dataclass(frozen=True)
class FileDiffStat:
    file_path: str
    lines_added: int
    lines_deleted: int


def _get_file_diff_stats_sync(
    repo_path: Path, from_ref: str, to_ref: str
) -> list[FileDiffStat]:
    try:
        repo = git.Repo(repo_path, search_parent_directories=False)
    except git.InvalidGitRepositoryError:
        return []

    try:
        raw = repo.git.diff(from_ref, to_ref, numstat=True)
    except git.GitCommandError:
        # e.g. from_ref doesn't exist (HEAD~1 on a repo's very first commit)
        return []

    stats = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        added_str, deleted_str, file_path = line.split("\t", maxsplit=2)
        # Binary files report "-" instead of a line count; 0 is the honest "we
        # don't know a line count" value for them, not "no change" — but they did
        # change, so the file still belongs in the diff.
        added = int(added_str) if added_str != "-" else 0
        deleted = int(deleted_str) if deleted_str != "-" else 0
        stats.append(FileDiffStat(normalize_path(file_path), added, deleted))

    return stats


async def get_file_diff_stats(
    repo_path: Path, from_ref: str, to_ref: str = "HEAD"
) -> list[FileDiffStat]:
    """Per-file (lines_added, lines_deleted) between from_ref and to_ref.

    Returns [] for a non-git repo, a repo with no such ref (e.g. HEAD~1 doesn't
    exist yet on a first commit), or any other git-level failure — diff stats are
    a best-effort enrichment, not something callers should have to guard against
    raising.
    """
    return await asyncio.to_thread(_get_file_diff_stats_sync, repo_path, from_ref, to_ref)
