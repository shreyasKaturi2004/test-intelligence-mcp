"""The one safety gate every tool that executes a target repository's code must
call before doing anything else.

Every MCP tool in this server that takes a `repo_path` ultimately runs a subprocess
(pytest, git, ...) *inside* that path — which means running whatever code lives
there. An MCP client is just another program feeding this server arguments; nothing
stops a confused or malicious client from asking it to run pytest against, say,
`C:\\Windows\\System32` or someone else's private repo. `validate_repo_path()` is the
single choke point that refuses anything outside an operator-configured allowlist
(`TI_ALLOWED_REPO_ROOTS` in `.env`), so every tool gets this check by construction
rather than each one having to remember to add it.
"""

from __future__ import annotations

from pathlib import Path

from test_intelligence.config import settings


class RepoPathNotAllowedError(PermissionError):
    """Raised when a repo_path falls outside TI_ALLOWED_REPO_ROOTS."""


def validate_repo_path(repo_path: str) -> Path:
    """Resolve repo_path and ensure it's a real directory under an allowed root.

    Args:
        repo_path: The raw path string an MCP tool call was given.

    Returns:
        The resolved, absolute Path — always use this return value (not the raw
        string) for anything downstream, since it's the one that was actually checked.

    Raises:
        RepoPathNotAllowedError: if TI_ALLOWED_REPO_ROOTS is unset, or repo_path
            doesn't resolve to a location under any configured root.
        FileNotFoundError: if the (allowed) path doesn't exist or isn't a directory.
    """
    resolved = Path(repo_path).expanduser().resolve()

    allowed_roots = settings.allowed_repo_roots
    if not allowed_roots:
        raise RepoPathNotAllowedError(
            "TI_ALLOWED_REPO_ROOTS is not configured, so no repo paths are permitted. "
            "Set it in .env to a comma-separated list of base directories this server "
            "is allowed to run test suites under."
        )

    is_allowed = any(
        resolved == root or root in resolved.parents for root in allowed_roots
    )
    if not is_allowed:
        allowed_display = ", ".join(str(root) for root in allowed_roots)
        raise RepoPathNotAllowedError(
            f"'{resolved}' is outside the allowed repo roots ({allowed_display}). "
            "Add it to TI_ALLOWED_REPO_ROOTS in .env if this is intentional."
        )

    if not resolved.is_dir():
        raise FileNotFoundError(f"'{resolved}' does not exist or is not a directory.")

    return resolved
