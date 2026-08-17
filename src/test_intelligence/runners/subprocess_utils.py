"""Shared helper for running a subprocess with a hard timeout.

Used for every subprocess this server launches — pytest runs, git commands — so
timeout handling lives in exactly one place instead of being reimplemented (and
potentially forgotten) per caller.
"""

from __future__ import annotations

import asyncio
import sys
from dataclasses import dataclass
from pathlib import Path


def resolve_python_executable(repo_path: Path) -> str:
    """Prefer the target repo's own virtualenv interpreter, if it has one.

    Running that repo's test suite means importing that repo's dependencies (Flask,
    Django, whatever) — those are only importable under the Python environment they
    were installed into, which is almost always a `.venv`/`venv` next to the repo
    root (the uv/venv convention), not this server's own interpreter. Falling back
    to this server's interpreter only makes sense for the degenerate case of
    analysing a repo without a separately-managed target environment (e.g. this
    project's own repo, or a throwaway test fixture).
    """
    for candidate in (
        repo_path / ".venv" / "Scripts" / "python.exe",  # Windows, uv/venv
        repo_path / ".venv" / "bin" / "python",  # POSIX, uv/venv
        repo_path / "venv" / "Scripts" / "python.exe",
        repo_path / "venv" / "bin" / "python",
    ):
        if candidate.exists():
            return str(candidate)
    return sys.executable


class SubprocessTimeoutError(RuntimeError):
    """Raised when a subprocess is killed for exceeding its timeout."""


@dataclass(frozen=True)
class SubprocessResult:
    returncode: int
    stdout: str
    stderr: str


async def run_subprocess(
    args: list[str],
    cwd: Path,
    timeout_seconds: float,
) -> SubprocessResult:
    """Run `args` as a subprocess in `cwd`, killing it if it runs past timeout_seconds.

    A non-zero return code is NOT treated as an error here — that's a completely
    normal outcome (e.g. pytest exits 1 when tests fail) and it's up to the caller
    to interpret it. The only thing this function raises for is the process
    genuinely overrunning its time budget, which matters because a hung or
    infinite-looping test suite in a target repo must never be able to block this
    server indefinitely.

    Uses asyncio's subprocess API (not the blocking subprocess module) so the
    server's event loop stays free to handle other MCP requests while this runs.
    """
    process = await asyncio.create_subprocess_exec(
        *args,
        cwd=str(cwd),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    try:
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            process.communicate(), timeout=timeout_seconds
        )
    except TimeoutError:
        process.kill()
        await process.wait()
        raise SubprocessTimeoutError(
            f"Command `{' '.join(args)}` exceeded its {timeout_seconds}s timeout "
            "and was killed."
        ) from None

    assert process.returncode is not None  # communicate() only returns after exit
    return SubprocessResult(
        returncode=process.returncode,
        stdout=stdout_bytes.decode("utf-8", errors="replace"),
        stderr=stderr_bytes.decode("utf-8", errors="replace"),
    )
