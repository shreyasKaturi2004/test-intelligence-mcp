"""Tests for the subprocess timeout guard shared by every tool that shells out.

This is the mechanism the spec explicitly calls for: a hung or infinite-looping
target-repo test suite must never be able to block this server indefinitely.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

from test_intelligence.runners.subprocess_utils import (
    SubprocessTimeoutError,
    run_subprocess,
)


async def test_run_subprocess_returns_output_for_a_fast_command():
    result = await run_subprocess(
        [sys.executable, "-c", "print('hello')"],
        cwd=Path.cwd(),
        timeout_seconds=10,
    )
    assert result.returncode == 0
    assert "hello" in result.stdout


async def test_run_subprocess_kills_and_raises_on_timeout():
    start = time.monotonic()
    with pytest.raises(SubprocessTimeoutError):
        await run_subprocess(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            cwd=Path.cwd(),
            timeout_seconds=0.5,
        )
    # The process must actually be killed, not just abandoned — this run should
    # take a bit over 0.5s, nowhere near the 30s the command asked to sleep for.
    assert time.monotonic() - start < 10


async def test_run_subprocess_does_not_raise_for_a_nonzero_exit_code():
    # A failing command (e.g. a test suite with failing tests) is a normal outcome,
    # not something this helper should treat as an error.
    result = await run_subprocess(
        [sys.executable, "-c", "import sys; sys.exit(1)"],
        cwd=Path.cwd(),
        timeout_seconds=10,
    )
    assert result.returncode == 1
