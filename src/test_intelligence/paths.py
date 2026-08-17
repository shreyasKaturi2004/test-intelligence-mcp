"""Path normalization for anything parsed out of external tool output.

coverage.json and JUnit XML both report file paths using the host OS's native
separator — backslash on Windows. Everything this server persists or compares file
paths against (git diff output, which is always forward-slash; historical DB rows
possibly recorded on a different OS/CI runner) uses forward slashes. Normalizing
happens exactly once, at the point each path is first parsed out of tool output —
never left for every downstream caller to remember to do themselves.
"""

from __future__ import annotations


def normalize_path(path: str) -> str:
    return path.replace("\\", "/")
