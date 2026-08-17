"""record_test_run's implementation: run the suite once, persist everything.

Deliberately a single explicit action (execute + write), never triggered as a side
effect of analyze_coverage or any other read-oriented tool — this is what builds up
the training data other tools rely on, so it should always be an obvious, visible
step in the conversation, not something that happens quietly in the background.
"""

from __future__ import annotations

from typing import Any

from test_intelligence.db.models import FileChange, TestResult, TestRun
from test_intelligence.db.queries import get_or_create_repository
from test_intelligence.db.session import session_scope
from test_intelligence.git.diff import get_file_diff_stats
from test_intelligence.runners.pytest_runner import (
    PytestRunFailedError,
    run_pytest_and_parse,
)


async def record_test_run_impl(repo_path: str) -> dict[str, Any]:
    try:
        resolved_repo, outcome = await run_pytest_and_parse(repo_path)
    except PytestRunFailedError as exc:
        return {
            "status": "error",
            "error": "pytest_failed_to_report",
            "message": str(exc),
            "pytest_returncode": exc.pytest_returncode,
            "stdout_tail": exc.stdout_tail,
            "stderr_tail": exc.stderr_tail,
        }

    passed = sum(1 for r in outcome.results if r.outcome.value == "passed")
    failed = sum(1 for r in outcome.results if r.outcome.value == "failed")
    skipped = sum(1 for r in outcome.results if r.outcome.value == "skipped")
    errored = sum(1 for r in outcome.results if r.outcome.value == "error")

    # What changed going into this run — diffed against the immediately preceding
    # commit (HEAD~1..HEAD), i.e. "what did the commit just tested actually
    # change." Empty for a non-git repo or a repo's very first commit (no prior
    # commit to diff against) — both are normal, not errors.
    #
    # tests_failed_after is deliberately coarse: "did ANY test fail in this run",
    # applied to every file changed in it — not "did a test that specifically
    # exercises this file fail." Precise attribution would mean tracing a failing
    # test back to the source lines it actually covers (coverage-based blame),
    # which this project doesn't do. A per-file-path string match (a changed file
    # equals some failing *test* file's own path) would look more precise but
    # actually only ever fires when a test file changed and its own tests broke —
    # it silently misses the common case of a changed *source* file breaking a
    # *different* test file, which is arguably the more interesting case for a
    # risk model to learn from. The coarse signal is honest about being
    # correlational ("this file was part of a commit that broke something"), not
    # causal — see ml/synthetic.py's docstring for the parallel honesty tradeoff
    # in the training data itself.
    diff_stats = await get_file_diff_stats(resolved_repo, from_ref="HEAD~1", to_ref="HEAD")
    any_test_failed = any(r.outcome.value in ("failed", "error") for r in outcome.results)

    async with session_scope() as session:
        repo = await get_or_create_repository(session, resolved_repo)

        run = TestRun(
            repo_id=repo.id,
            commit_sha=outcome.commit_sha,
            branch=outcome.branch,
            duration_seconds=outcome.duration_seconds,
            passed_count=passed,
            failed_count=failed + errored,
            skipped_count=skipped,
        )
        session.add(run)
        await session.flush()  # assigns run.id for the TestResult rows below

        session.add_all(
            [
                TestResult(
                    run_id=run.id,
                    node_id=r.node_id,
                    file_path=r.file_path,
                    outcome=r.outcome,
                    duration_seconds=r.duration_seconds,
                    error_message=r.error_message,
                )
                for r in outcome.results
            ]
        )
        session.add_all(
            [
                FileChange(
                    run_id=run.id,
                    file_path=d.file_path,
                    lines_added=d.lines_added,
                    lines_deleted=d.lines_deleted,
                    tests_failed_after=any_test_failed,
                )
                for d in diff_stats
            ]
        )

        return {
            "status": "ok",
            "run_id": run.id,
            "repo_id": repo.id,
            "commit_sha": outcome.commit_sha,
            "branch": outcome.branch,
            "duration_seconds": round(outcome.duration_seconds, 3),
            "total_tests": len(outcome.results),
            "passed_count": passed,
            "failed_count": failed + errored,
            "skipped_count": skipped,
            "files_changed": len(diff_stats),
        }
