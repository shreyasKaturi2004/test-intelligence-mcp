"""SQLAlchemy 2.0 ORM models for all six tables.

These use the modern `Mapped[...]` / `mapped_column()` typed style (as opposed to the
older `Column(...)` style) so type checkers and IDEs understand the Python type of each
attribute, not just the DB column type. Nothing here is async by itself — these are plain
table definitions; async-ness comes from *how* we query them, via `AsyncSession`
(see session.py).

Nothing in this file talks to a real database. `Base.metadata` (accumulated by every
class below inheriting from `Base`) is read by two separate consumers:
  - Alembic, to autogenerate/diff migrations (see alembic/env.py)
  - SQLAlchemy's query builder, at runtime

There is deliberately no `Base.metadata.create_all()` call anywhere in this project —
schema creation only ever happens through an Alembic migration, so every schema change
is a reviewable, versioned script instead of "whatever the models currently say."
"""

from __future__ import annotations

import enum
from datetime import datetime

from sqlalchemy import Boolean, DateTime, Enum, Float, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from test_intelligence.db.base import Base


class TestOutcome(str, enum.Enum):
    """Mirrors pytest's own outcome vocabulary (see runners/pytest_runner.py)."""

    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"
    ERROR = "error"


class Repository(Base):
    """A Python repo this server has been pointed at — identified by a local path
    and/or a remote URL. Everything else (runs, flaky reports, predictions) hangs off
    this via repo_id.
    """

    __tablename__ = "repositories"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    remote_url: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    test_runs: Mapped[list[TestRun]] = relationship(
        back_populates="repository", cascade="all, delete-orphan"
    )
    flaky_reports: Mapped[list[FlakyReport]] = relationship(
        back_populates="repository", cascade="all, delete-orphan"
    )
    risk_predictions: Mapped[list[RiskPrediction]] = relationship(
        back_populates="repository", cascade="all, delete-orphan"
    )


class TestRun(Base):
    """One invocation of the test suite (one `record_test_run` call, or one run within
    a `detect_flaky_tests` batch). This is the parent row for both TestResult (per-test
    outcomes within the run) and FileChange (what files were diffed against for this run).
    """

    __tablename__ = "test_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    repo_id: Mapped[int] = mapped_column(ForeignKey("repositories.id", ondelete="CASCADE"), index=True)
    commit_sha: Mapped[str | None] = mapped_column(String(40), nullable=True)
    branch: Mapped[str | None] = mapped_column(String(255), nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    passed_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    failed_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    skipped_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0")

    repository: Mapped[Repository] = relationship(back_populates="test_runs")
    test_results: Mapped[list[TestResult]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )
    file_changes: Mapped[list[FileChange]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )


class TestResult(Base):
    """One test's outcome within one run. `node_id` is pytest's own test identifier
    (e.g. `tests/test_foo.py::test_bar[param0]`) — the stable key we compare across
    runs in detect_flaky_tests to spot inconsistent outcomes for the same test.
    """

    __tablename__ = "test_results"

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("test_runs.id", ondelete="CASCADE"), index=True)
    node_id: Mapped[str] = mapped_column(String(1024), index=True)
    file_path: Mapped[str] = mapped_column(String(1024), index=True)
    outcome: Mapped[TestOutcome] = mapped_column(Enum(TestOutcome, name="test_outcome"), index=True)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    run: Mapped[TestRun] = relationship(back_populates="test_results")


class FileChange(Base):
    """Per-file diff stats attached to a run — used both as a record of what changed
    going into that run, and as raw material for ML feature extraction later
    (lines added/deleted, whether tests failed after the change).
    """

    __tablename__ = "file_changes"

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("test_runs.id", ondelete="CASCADE"), index=True)
    file_path: Mapped[str] = mapped_column(String(1024), index=True)
    lines_added: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    lines_deleted: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    tests_failed_after: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")

    run: Mapped[TestRun] = relationship(back_populates="file_changes")


class FlakyReport(Base):
    """Output of one detect_flaky_tests batch for one test node: how many of the N
    runs it was observed in, and how many of those disagreed with the majority outcome.
    """

    __tablename__ = "flaky_reports"

    id: Mapped[int] = mapped_column(primary_key=True)
    repo_id: Mapped[int] = mapped_column(ForeignKey("repositories.id", ondelete="CASCADE"), index=True)
    node_id: Mapped[str] = mapped_column(String(1024), index=True)
    runs_observed: Mapped[int] = mapped_column(Integer)
    inconsistency_count: Mapped[int] = mapped_column(Integer)
    detected_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    repository: Mapped[Repository] = relationship(back_populates="flaky_reports")


class RiskPrediction(Base):
    """One file's predicted risk score for one commit, from predict_pr_risk.
    `actual_outcome` starts NULL and can be back-filled later (did a test tied to this
    file actually fail?) so predictions can be evaluated against reality over time —
    this is what would let us honestly report the model's real-world precision, not
    just its training-set metrics.
    """

    __tablename__ = "risk_predictions"

    id: Mapped[int] = mapped_column(primary_key=True)
    repo_id: Mapped[int] = mapped_column(ForeignKey("repositories.id", ondelete="CASCADE"), index=True)
    commit_sha: Mapped[str] = mapped_column(String(40), index=True)
    file_path: Mapped[str] = mapped_column(String(1024), index=True)
    predicted_probability: Mapped[float] = mapped_column(Float)
    actual_outcome: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    repository: Mapped[Repository] = relationship(back_populates="risk_predictions")
