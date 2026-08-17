"""Central settings, loaded once from environment variables / .env.

Uses pydantic-settings so every value is typed and validated at startup rather than
read ad-hoc with os.environ.get() scattered across the codebase — if TI_SUBPROCESS_TIMEOUT_SECONDS
is set to "not-a-number" in .env, we find out immediately on import, not mid-subprocess-call.
"""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = (
        "postgresql+asyncpg://test_intelligence:test_intelligence@localhost:5433/test_intelligence"
    )

    # Comma-separated absolute paths. Any repo_path a tool is asked to operate on must
    # resolve to a location under one of these, or the tool refuses to run. See
    # safety note in README.md — this is the guard against executing untrusted code
    # from an arbitrary path an MCP client happens to pass in.
    ti_allowed_repo_roots: str = ""

    ti_subprocess_timeout_seconds: int = 300

    ti_model_path: str = "./models/risk_model.joblib"

    ti_log_level: str = "INFO"

    @property
    def allowed_repo_roots(self) -> list[Path]:
        return [
            Path(p.strip()).resolve()
            for p in self.ti_allowed_repo_roots.split(",")
            if p.strip()
        ]


settings = Settings()
