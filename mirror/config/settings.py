"""Application settings loaded from environment and CLI overrides."""

from __future__ import annotations

from pathlib import Path
from os import cpu_count
from typing import Iterable

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for ingestion, normalization and indexing."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openrouter_api_key: str | None = Field(default=None, alias="OPENROUTER_API_KEY")
    model_fast: str | None = Field(default=None, alias="MODEL_FAST")
    model_strong: str | None = Field(default=None, alias="MODEL_STRONG")
    langfuse_public_key: str | None = Field(default=None, alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: str | None = Field(default=None, alias="LANGFUSE_SECRET_KEY")
    langfuse_host: str | None = Field(default=None, alias="LANGFUSE_HOST")

    embedding_model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2", alias="EMBEDDING_MODEL")
    embedding_batch_size: int = Field(default=64, alias="EMBEDDING_BATCH_SIZE")

    whisper_model: str = Field(default="small", alias="WHISPER_MODEL")
    whisper_device: str = Field(default="auto", alias="WHISPER_DEVICE")
    whisper_compute_type: str = Field(default="int8", alias="WHISPER_COMPUTE_TYPE")
    default_risk_threshold: float = Field(default=0.5, alias="DEFAULT_RISK_THRESHOLD")
    unlabeled_calibration_quantile: float = Field(default=0.9, alias="UNLABELED_CALIBRATION_QUANTILE")
    max_workers: int = Field(default_factory=lambda: max(2, cpu_count() or 2), alias="MAX_WORKERS")

    def missing_required_env(self) -> list[str]:
        """Return missing required env var names for downstream agent runtime."""
        required = {
            "OPENROUTER_API_KEY": self.openrouter_api_key,
            "MODEL_FAST": self.model_fast,
            "MODEL_STRONG": self.model_strong,
            "LANGFUSE_PUBLIC_KEY": self.langfuse_public_key,
            "LANGFUSE_SECRET_KEY": self.langfuse_secret_key,
            "LANGFUSE_HOST": self.langfuse_host,
        }
        return [name for name, value in required.items() if not value]

    def validate_required_env(self) -> None:
        """Raise a clean error if required model/telemetry env vars are missing."""
        missing = self.missing_required_env()
        if missing:
            joined = ", ".join(missing)
            raise RuntimeError(
                "Missing required environment variables for downstream agent setup: "
                f"{joined}. Provide them in your shell, .env, or --env-file equivalent."
            )


def ensure_workdir_structure(workdir: Path) -> dict[str, Path]:
    """Create and return standard workdir paths."""
    paths = {
        "raw": workdir / "data" / "raw",
        "normalized": workdir / "data" / "normalized",
        "chroma": workdir / "artifacts" / "chroma",
        "logs": workdir / "artifacts" / "logs",
        "sqlite": workdir / "artifacts" / "sqlite",
        "transcripts": workdir / "artifacts" / "transcripts",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def optional_scenarios_filter(scenarios: Iterable[str], only: str | None) -> list[str]:
    """Filter scenarios list when --scenario is provided."""
    if only is None:
        return sorted(set(scenarios))
    return sorted([s for s in set(scenarios) if s == only])
