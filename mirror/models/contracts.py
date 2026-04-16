"""Shared pydantic contracts for manifests and profiles."""

from __future__ import annotations

from pydantic import BaseModel


class SourceManifest(BaseModel):
    rows: int
    parquet: str
    jsonl: str


class ScenarioManifest(BaseModel):
    scenario: str
    slug: str
    sources: dict[str, SourceManifest]
