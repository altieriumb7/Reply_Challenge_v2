"""Normalization pipeline: parse sources, persist canonical stores and profiles."""

from __future__ import annotations

import logging
from pathlib import Path
import sqlite3
from typing import Any

import pandas as pd

from mirror.utils.io import read_json, write_json, slugify

LOGGER = logging.getLogger(__name__)

SOURCE_FILES = {
    "transactions": "transactions.csv",
    "users": "users.json",
    "locations": "locations.json",
    "sms": "sms.json",
    "mails": "mails.json",
}


def _json_array_df(path: Path) -> pd.DataFrame:
    data = read_json(path)
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON array in {path}")
    return pd.DataFrame(data)


def normalize_scenario(scenario_dir: Path, normalized_root: Path, sqlite_root: Path) -> dict[str, Any]:
    """Normalize one scenario and write parquet/jsonl + sqlite."""
    scenario_name = scenario_dir.name
    scenario_slug = slugify(scenario_name)
    out_dir = normalized_root / scenario_slug
    out_dir.mkdir(parents=True, exist_ok=True)

    frames: dict[str, pd.DataFrame] = {
        "transactions": pd.read_csv(scenario_dir / SOURCE_FILES["transactions"]),
        "users": _json_array_df(scenario_dir / SOURCE_FILES["users"]),
        "locations": _json_array_df(scenario_dir / SOURCE_FILES["locations"]),
        "sms": _json_array_df(scenario_dir / SOURCE_FILES["sms"]),
        "mails": _json_array_df(scenario_dir / SOURCE_FILES["mails"]),
    }

    manifest: dict[str, Any] = {"scenario": scenario_name, "slug": scenario_slug, "sources": {}}
    profile: dict[str, Any] = {"scenario": scenario_name, "counts": {}, "columns": {}}

    for source, df in frames.items():
        parquet_path = out_dir / f"{source}.parquet"
        jsonl_path = out_dir / f"{source}.jsonl"
        df.to_parquet(parquet_path, index=False)
        df.to_json(jsonl_path, orient="records", lines=True, force_ascii=False)
        manifest["sources"][source] = {
            "rows": int(len(df)),
            "parquet": str(parquet_path),
            "jsonl": str(jsonl_path),
        }
        profile["counts"][source] = int(len(df))
        profile["columns"][source] = list(df.columns)

    _write_sqlite(sqlite_root / f"{scenario_slug}.sqlite", frames)

    profile["totals"] = {
        "rows_all_sources": sum(profile["counts"].values()),
        "source_count": len(profile["counts"]),
    }
    write_json(out_dir / "manifest.json", manifest)
    write_json(out_dir / "dataset_profile.json", profile)
    LOGGER.info("Normalized scenario %s at %s", scenario_name, out_dir)
    return {"scenario": scenario_name, "slug": scenario_slug, "output_dir": out_dir, "profile": profile}


def _write_sqlite(path: Path, frames: dict[str, pd.DataFrame]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    with sqlite3.connect(path) as conn:
        for table, df in frames.items():
            df.to_sql(table, conn, index=False, if_exists="replace")
        conn.commit()


def load_normalized_scenarios(normalized_root: Path) -> list[Path]:
    """List normalized scenario directories."""
    return sorted([p for p in normalized_root.glob("*") if p.is_dir() and (p / "manifest.json").exists()])
