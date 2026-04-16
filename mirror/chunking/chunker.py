"""Chunk generation from normalized records."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from mirror.utils.text import html_to_text, normalize_whitespace


@dataclass(slots=True)
class Chunk:
    """Single semantic chunk with retrieval metadata."""

    chunk_id: str
    scenario: str
    source_type: str
    source_file: str
    original_record_index: int
    raw_text: str
    normalized_text: str
    metadata: dict[str, Any]


def _stable_dict_text(record: dict[str, Any]) -> str:
    parts = [f"{k}: {record.get(k)}" for k in sorted(record.keys())]
    return " | ".join(parts)


def row_to_chunk(scenario: str, source_type: str, source_file: str, idx: int, row: dict[str, Any]) -> Chunk:
    """Create chunk payload with source-specific templating."""
    if source_type == "transactions":
        raw = _stable_dict_text(row)
    elif source_type == "users":
        raw = (
            f"name: {row.get('full_name') or row.get('name')} | birth_year: {row.get('birth_year')} | salary: {row.get('salary')} | "
            f"job: {row.get('job')} | iban: {row.get('iban')} | city: {row.get('city') or row.get('residence')} | "
            f"description: {row.get('description')}"
        )
    elif source_type == "locations":
        raw = (
            f"biotag: {row.get('biotag')} | timestamp: {row.get('timestamp')} | city: {row.get('city')} | "
            f"lat: {row.get('lat')} | lng: {row.get('lng')}"
        )
    elif source_type == "sms":
        raw = f"from: {row.get('sms_from')} | to: {row.get('sms_to')} | date: {row.get('sms_date')} | body: {row.get('sms_body') or row.get('sms')}"
    elif source_type == "mails":
        body = row.get("body_text") or html_to_text(str(row.get("body", "")))
        raw = f"subject: {row.get('subject')} | from: {row.get('from')} | to: {row.get('to')} | date: {row.get('date')} | body: {body}"
    elif source_type == "audio":
        raw = (
            f"recipient: {row.get('recipient_name')} | timestamp: {row.get('parsed_timestamp')} | "
            f"file: {row.get('audio_file')} | transcription: {row.get('transcription')}"
        )
    else:
        raw = _stable_dict_text(row)

    norm = normalize_whitespace(raw)
    metadata = {
        "timestamp": row.get("timestamp") or row.get("parsed_timestamp") or row.get("date") or row.get("sms_date"),
        "city": row.get("city") or row.get("city_guess") or row.get("residence"),
        "iban": row.get("iban") or row.get("sender_iban") or row.get("recipient_iban"),
        "transaction_id": row.get("transaction_id"),
        "sender_id": row.get("sender_id") or row.get("sms_from"),
        "recipient_id": row.get("recipient_id") or row.get("sms_to") or row.get("recipient_name"),
        "emails": row.get("entities_emails"),
        "urls": row.get("entities_urls"),
        "money": row.get("entities_money_amounts") or row.get("amount"),
        "security_terms": row.get("entities_security_keywords"),
    }
    return Chunk(
        chunk_id=f"{scenario}__{source_type}__{idx}",
        scenario=scenario,
        source_type=source_type,
        source_file=source_file,
        original_record_index=idx,
        raw_text=raw,
        normalized_text=norm,
        metadata={k: v for k, v in metadata.items() if v is not None},
    )


def chunks_from_parquet(scenario_slug: str, source_type: str, parquet_path: Path) -> list[Chunk]:
    """Build one chunk per row from parquet source."""
    df = pd.read_parquet(parquet_path)
    return [row_to_chunk(scenario_slug, source_type, parquet_path.name, i, row) for i, row in enumerate(df.to_dict(orient="records"))]
