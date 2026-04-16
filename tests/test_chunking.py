from __future__ import annotations

from pathlib import Path

from mirror.chunking.chunker import chunks_from_parquet, row_to_chunk
from mirror.utils.text import html_to_text


def test_csv_row_chunking(normalized_df: Path) -> None:
    chunks = chunks_from_parquet("deus_ex_train", "transactions", normalized_df)
    assert len(chunks) == 1
    assert chunks[0].metadata["city"] == "München"


def test_json_object_chunking_unicode() -> None:
    row = {"name": "Jörg", "birth_year": 1988, "salary": 1, "job": "x", "iban": "DE1", "residence": "München", "description": "Über"}
    chunk = row_to_chunk("deus_ex_train", "users", "users.json", 0, row)
    assert chunk.chunk_id.endswith("__0")
    assert "Jörg" in chunk.raw_text


def test_html_email_cleanup() -> None:
    body = html_to_text("<div>Grüße&nbsp;München</div>")
    assert "Grüße" in body
