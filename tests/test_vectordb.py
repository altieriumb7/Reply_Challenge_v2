from __future__ import annotations

from pathlib import Path

from mirror.chunking.chunker import Chunk
from mirror.vectordb.chroma_store import ChromaStore


def test_collection_creation(tmp_path: Path) -> None:
    store = ChromaStore(tmp_path / "chroma")
    chunks = [
        Chunk(
            chunk_id="s__transactions__0",
            scenario="s",
            source_type="transactions",
            source_file="transactions.csv",
            original_record_index=0,
            raw_text="a",
            normalized_text="a",
            metadata={"transaction_id": "t1"},
        )
    ]
    embeddings = [[0.1] * 64]
    count = store.upsert_chunks("s__transactions", chunks, embeddings)
    assert count == 1
    assert store.has_collection("s__transactions")
