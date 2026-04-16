"""ChromaDB persistence layer."""

from __future__ import annotations

from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from mirror.chunking.chunker import Chunk


class ChromaStore:
    """Persistent local Chroma wrapper."""

    def __init__(self, path: Path) -> None:
        self.client = chromadb.PersistentClient(path=str(path), settings=ChromaSettings(anonymized_telemetry=False))

    def upsert_chunks(self, collection_name: str, chunks: list[Chunk], embeddings: list[list[float]]) -> int:
        """Create/update a collection and upsert all chunks."""
        collection = self.client.get_or_create_collection(collection_name)
        ids = [c.chunk_id for c in chunks]
        docs = [c.normalized_text for c in chunks]
        metas = [
            {
                "scenario": c.scenario,
                "source_type": c.source_type,
                "source_file": c.source_file,
                "original_record_index": c.original_record_index,
                **c.metadata,
            }
            for c in chunks
        ]
        collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embeddings)
        return len(chunks)

    def has_collection(self, name: str) -> bool:
        """Return whether a collection exists."""
        try:
            self.client.get_collection(name)
            return True
        except Exception:  # noqa: BLE001
            return False
