"""Hybrid retrieval over sqlite and Chroma."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from mirror.embeddings.service import EmbeddingService
from mirror.vectordb.chroma_store import ChromaStore


class HybridRetriever:
    """Provides exact SQL and semantic Chroma retrieval helpers."""

    def __init__(self, sqlite_path: Path, chroma_path: Path, embedding_model: str, scenario_slug: str) -> None:
        self.sqlite_path = sqlite_path
        self.scenario_slug = scenario_slug
        self.store = ChromaStore(chroma_path)
        self.embedder = EmbeddingService(embedding_model)

    def exact(self, table: str, where: str = "", params: tuple[Any, ...] = (), limit: int = 30) -> pd.DataFrame:
        q = f"SELECT * FROM {table}"
        if where:
            q += f" WHERE {where}"
        q += f" LIMIT {limit}"
        with sqlite3.connect(self.sqlite_path) as conn:
            return pd.read_sql_query(q, conn, params=params)

    def semantic(self, source_type: str, query: str, top_k: int = 8, where: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        cname = f"{self.scenario_slug}__{source_type}"
        if not self.store.has_collection(cname):
            return []
        col = self.store.client.get_collection(cname)
        emb = self.embedder.encode([query])[0]
        res = col.query(query_embeddings=[emb], n_results=top_k, where=where)
        out: list[dict[str, Any]] = []
        ids = res.get("ids", [[]])[0]
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0] if "distances" in res else [None] * len(ids)
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            out.append({"chunk_id": cid, "text": doc, "metadata": meta or {}, "distance": dist})
        return out
