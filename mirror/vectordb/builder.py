"""Index build orchestration from normalized data."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
from pathlib import Path

from mirror.chunking.chunker import chunks_from_parquet
from mirror.embeddings.service import EmbeddingService
from mirror.utils.io import read_json
from mirror.vectordb.chroma_store import ChromaStore

LOGGER = logging.getLogger(__name__)


def build_indexes(normalized_scenario_dir: Path, chroma_path: Path, embedding_model: str, max_workers: int = 4) -> dict[str, int]:
    """Build one Chroma collection per source type for a normalized scenario."""
    manifest = read_json(normalized_scenario_dir / "manifest.json")
    scenario_slug = manifest["slug"]
    store = ChromaStore(chroma_path)
    embedder = EmbeddingService(model_name=embedding_model)

    source_parquets = {src: Path(info["parquet"]) for src, info in manifest["sources"].items()}
    audio_parquet = normalized_scenario_dir / "audio_transcriptions.parquet"
    if audio_parquet.exists():
        source_parquets["audio"] = audio_parquet

    def _index_one(item: tuple[str, Path]) -> tuple[str, int]:
        source_type, parquet = item
        chunks = chunks_from_parquet(scenario_slug, source_type, parquet)
        if not chunks:
            return source_type, 0
        vectors = embedder.encode([c.normalized_text for c in chunks])
        collection_name = f"{scenario_slug}__{source_type}"
        count = store.upsert_chunks(collection_name, chunks, vectors)
        LOGGER.info("Indexed %s chunks into %s", count, collection_name)
        return source_type, count

    counts: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(source_parquets) or 1))) as ex:
        futures = [ex.submit(_index_one, item) for item in source_parquets.items()]
        for f in as_completed(futures):
            src, cnt = f.result()
            counts[src] = cnt
    return counts
