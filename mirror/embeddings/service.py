"""Embedding service abstraction with retries."""

from __future__ import annotations

import hashlib
import logging
from typing import Sequence

from tenacity import retry, stop_after_attempt, wait_exponential

LOGGER = logging.getLogger(__name__)


class EmbeddingService:
    """Encodes text chunks using sentence-transformers."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = None

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Falling back to deterministic embeddings: %s", exc)
            self._model = False

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=4), reraise=True)
    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode input texts into vectors."""
        self._ensure_model()
        if self._model is False:
            return [self._hash_embed(t) for t in texts]
        vectors = self._model.encode(list(texts), normalize_embeddings=True)
        return [list(map(float, row)) for row in vectors]

    @staticmethod
    def _hash_embed(text: str, dims: int = 64) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        vals = [digest[i % len(digest)] / 255.0 for i in range(dims)]
        return vals
