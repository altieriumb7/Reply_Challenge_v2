"""Langfuse tracing helper with graceful no-op fallback."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any


class TraceHelper:
    def __init__(self, public_key: str | None, secret_key: str | None, host: str | None) -> None:
        self.client = None
        if public_key and secret_key and host:
            try:
                from langfuse import Langfuse

                self.client = Langfuse(public_key=public_key, secret_key=secret_key, host=host)
            except Exception:
                self.client = None

    @contextmanager
    def span(self, name: str, metadata: dict[str, Any] | None = None):
        if self.client is None:
            yield None
            return
        span = self.client.trace(name=name, metadata=metadata or {})
        try:
            yield span
        finally:
            span.flush()
