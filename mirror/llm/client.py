"""OpenRouter-compatible chat client with fallback behavior."""

from __future__ import annotations

import hashlib
import json
from typing import Any


class LLMClient:
    """Minimal OpenAI-compatible client wrapper for OpenRouter."""

    def __init__(self, api_key: str | None, base_url: str = "https://openrouter.ai/api/v1") -> None:
        self.api_key = api_key
        self.base_url = base_url
        self._client = None
        self._cache: dict[str, dict[str, Any]] = {}

    def _ensure(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.api_key:
            self._client = False
            return self._client
        try:
            from openai import OpenAI

            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        except Exception:
            self._client = False
        return self._client

    def chat_json(self, model: str | None, system_prompt: str, user_payload: dict[str, Any]) -> dict[str, Any]:
        """Run chat completion and parse json; fallback echoes payload summary."""
        cache_key = hashlib.sha256((str(model) + system_prompt + json.dumps(user_payload, sort_keys=True, ensure_ascii=False)).encode("utf-8")).hexdigest()
        if cache_key in self._cache:
            return self._cache[cache_key]

        client = self._ensure()
        if client is False or not model:
            result = {"fallback": True, "note": "LLM unavailable; deterministic fallback used", "input": user_payload}
            self._cache[cache_key] = result
            return result

        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or "{}"
        result = json.loads(content)
        self._cache[cache_key] = result
        return result
