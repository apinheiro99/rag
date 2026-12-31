"""HTTP adapter for a rank-capable (llama.cpp `/v1/rerank`) server."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import httpx


class HttpReranker:
    def __init__(self, base_url: str, timeout_seconds: float = 300,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        if not base_url:
            raise ValueError("rerank backend URL must be configured")
        self._base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(timeout=timeout_seconds, transport=transport)

    async def rerank(self, model_id: str, query: str, documents: Sequence[str]) -> Mapping[str, Any]:
        response = await self._client.post(
            f"{self._base_url}/v1/rerank",
            json={"model": model_id, "query": query, "documents": list(documents),
                  "top_n": len(documents)},
        )
        return self._json_object(response, "rerank")

    async def list_models(self) -> list[str]:
        response = await self._client.get(f"{self._base_url}/v1/models")
        rows = self._json_object(response, "model list").get("data")
        if not isinstance(rows, list) or not all(isinstance(row, dict) and row.get("id") for row in rows):
            raise ValueError("model list response must contain data[].id")
        return [str(row["id"]) for row in rows]

    async def close(self) -> None:
        await self._client.aclose()

    @staticmethod
    def _json_object(response: httpx.Response, label: str) -> Mapping[str, Any]:
        response.raise_for_status()
        body = response.json()
        if not isinstance(body, dict):
            raise ValueError(f"{label} response must be a JSON object")
        return body


def ranked_scores(body: Mapping[str, Any], count: int) -> list[tuple[int, float]]:
    """Return (candidate index, score), best first, only for a complete response."""
    results = body.get("results")
    if not isinstance(results, list) or len(results) != count:
        raise ValueError("rerank response must return every candidate exactly once")
    scores: dict[int, float] = {}
    for item in results:
        if not isinstance(item, dict):
            raise ValueError("rerank result must be an object")
        index = item.get("index")
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < count:
            raise ValueError("rerank response contains an invalid candidate index")
        if index in scores:
            raise ValueError("rerank response contains a duplicate candidate index")
        score = item.get("relevance_score")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError("rerank response contains a non-finite score")
        scores[index] = float(score)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
