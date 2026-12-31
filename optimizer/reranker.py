from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from app.rerank import rerank_results


class Reranker(Protocol):
    async def rerank(self, model_id: str, query: str, documents: Sequence[str]) -> Mapping[str, Any]: ...


class PromptReranker:
    """Use RAG's existing prompt, parsing, and validation path for chat LLMs."""

    def __init__(self, client: Any, timeout_seconds: float = 300.0) -> None:
        self._client = client
        self._timeout = timeout_seconds

    async def rerank(self, model_id: str, query: str, documents: Sequence[str]) -> Mapping[str, Any]:
        candidates = [
            {"chunk_id": str(index), "content": str(document), "score": 0.0}
            for index, document in enumerate(documents)
        ]
        ranked = await rerank_results(
            query,
            candidates,
            {"model": model_id, "timeout": self._timeout, "temperature": 0.0},
            self._client,
        )
        results = []
        for item in ranked:
            try:
                index = int(item["chunk_id"])
                score = float(item["rerank_score"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("prompt reranker returned an invalid candidate") from exc
            if not math.isfinite(score):
                raise ValueError("prompt reranker returned a non-finite score")
            results.append({"index": index, "relevance_score": score})
        return {"results": results}


class HybridReranker:
    """Dispatch by the controller's model mode without silent backend fallback."""

    def __init__(
        self,
        model_modes: Mapping[str, str],
        rank_backend: Reranker | None,
        prompt_backend: Reranker | None,
    ) -> None:
        if any(mode not in {"reranker", "llm"} for mode in model_modes.values()):
            raise ValueError("model modes must be reranker or llm")
        self._model_modes = dict(model_modes)
        self._rank_backend = rank_backend
        self._prompt_backend = prompt_backend

    async def rerank(self, model_id: str, query: str, documents: Sequence[str]) -> Mapping[str, Any]:
        mode = self._model_modes.get(model_id)
        if mode is None:
            raise ValueError(f"model is not configured for optimizer evaluation: {model_id}")
        backend = self._rank_backend if mode == "reranker" else self._prompt_backend
        if backend is None:
            raise RuntimeError(f"optimizer backend for model mode {mode} is not configured")
        return await backend.rerank(model_id, query, documents)

    async def close(self) -> None:
        for backend in (self._rank_backend, self._prompt_backend):
            close = getattr(backend, "close", None)
            if close is not None:
                await close()
