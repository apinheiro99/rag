"""Smoke test against a real rank-pooling server; needs RERANK_SMOKE_URL and RERANK_SMOKE_MODEL."""
import os

import pytest

from app.rerank import rerank_results

URL = os.getenv("RERANK_SMOKE_URL")
MODEL = os.getenv("RERANK_SMOKE_MODEL")


@pytest.mark.asyncio
@pytest.mark.skipif(not (URL and MODEL), reason="real rank endpoint not configured")
async def test_real_rank_endpoint_puts_the_answer_first():
    candidates = [
        {"chunk_id": "bread", "score": 0.9, "content": "Knead the dough and let it rise for an hour."},
        {"chunk_id": "answer", "score": 0.5, "content": "Paris is the capital city of France."},
        {"chunk_id": "tides", "score": 0.7, "content": "Tides are driven mainly by the Moon's gravity."},
    ]

    ranked = await rerank_results(
        "What is the capital of France?", candidates,
        {"backend": "llama.cpp", "url": URL, "model": MODEL, "timeout": 120}, None,
    )

    assert ranked[0]["chunk_id"] == "answer"
