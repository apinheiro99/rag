import pytest

from optimizer.reranker import HybridReranker, PromptReranker


class FakeRankBackend:
    def __init__(self):
        self.calls = []

    async def rerank(self, model_id, query, documents):
        self.calls.append((model_id, query, documents))
        return {"results": [{"index": 1, "relevance_score": 0.9},
                            {"index": 0, "relevance_score": 0.1}]}


class FakePromptClient:
    async def chat(self, messages, model, **kwargs):
        self.messages = messages
        return '[{"chunk_id":"1","score":0.9},{"chunk_id":"0","score":0.1}]'


@pytest.mark.asyncio
async def test_hybrid_reranker_dispatches_specialized_models_to_rank_endpoint():
    rank = FakeRankBackend()
    hybrid = HybridReranker({"bge-reranker": "reranker"}, rank, None)

    result = await hybrid.rerank("bge-reranker", "query", ["doc one", "doc two"])

    assert result["results"][0]["index"] == 1
    assert rank.calls == [("bge-reranker", "query", ["doc one", "doc two"])]


@pytest.mark.asyncio
async def test_prompt_reranker_reuses_the_rag_rerank_parser_and_preserves_candidate_indices():
    client = FakePromptClient()
    prompt = PromptReranker(client)
    hybrid = HybridReranker({"gemma-4": "llm"}, None, prompt)

    result = await hybrid.rerank("gemma-4", "query", ["doc one", "doc two"])

    assert result["results"] == [
        {"index": 1, "relevance_score": 0.9},
        {"index": 0, "relevance_score": 0.1},
    ]
    assert "chunk_id=0" in client.messages[0]["content"]


@pytest.mark.asyncio
async def test_hybrid_reranker_rejects_unconfigured_models_without_fallback():
    hybrid = HybridReranker({}, FakeRankBackend(), None)

    with pytest.raises(ValueError, match="not configured"):
        await hybrid.rerank("unknown", "query", ["doc"])
