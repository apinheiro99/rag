import json

import httpx
import pytest

from app.rerank_endpoint import HttpReranker, ranked_scores


def _client(handler):
    return HttpReranker("http://rank.test/", transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_rank_request_uses_jina_documents_contract():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.5}]})

    client = _client(handler)
    body = await client.rerank("qwen", "q", ["doc"])
    await client.close()

    assert seen["url"] == "http://rank.test/v1/rerank"
    assert seen["body"] == {"model": "qwen", "query": "q", "documents": ["doc"], "top_n": 1}
    assert body["results"][0]["index"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("response,error", [
    (httpx.Response(500, text="boom"), httpx.HTTPStatusError),
    (httpx.Response(200, text="not json"), ValueError),
    (httpx.Response(200, json=[1]), ValueError),
])
async def test_rank_endpoint_failures_are_raised(response, error):
    client = _client(lambda request: response)
    with pytest.raises(error):
        await client.rerank("qwen", "q", ["doc"])
    await client.close()


@pytest.mark.asyncio
async def test_rank_endpoint_network_failure_is_raised():
    def handler(request):
        raise httpx.ConnectError("down", request=request)

    client = _client(handler)
    with pytest.raises(httpx.ConnectError):
        await client.rerank("qwen", "q", ["doc"])
    await client.close()


@pytest.mark.asyncio
async def test_rank_endpoint_lists_models():
    client = _client(lambda request: httpx.Response(200, json={"data": [{"id": "qwen-8b"}]}))
    assert await client.list_models() == ["qwen-8b"]
    await client.close()


@pytest.mark.asyncio
async def test_rank_endpoint_rejects_malformed_model_list():
    client = _client(lambda request: httpx.Response(200, json={"models": []}))
    with pytest.raises(ValueError, match="model list"):
        await client.list_models()
    await client.close()


def test_rank_endpoint_requires_url():
    with pytest.raises(ValueError, match="URL"):
        HttpReranker("")


def _rows(*pairs):
    return {"results": [{"index": i, "relevance_score": s} for i, s in pairs]}


def test_ranked_scores_returns_every_index_in_score_order():
    assert ranked_scores(_rows((0, 0.1), (1, 0.9)), 2) == [(1, 0.9), (0, 0.1)]


@pytest.mark.parametrize("body", [
    {},
    _rows((0, 0.1)),
    _rows((0, 0.1), (0, 0.2)),
    _rows((0, 0.1), (2, 0.2)),
    _rows((0, 0.1), (True, 0.2)),
    _rows((0, 0.1), (1, float("nan"))),
    _rows((0, 0.1), (1, None)),
    {"results": [1, 2]},
])
def test_ranked_scores_rejects_partial_or_invalid_responses(body):
    with pytest.raises(ValueError):
        ranked_scores(body, 2)
