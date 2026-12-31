import asyncio
import json

import httpx
import pytest

from optimizer.router_runtime import RouterController


def make_router(statuses):
    calls = []
    remaining = list(statuses)

    def handler(request):
        calls.append((request.method, request.url.path))
        if request.method == "POST":
            assert json.loads(request.content) == {"model": "model-a"}
            return httpx.Response(200, json={"success": True})
        status = remaining.pop(0) if len(remaining) > 1 else remaining[0]
        return httpx.Response(200, json={"data": [{"id": "model-a", "status": status}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://router")
    return client, calls


def prepare(statuses, parameters=None, timeout=1.0):
    client, calls = make_router(statuses)
    controller = RouterController(client, timeout_seconds=timeout, poll_interval_seconds=0)
    return asyncio.run(controller.prepare("model-a", parameters or {})), calls


def test_reloads_model_and_reports_router_arguments():
    args = ["C:/llama-server.exe", "--reranking", "--ctx-size", "8192"]
    state, calls = prepare([
        {"value": "loaded", "args": args},
        {"value": "unloaded"},
        {"value": "loading"},
        {"value": "loaded", "args": args},
    ])

    assert state["effective_arguments"] == args[1:]
    assert state["initialization_ms"] >= 0
    assert [path for method, path in calls if method == "POST"] == ["/models/unload", "/models/load"]


def test_load_failure_is_raised():
    with pytest.raises(RuntimeError, match="failed to load"):
        prepare([{"value": "unloaded"}, {"value": "unloaded", "failed": True}])


def test_load_timeout_is_raised():
    with pytest.raises(TimeoutError):
        prepare([{"value": "unloaded"}, {"value": "loading"}], timeout=0.01)


def test_unknown_model_and_parameters_are_rejected():
    client, _ = make_router([{"value": "unloaded"}])
    controller = RouterController(client, timeout_seconds=1, poll_interval_seconds=0)
    with pytest.raises(ValueError, match="not offered"):
        asyncio.run(controller.prepare("model-b", {}))
    with pytest.raises(ValueError, match="parameters"):
        asyncio.run(controller.prepare("model-a", {"--ctx-size": 1}))
