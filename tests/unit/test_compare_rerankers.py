import asyncio
import json

import httpx

from scripts.compare_rerankers import compare

DATASET = {"grades_pending": False, "cases": [
    {"id": question, "query": "q", "response": {"results": [
        {"content": "a", "relevance_grade": 0}, {"content": "b", "relevance_grade": 2}]}}
    for question in ("Q1", "Q2")
]}


def fake_server(rerank_calls):
    loaded = set()

    def handler(request):
        path = request.url.path
        if path == "/props":
            return httpx.Response(200, json={"build_info": "b1"})
        if path == "/hardware.json":
            return httpx.Response(200, json={"gpu": ["card"]})
        if path == "/models":
            return httpx.Response(200, json={"data": [{"id": "model-a", "status": {
                "value": "loaded" if loaded else "unloaded",
                "args": ["llama-server.exe", "--reranking"]}}]})
        if path == "/models/load":
            loaded.add("model-a")
        elif path == "/models/unload":
            loaded.clear()
        else:
            rerank_calls.append(path)
            return httpx.Response(200, json={"results": [
                {"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.1}]})
        return httpx.Response(200, json={"success": True})

    return httpx.MockTransport(handler)


def test_report_holds_provenance_cases_and_summary_and_resumes(tmp_path):
    dataset = tmp_path / "benchmark.json"
    dataset.write_text(json.dumps(DATASET))
    output = tmp_path / "report.json"
    calls = []
    for _ in range(2):
        asyncio.run(compare("http://router", dataset, output, ["model-a"], fake_server(calls)))

    report = json.loads(output.read_text())
    assert report["status"] == "completed"
    assert report["configuration"]["hardware"] == {"gpu": ["card"]}
    assert report["configuration"]["server_executable"] == "llama-server.exe"
    summary = report["evaluations"][-1]
    assert summary["record_type"] == "optimizer_summary"
    assert (summary["completed"], summary["error_count"], summary["top1_hits"]) == (2, 0, 2)
    assert len(report["evaluations"]) == 3
    assert len(calls) == 3  # warm-up plus two cases; the finished run is not repeated


def test_cleanup_unloads_after_warm_up_failure_and_keeps_both_errors(tmp_path):
    dataset = tmp_path / "benchmark.json"
    dataset.write_text(json.dumps(DATASET))
    for unload_status in (200, 500):
        output = tmp_path / f"report-{unload_status}.json"
        loaded, unloads = set(), []

        def handler(request):
            path = request.url.path
            if path == "/props":
                return httpx.Response(200, json={"build_info": "b1"})
            if path == "/hardware.json":
                return httpx.Response(200, json={})
            if path == "/models":
                return httpx.Response(200, json={"data": [{"id": "model-a", "status": {
                    "value": "loaded" if loaded else "unloaded", "args": ["llama-server.exe"]}}]})
            if path == "/models/load":
                loaded.add("model-a")
                return httpx.Response(200, json={})
            if path == "/models/unload":
                unloads.append(path)
                if unload_status == 200:
                    loaded.clear()
                return httpx.Response(unload_status, json={})
            return httpx.Response(503, text="warm-up broke")

        asyncio.run(compare("http://router", dataset, output, ["model-a"],
                            httpx.MockTransport(handler)))

        records = json.loads(output.read_text())["evaluations"]
        assert unloads == ["/models/unload"]
        assert records[0]["status"] == "error" and "503" in json.dumps(records[0])
        summary = next(r for r in records if r["record_type"] == "optimizer_summary")
        assert (summary["completed"], summary["error_count"]) == (0, 1)
        cleanup = [r for r in records if r["record_type"] == "optimizer_cleanup_error"]
        assert len(cleanup) == (unload_status == 500)
