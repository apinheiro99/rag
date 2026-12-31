from __future__ import annotations

import asyncio
import json
import os
import statistics
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .metrics import dcg, ndcg, top1_hit

ROOT = Path(__file__).resolve().parent
STATIC_ROOT = ROOT.parent / "app" / "static"
PRIVATE_DATA_ROOT = Path(os.getenv(
    "DATA_DIR", str(ROOT.parent.parent / "rag-private" / "data")
)) / "rag-optimizer"
DATASET = PRIVATE_DATA_ROOT / "benchmark.json"
RUNS = PRIVATE_DATA_ROOT / "runs.jsonl"
ROUTER_SCRIPT = PRIVATE_DATA_ROOT / "controllers" / "windows" / "start-llama-router.ps1"
RERANK_URL = os.getenv("RERANK_URL", "").rstrip("/")
HTTP_TIMEOUT = float(os.getenv("RERANK_TIMEOUT_SECONDS", "300"))
app = FastAPI(title="RAG Optimizer Console", version="0.3.0")
job: dict[str, Any] | None = None
job_task: asyncio.Task | None = None


class BenchmarkRequest(BaseModel):
    repeats: int = Field(default=1, ge=1, le=3)
    models: list[str] = Field(default_factory=list, max_length=12)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_record(record: dict[str, Any]) -> None:
    RUNS.parent.mkdir(parents=True, exist_ok=True)
    with RUNS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_dataset() -> dict[str, Any]:
    try:
        data = json.loads(DATASET.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HTTPException(500, f"benchmark dataset unavailable: {exc}") from exc
    if data.get("grades_pending") or not data.get("cases"):
        raise HTTPException(500, "benchmark dataset is not graded")
    return data


def aggregate(items: list[dict[str, Any]]) -> dict[str, Any]:
    good = [x for x in items if x.get("status") == "ok"]
    by_model: dict[str, list[dict[str, Any]]] = {}
    for item in good:
        by_model.setdefault(item.get("model", "unknown"), []).append(item)

    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        repeats = sorted({int(x.get("repeat", 1)) for x in rows})
        repeat_ndcg = [statistics.mean(x["ndcg"] for x in rows if int(x.get("repeat", 1)) == repeat)
                       for repeat in repeats]
        repeat_baseline = [statistics.mean(x["baseline_ndcg"] for x in rows if int(x.get("repeat", 1)) == repeat)
                           for repeat in repeats]
        repeat_latency = [statistics.mean(x["elapsed_ms"] for x in rows if int(x.get("repeat", 1)) == repeat)
                          for repeat in repeats]
        return {
            "completed": len(rows), "repeats": len(repeats),
            "ndcg_mean": statistics.mean(repeat_ndcg),
            "ndcg_sd": statistics.stdev(repeat_ndcg) if len(repeat_ndcg) > 1 else None,
            "baseline_ndcg_mean": statistics.mean(repeat_baseline),
            "ndcg_delta": statistics.mean(repeat_ndcg) - statistics.mean(repeat_baseline),
            "latency_ms_mean": statistics.mean(repeat_latency),
            "latency_ms_sd": statistics.stdev(repeat_latency) if len(repeat_latency) > 1 else None,
            "top1_hits": sum(bool(x["top1_hit"]) for x in rows),
            "baseline_top1_hits": sum(bool(x["baseline_top1_hit"]) for x in rows),
        }

    overall = summarize(good) if good else {
        "completed": 0, "repeats": 0, "ndcg_mean": None, "ndcg_sd": None,
        "baseline_ndcg_mean": None, "ndcg_delta": None,
        "latency_ms_mean": None, "latency_ms_sd": None,
        "top1_hits": 0, "baseline_top1_hits": 0,
    }
    overall["errors"] = len(items) - len(good)
    overall["by_model"] = sorted(
        [{"model": name, **summarize(rows)} for name, rows in by_model.items()],
        key=lambda row: (-(row.get("ndcg_mean") or 0.0), row.get("latency_ms_mean") or float("inf")),
    )
    return overall


def latest_saved_benchmark() -> dict[str, Any] | None:
    if not RUNS.exists():
        return None
    records: list[dict[str, Any]] = []
    try:
        for line in RUNS.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("record_type") in {"benchmark_case", "benchmark_summary"}:
                records.append(record)
    except OSError:
        return None
    summaries = [x for x in records if x.get("record_type") == "benchmark_summary"]
    cases = [x for x in records if x.get("record_type") == "benchmark_case"]
    latest_id = summaries[-1].get("benchmark_id") if summaries else (cases[-1].get("benchmark_id") if cases else None)
    if not latest_id:
        return None
    related = [x for x in cases if x.get("benchmark_id") == latest_id]
    summary = next((x for x in reversed(summaries) if x.get("benchmark_id") == latest_id), None)
    repeats = max((int(x.get("repeat", 1)) for x in related), default=1)
    models = list(dict.fromkeys(x.get("model", "unknown") for x in related))
    target = len(read_dataset()["cases"]) * repeats * max(1, len(models))
    state = summary.get("status") if summary else "interrupted"
    return {
        "id": latest_id, "status": state, "total": target, "completed": len(related),
        "repeats": repeats, "models": models,
        "current_model": None, "items": [
            {k: x.get(k) for k in ("status", "model", "repeat", "question_id", "ndcg",
                                     "baseline_ndcg", "elapsed_ms", "top1_hit", "error")}
            for x in related
        ],
        "aggregate": aggregate(related),
    }


@app.get("/", include_in_schema=False)
async def home():
    return RedirectResponse("/static/index.html?optimizer-preview=1")


@app.get("/assets/app.js", include_in_schema=False)
async def frontend():
    return FileResponse(STATIC_ROOT / "app.js", media_type="text/javascript")

@app.get("/download/benchmark.json", include_in_schema=False)
async def download_benchmark_dataset():
    data = read_dataset()
    if len(data["cases"]) != 50:
        raise HTTPException(500, "expected the 50-question graded dataset")
    return FileResponse(DATASET, filename="rag-rerank-50-classified.json", media_type="application/json")


@app.get("/download/start-llama-router.ps1", include_in_schema=False)
async def download_router_script():
    return FileResponse(ROUTER_SCRIPT, filename="start-llama-router.ps1",
                        media_type="text/plain")


@app.get("/health")
async def health():
    return {"status": "ok", "service": "rag-optimizer-console", "version": app.version}


@app.get("/api/v1/status")
async def status():
    result: dict[str, Any] = {
        "service": "ok", "backend_url": RERANK_URL, "backend_status": "offline",
        "models": [], "mode": "unknown", "router_mode": False, "model_control": False,
        "note": "Backend indisponível.",
    }
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            hr = await client.get(f"{RERANK_URL}/health")
            hr.raise_for_status()
            mr = await client.get(f"{RERANK_URL}/models")
            mr.raise_for_status()
            body = mr.json()
            rows = body.get("data") or body.get("models") or []
            normalized: list[dict[str, Any]] = []
            router_mode = False
            for item in rows:
                state = item.get("status", {})
                state = state.get("value") if isinstance(state, dict) else None
                router_mode = router_mode or state is not None
                model_id = item.get("id") or item.get("name") or item.get("model")
                if model_id:
                    normalized.append({"id": model_id, "name": model_id, "status": state or "loaded"})
            if not normalized:
                vr = await client.get(f"{RERANK_URL}/v1/models")
                vr.raise_for_status()
                normalized = [{"id": m.get("id") or m.get("name") or m.get("model"),
                               "name": m.get("id") or m.get("name") or m.get("model"),
                               "status": "loaded"} for m in vr.json().get("models", [])]
            result.update({
                "backend_status": "online", "models": normalized,
                "router_mode": router_mode, "model_control": router_mode,
                "mode": "router" if router_mode else "single-loaded-model",
                "note": ("Router llama.cpp detectado: pode carregar e comparar os modelos listados."
                         if router_mode else "Servidor de modelo único: só está disponível o modelo já carregado."),
            })
    except Exception as exc:
        result["backend_error"] = f"{type(exc).__name__}: {exc}"
    return result


@app.get("/api/v1/benchmark/dataset")
async def dataset_status():
    data = read_dataset()
    return {"name": data.get("name"), "source": data.get("source_file"),
            "cases": len(data["cases"]), "top_k": data.get("top_k"),
            "graded": data.get("grades_pending") is False,
            "relevance_scale": data.get("grades", {}).get("scale", {})}


@app.get("/api/v1/benchmark")
async def benchmark_status():
    if job is not None:
        return job
    return latest_saved_benchmark() or {"status": "idle"}


@app.get("/api/v1/benchmark/export")
async def export_benchmark():
    saved = latest_saved_benchmark()
    benchmark_id = job.get("id") if job is not None else (saved or {}).get("id")
    if not benchmark_id:
        raise HTTPException(404, "no benchmark run to export")
    cases: list[dict[str, Any]] = []
    summary: dict[str, Any] | None = None
    if RUNS.exists():
        with RUNS.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record.get("benchmark_id") != benchmark_id:
                    continue
                if record.get("record_type") == "benchmark_case":
                    cases.append(record)
                elif record.get("record_type") == "benchmark_summary":
                    summary = record
    if not cases:
        raise HTTPException(404, "benchmark raw records not found")
    dataset = read_dataset()
    export = {
        "schema_version": 1,
        "record_type": "benchmark_export",
        "benchmark_id": benchmark_id,
        "dataset": {"name": dataset.get("name"), "source_file": dataset.get("source_file")},
        "status": (job or {}).get("status") if job and job.get("id") == benchmark_id else (summary or {}).get("status", "interrupted"),
        "summary": summary or {"aggregate": aggregate(cases)},
        "cases": cases,
    }
    return JSONResponse(
        export,
        headers={"Content-Disposition": f'attachment; filename="rag-optimizer-{benchmark_id}.json"'},
    )


@app.post("/api/v1/benchmark")
async def start_benchmark(payload: BenchmarkRequest):
    global job, job_task
    if job_task and not job_task.done():
        raise HTTPException(409, "benchmark already running")
    data = read_dataset()
    backend = await status()
    if backend["backend_status"] != "online" or not backend["models"]:
        raise HTTPException(503, "llama-server is not reachable or has no model")
    available = [item["id"] for item in backend["models"]]
    selected = payload.models or [available[0]]
    unknown = [model for model in selected if model not in available]
    if unknown:
        raise HTTPException(400, f"unknown model IDs: {unknown}")
    if not backend["router_mode"] and len(selected) > 1:
        raise HTTPException(400, "multiple models require llama-server router mode")
    job = {
        "id": str(uuid.uuid4()), "status": "running", "started_at": now(),
        "total": len(data["cases"]) * payload.repeats * len(selected), "completed": 0,
        "repeats": payload.repeats, "models": selected, "current_model": None,
        "cancel_requested": False, "items": [],
    }
    job_task = asyncio.create_task(run_benchmark(job, data))
    return {k: v for k, v in job.items() if k != "items"}


@app.post("/api/v1/benchmark/cancel")
async def cancel_benchmark():
    if not job or job.get("status") != "running":
        raise HTTPException(409, "no active benchmark")
    job["cancel_requested"] = True
    job["status"] = "stopping"
    return {"status": "stopping", "message": "vai parar ao concluir a pergunta em andamento"}


async def run_benchmark(current: dict[str, Any], data: dict[str, Any]) -> None:
    errors = 0
    try:
        async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
            for model_name in current["models"]:
                current["current_model"] = model_name
                for repeat in range(1, current["repeats"] + 1):
                    for case in data["cases"]:
                        if current["cancel_requested"]:
                            current["status"] = "cancelled"
                            break
                        started = time.perf_counter()
                        record: dict[str, Any] = {
                            "schema_version": 1, "record_type": "benchmark_case",
                            "benchmark_id": current["id"], "repeat": repeat,
                            "question_id": case["id"], "query": case["query"],
                            "model": model_name, "timestamp_utc": now(),
                            "backend_url": RERANK_URL,
                            "input_candidates": case["response"]["results"],
                        }
                        try:
                            candidates = case["response"]["results"]
                            docs = [item["content"] for item in candidates]
                            response = await client.post(
                                f"{RERANK_URL}/v1/rerank",
                                json={"model": model_name, "query": case["query"],
                                      "documents": docs, "top_n": len(docs)},
                            )
                            response.raise_for_status()
                            raw = response.json()
                            ordered = sorted(raw["results"],
                                             key=lambda x: float(x["relevance_score"]), reverse=True)
                            grades_by_index = [int(item.get("relevance_grade", 0)) for item in candidates]
                            ranked_grades = [grades_by_index[int(item["index"])] for item in ordered]
                            elapsed = round((time.perf_counter() - started) * 1000, 3)
                            item = {
                                "status": "ok", "repeat": repeat, "question_id": case["id"],
                                "model": model_name, "ndcg": ndcg(ranked_grades),
                                "baseline_ndcg": ndcg(grades_by_index),
                                "top1_hit": top1_hit(ranked_grades),
                                "baseline_top1_hit": top1_hit(grades_by_index),
                                "elapsed_ms": elapsed,
                            }
                            record.update(item)
                            record["raw_response"] = raw
                        except Exception as exc:
                            errors += 1
                            item = {
                                "status": "error", "repeat": repeat, "question_id": case["id"],
                                "model": model_name, "error": f"{type(exc).__name__}: {exc}",
                            }
                            record.update(item)
                        current["items"].append(item)
                        append_record(record)
                        current["completed"] += 1
                        current["aggregate"] = aggregate(current["items"])
                    if current["status"] == "cancelled":
                        break
                if current["status"] == "cancelled":
                    break
        current["current_model"] = None
        current["status"] = "cancelled" if current["status"] == "cancelled" else (
            "completed" if errors == 0 else "completed_with_errors")
        current["finished_at"] = now()
        current["aggregate"] = aggregate(current["items"])
        append_record({
            "schema_version": 1, "record_type": "benchmark_summary",
            "benchmark_id": current["id"], "status": current["status"],
            "models": current["models"], "repeats": current["repeats"],
            "aggregate": current["aggregate"], "timestamp_utc": now(),
        })
    except Exception as exc:
        current["status"] = "failed"
        current["error"] = f"{type(exc).__name__}: {exc}"
        current["finished_at"] = now()
        append_record({"schema_version": 1, "record_type": "benchmark_summary",
                       "benchmark_id": current["id"], "status": "failed",
                       "error": current["error"], "timestamp_utc": now()})


@app.post("/api/v1/rerank")
async def rerank(payload: BenchmarkRequest):
    raise HTTPException(410, "manual smoke endpoint removed; use /api/v1/benchmark")


app.mount("/static", StaticFiles(directory=STATIC_ROOT), name="static")
