#!/usr/bin/env python3
"""Compare router-served rerankers on the fixed human-graded benchmark."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import uuid
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.rerank_endpoint import HttpReranker  # noqa: E402
from optimizer.evaluator import BenchmarkEvaluator  # noqa: E402
from optimizer.persistence import RunStore  # noqa: E402
from optimizer.router_runtime import RouterController  # noqa: E402


async def _release(controller: RouterController, store: RunStore, model_id: str) -> None:
    """Unload after any outcome; a cleanup failure is recorded, never raised."""
    try:
        await controller.unload(model_id)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        store.add_evaluation({
            "record_type": "optimizer_cleanup_error",
            "evaluation_id": f"{model_id}:cleanup:{uuid.uuid4()}",
            "model_id": model_id, "question_id": None, "status": "error", "error": error,
        })
        print(f"cleanup failed for {model_id}: {error}", file=sys.stderr)


async def compare(
    url: str, dataset_path: Path, output: Path, models: list[str],
    transport: httpx.AsyncBaseTransport | None = None,
) -> None:
    """Run or resume one comparison; records are checkpointed as they arrive."""
    payload = dataset_path.read_bytes()
    dataset = json.loads(payload)
    digest = hashlib.sha256(payload).hexdigest()
    async with httpx.AsyncClient(base_url=url, timeout=300, transport=transport) as client:

        async def fetch(path: str) -> dict:
            return (await client.get(path)).raise_for_status().json()

        if output.exists():
            store = RunStore.open(output)
            configuration = store.snapshot()["configuration"]
            if configuration["dataset_sha256"] != digest or configuration["models"] != models:
                raise ValueError("existing report belongs to a different comparison")
            if store.snapshot()["status"] == "completed":
                return
        else:
            offered = {row["id"]: row["status"]["args"] for row in (await fetch("/models"))["data"]}
            missing = [model for model in models if model not in offered]
            if missing:
                raise ValueError(f"models not offered by the router: {missing}")
            store = RunStore.create(output, str(uuid.uuid4()), {
                "dataset_sha256": digest,
                "backend": "llama.cpp router",
                "backend_version": (await fetch("/props"))["build_info"],
                "server_executable": offered[models[0]][0],
                "hardware": await fetch("/hardware.json"),
                "models": models,
            })
        run_id = store.snapshot()["run_id"]
        controller = RouterController(client, timeout_seconds=600)
        reranker = HttpReranker(url, transport=transport)
        evaluator = BenchmarkEvaluator(controller, reranker)
        try:
            for model_id in models:
                rows = [r for r in store.snapshot()["evaluations"] if r["model_id"] == model_id]
                if any(r["record_type"] == "optimizer_summary" for r in rows):
                    continue
                try:
                    summary = await evaluator.evaluate_configuration(
                        run_id, model_id, {}, "comparison", model_id, dataset,
                        on_record=store.add_evaluation,
                        question_ids=[str(case["id"]) for case in dataset["cases"]],
                        completed_question_ids=[r["question_id"] for r in rows if r["question_id"]],
                    )
                    rows = [r for r in store.snapshot()["evaluations"] if r["model_id"] == model_id]
                    successful = [r for r in rows if r["status"] == "ok"]
                    total = evaluator._summary(
                        run_id, model_id, {}, "comparison", model_id, summary["initialization_ms"],
                        summary["effective_arguments"], successful, len(rows) - len(successful),
                    )
                    store.add_evaluation({
                        **total, "record_type": "optimizer_summary",
                        "evaluation_id": f"{model_id}:summary",
                    })
                    print(json.dumps({k: v for k, v in total.items() if k != "effective_arguments"}))
                finally:
                    await _release(controller, store, model_id)
            store.set_status("completed")
        finally:
            await reranker.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--models", nargs="+", required=True)
    args = parser.parse_args()
    asyncio.run(compare(args.url, args.dataset, args.output, args.models))


if __name__ == "__main__":
    main()
