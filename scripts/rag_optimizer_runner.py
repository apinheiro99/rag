from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from optimizer.coordinator import MultiModelOptimizationRunner
from app.rerank_endpoint import HttpReranker
from optimizer.evaluator import BenchmarkEvaluator
from optimizer.local_runtime import LlamaServerController, RuntimeProfile, parse_runtime_profile
from optimizer.persistence import RunStore
from optimizer.reranker import HybridReranker, PromptReranker
from optimizer.search_space import SearchSpace, supported_flags
from optimizer.validation import FinalistValidator


HANDOFF_PATH = ROOT / "handoff.json"
DATASET_PATH = ROOT / "benchmark.json"
PROFILE_PATH = ROOT / "runtime-profile.json"
STATE_PATH = ROOT / "optimizer-run.json"
REPORT_PATH = ROOT / "optimizer-report.json"
PARAMETER_FLAGS = (
    "--ctx-size", "--batch-size", "--ubatch-size", "--n-gpu-layers",
    "--threads", "--threads-batch",
)


class LlamaChatClient:
    def __init__(self, base_url: str, timeout_seconds: float) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds

    async def chat_completion(
        self, messages: list[dict[str, str]], model: str, **options: Any,
    ) -> dict[str, Any]:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": options.get("temperature", 0.0),
            "max_tokens": options.get("max_tokens", 1500),
            "stream": False,
        }
        async with httpx.AsyncClient(timeout=options.get("timeout", self._timeout)) as client:
            response = await client.post(f"{self._base_url}/v1/chat/completions", json=payload)
            response.raise_for_status()
            body = response.json()
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("llama-server returned no chat completion choices")
        content = choices[0].get("message", {}).get("content")
        if not isinstance(content, str):
            raise ValueError("llama-server returned no text content")
        return {"content": content}

    async def chat(
        self, messages: list[dict[str, str]], model: str, **options: Any,
    ) -> str:
        response = await self.chat_completion(messages, model, **options)
        return response["content"]


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


def write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def discover_help(executable: str) -> tuple[str, frozenset[str]]:
    completed = subprocess.run(
        [executable, "--help"], check=False, capture_output=True,
        text=True, timeout=30, shell=False,
    )
    help_text = f"{completed.stdout}\n{completed.stderr}"
    flags = supported_flags(help_text)
    if not flags:
        raise RuntimeError("llama-server --help did not expose any supported long flags")
    return help_text, flags


def ask_parameter_values(flag: str) -> list[int] | None:
    while True:
        raw = input(f"Allowed values for {flag} (comma-separated integers, blank to skip): ").strip()
        if not raw:
            return None
        try:
            values = [int(item.strip()) for item in raw.split(",")]
        except ValueError:
            print("Enter whole numbers separated by commas.")
            continue
        if any(value < 0 for value in values) or len(values) != len(set(values)):
            print("Values must be non-negative and unique.")
            continue
        return values


def setup_profile(handoff: dict[str, Any]) -> RuntimeProfile:
    print("RAG Optimizer local setup. This script runs on this computer and starts only its own llama-server child process.")
    executable = input("Path to llama-server executable: ").strip().strip('"')
    help_text, flags = discover_help(executable)
    print("Detected supported optimization flags:")
    selected_flags = [flag for flag in PARAMETER_FLAGS if flag in flags]
    if not selected_flags:
        raise RuntimeError("installed llama-server does not support the optimizer parameter list")
    for flag in selected_flags:
        print(f"  {flag}")
    print(f"CPU logical cores detected: {os.cpu_count() or 'unknown'}")
    try:
        report = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            check=False, capture_output=True, text=True, timeout=5, shell=False,
        )
        if report.returncode == 0 and report.stdout.strip():
            print("GPU memory detected (MiB): " + ", ".join(line.strip() for line in report.stdout.splitlines() if line.strip()))
    except (FileNotFoundError, subprocess.TimeoutExpired):
        print("GPU memory detection unavailable; use values valid for this device.")

    models: dict[str, dict[str, str]] = {}
    modes = handoff.get("model_modes", {})
    if any(modes.get(model_id) == "reranker" for model_id in handoff["model_ids"]) and "--reranking" not in flags:
        raise RuntimeError("this llama-server build does not expose the required --reranking flag")
    for model_id in handoff["model_ids"]:
        while True:
            model_path = input(f"GGUF path for {model_id}: ").strip().strip('"')
            if Path(model_path).is_file():
                break
            print("That file was not found. Enter the local GGUF path.")
        models[model_id] = {"path": model_path, "mode": modes[model_id]}

    values: dict[str, list[int]] = {}
    for flag in selected_flags:
        candidates = ask_parameter_values(flag)
        if candidates:
            values[flag] = candidates
    if not values:
        raise ValueError("at least one supported parameter needs allowed values")
    port_text = input("Dedicated local llama-server port [1236]: ").strip()
    port = int(port_text) if port_text else 1236
    profile_data = {
        "server_executable": executable,
        "host": "127.0.0.1",
        "port": port,
        "startup_timeout_seconds": 180,
        "models": models,
        "parameter_values": values,
    }
    profile = parse_runtime_profile(profile_data)
    for model_id in handoff["model_ids"]:
        SearchSpace.from_help(model_id, help_text, values)
    write_json(PROFILE_PATH, profile_data)
    print(f"Runtime profile saved to {PROFILE_PATH.name}.")
    return profile


def export_report(store: RunStore, path: Path) -> None:
    snapshot = store.snapshot()
    report = {
        "schema_version": 1,
        "record_type": "optimizer_manual_report",
        "run_id": snapshot["run_id"],
        "dataset_sha256": snapshot["configuration"]["dataset_sha256"],
        "evaluations": [
            {key: value for key, value in row.items() if key not in {"input_candidates", "query"}}
            for row in snapshot["evaluations"]
            if row.get("record_type") == "optimizer_evaluation"
        ],
    }
    write_json(path, report)


async def run_optimizer(handoff: dict[str, Any], dataset: dict[str, Any], profile: RuntimeProfile) -> None:
    dataset_bytes = DATASET_PATH.read_bytes()
    digest = hashlib.sha256(dataset_bytes).hexdigest()
    if digest != handoff["dataset"]["sha256"]:
        raise ValueError("benchmark.json does not match the dataset fingerprint in handoff.json")
    if set(profile.models) != set(handoff["model_ids"]):
        raise ValueError("runtime profile model list does not match the handoff")
    if any(profile.models[model_id].mode != handoff["model_modes"][model_id] for model_id in handoff["model_ids"]):
        raise ValueError("runtime profile model modes do not match the handoff")
    help_text, _ = discover_help(str(profile.server_executable))
    spaces = [
        SearchSpace.from_help(model_id, help_text, profile.parameter_values)
        for model_id in handoff["model_ids"]
    ]
    config = {
        "mode": "manual_handoff",
        "model_ids": handoff["model_ids"],
        "model_modes": handoff["model_modes"],
        "allocations": handoff["allocations"],
        "seed": handoff.get("seed"),
        "dataset_sha256": digest,
    }
    if STATE_PATH.exists():
        store = RunStore.open(STATE_PATH)
        if store.snapshot()["run_id"] != handoff["run_id"]:
            raise ValueError("optimizer-run.json belongs to a different run")
    else:
        store = RunStore.create(STATE_PATH, handoff["run_id"], config)
    if store.snapshot()["status"] in {"completed", "failed"}:
        export_report(store, REPORT_PATH)
        print(f"Existing local run is {store.snapshot()['status']}; report exported.")
        return

    controller = LlamaServerController(profile, ROOT / "llama-server.log")
    base_url = f"http://{profile.host}:{profile.port}"
    rank_backend = HttpReranker(base_url)
    prompt_backend = PromptReranker(LlamaChatClient(base_url, profile.startup_timeout_seconds))
    reranker = HybridReranker(handoff["model_modes"], rank_backend, prompt_backend)
    try:
        result = await MultiModelOptimizationRunner(
            BenchmarkEvaluator(controller, reranker),
            spaces,
            store,
            dataset,
            handoff["allocations"],
            seed=handoff.get("seed"),
        ).run(finalize=False)
        if result["status"] != "failed":
            finalists = [item for model_frontier in result["pareto"].values() for item in model_frontier]
            validation = await FinalistValidator(
                BenchmarkEvaluator(controller, reranker), store, dataset,
            ).run(finalists, repeats=3, expected_cases=50)
            store.set_status("completed")
            print(f"Validated {len(validation)} Pareto finalists on 50 questions × 3 repeats.")
    finally:
        controller.close()
        await reranker.close()
        export_report(store, REPORT_PATH)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a downloaded RAG Optimizer handoff locally.")
    parser.add_argument("--setup", action="store_true", help="create or replace runtime-profile.json")
    options = parser.parse_args()
    handoff = read_json(HANDOFF_PATH)
    dataset = read_json(DATASET_PATH)
    if options.setup or not PROFILE_PATH.exists():
        profile = setup_profile(handoff)
    else:
        profile = parse_runtime_profile(read_json(PROFILE_PATH))
    asyncio.run(run_optimizer(handoff, dataset, profile))
    print(f"Optimization run is saved in {STATE_PATH.name}; return {REPORT_PATH.name} to the web UI.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
        print(f"RAG Optimizer failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
