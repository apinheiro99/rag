from __future__ import annotations

import inspect
import math
import time
from datetime import datetime, timezone
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Protocol

from app.rerank_endpoint import ranked_scores

from .metrics import ndcg, top1_hit


TRIAGE_QUESTION_IDS = ("Q157", "Q081", "Q162", "Q109", "Q016")


class RuntimeController(Protocol):
    async def prepare(self, model_id: str, parameters: Mapping[str, int]) -> Mapping[str, Any]: ...


class Reranker(Protocol):
    async def rerank(self, model_id: str, query: str, documents: Sequence[str]) -> Mapping[str, Any]: ...


RecordCallback = Callable[[dict[str, Any]], Any | Awaitable[Any]]


class BenchmarkEvaluator:
    def __init__(self, controller: RuntimeController, reranker: Reranker) -> None:
        self._controller = controller
        self._reranker = reranker

    async def evaluate_configuration(
        self,
        run_id: str,
        model_id: str,
        parameters: Mapping[str, int],
        method: str,
        configuration_id: str,
        dataset: Mapping[str, Any],
        on_record: RecordCallback | None = None,
        repeat: int = 1,
        completed_question_ids: Sequence[str] = (),
        question_ids: Sequence[str] | None = None,
        phase: str = "search",
    ) -> dict[str, Any]:
        if phase not in {"search", "validation"}:
            raise ValueError("evaluation phase must be search or validation")
        cases = self._select_cases(dataset, question_ids)
        completed_ids = set(completed_question_ids)
        pending_cases = [case for case in cases if str(case["id"]) not in completed_ids]
        startup_ms: float | None = None
        arguments: list[str] = []
        try:
            controller_state = await self._controller.prepare(model_id, parameters)
            startup_ms = self._valid_duration(controller_state.get("initialization_ms"), "initialization_ms")
            effective = controller_state.get("effective_arguments")
            if not isinstance(effective, list) or any(not isinstance(arg, str) for arg in effective):
                raise ValueError("controller must return effective arguments as a string list")
            arguments = list(effective)
            first_documents = self._documents(cases[0])
            await self._reranker.rerank(model_id, str(cases[0]["query"]), first_documents)
        except Exception as exc:
            record = self._error_record(run_id, model_id, parameters, method, configuration_id,
                                        repeat, None, exc, phase)
            await self._persist(record, on_record)
            return self._summary(run_id, model_id, parameters, method, configuration_id,
                                 startup_ms, arguments, [], 1)

        successful: list[dict[str, Any]] = []
        error_count = 0
        for case in pending_cases:
            question_id = str(case["id"])
            documents = self._documents(case)
            grades = [int(candidate.get("relevance_grade", 0)) for candidate in case["response"]["results"]]
            evaluation_id = (
                f"{configuration_id}:{repeat}:{question_id}"
                if phase == "search"
                else f"{configuration_id}:{phase}:{repeat}:{question_id}"
            )
            started = time.perf_counter()
            try:
                raw = await self._reranker.rerank(model_id, str(case["query"]), documents)
                elapsed_ms = (time.perf_counter() - started) * 1000
                ranked_grades = self._ranked_grades(raw, grades)
                record = {
                    "schema_version": 1,
                    "record_type": "optimizer_evaluation",
                    "evaluation_id": evaluation_id,
                    "phase": phase,
                    "run_id": run_id,
                    "configuration_id": configuration_id,
                    "method": method,
                    "model_id": model_id,
                    "parameters": dict(parameters),
                    "repeat": repeat,
                    "question_id": question_id,
                    "query": str(case["query"]),
                    "input_candidates": case["response"]["results"],
                    "raw_response": raw,
                    "status": "ok",
                    "ndcg": ndcg(ranked_grades),
                    "baseline_ndcg": ndcg(grades),
                    "top1_hit": top1_hit(ranked_grades),
                    "baseline_top1_hit": top1_hit(grades),
                    "elapsed_ms": round(elapsed_ms, 3),
                    "initialization_ms": startup_ms,
                    "effective_arguments": list(arguments),
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                }
                successful.append(record)
            except Exception as exc:
                error_count += 1
                record = self._error_record(run_id, model_id, parameters, method,
                                            configuration_id, repeat, case, exc, phase)
                record["evaluation_id"] = evaluation_id
                record["initialization_ms"] = startup_ms
                record["effective_arguments"] = list(arguments)
            await self._persist(record, on_record)
        return self._summary(run_id, model_id, parameters, method, configuration_id,
                             startup_ms, arguments, successful, error_count)

    @staticmethod
    def _select_triage(dataset: Mapping[str, Any]) -> list[dict[str, Any]]:
        return BenchmarkEvaluator._select_cases(dataset, TRIAGE_QUESTION_IDS)

    @staticmethod
    def _select_cases(
        dataset: Mapping[str, Any], question_ids: Sequence[str] | None,
    ) -> list[dict[str, Any]]:
        raw_cases = dataset.get("cases")
        if dataset.get("grades_pending") is not False:
            raise ValueError("optimizer requires the fixed human-graded benchmark")
        if not isinstance(raw_cases, list):
            raise ValueError("graded benchmark cases are missing")
        by_id = {str(case.get("id")): case for case in raw_cases if isinstance(case, dict)}
        requested = tuple(question_ids) if question_ids is not None else TRIAGE_QUESTION_IDS
        if not requested or len(requested) != len(set(requested)):
            raise ValueError("evaluation question IDs must be non-empty and unique")
        missing = [question_id for question_id in requested if question_id not in by_id]
        if missing:
            raise ValueError(f"evaluation questions missing from benchmark dataset: {missing}")
        return [by_id[question_id] for question_id in requested]

    @staticmethod
    def _documents(case: Mapping[str, Any]) -> list[str]:
        try:
            candidates = case["response"]["results"]
            documents = [str(candidate["content"]) for candidate in candidates]
        except (KeyError, TypeError) as exc:
            raise ValueError("benchmark case is missing candidate content") from exc
        if not documents:
            raise ValueError("benchmark case has no candidates")
        return documents

    @staticmethod
    def _ranked_grades(raw: Mapping[str, Any], grades: Sequence[int]) -> list[int]:
        return [grades[index] for index, _ in ranked_scores(raw, len(grades))]

    @staticmethod
    def _error_record(
        run_id: str,
        model_id: str,
        parameters: Mapping[str, int],
        method: str,
        configuration_id: str,
        repeat: int,
        case: Mapping[str, Any] | None,
        error: Exception,
        phase: str = "search",
    ) -> dict[str, Any]:
        question_id = str(case["id"]) if case else None
        return {
            "schema_version": 1,
            "record_type": "optimizer_evaluation",
            "evaluation_id": (
                f"{configuration_id}:{repeat}:{question_id or 'prepare'}"
                if phase == "search"
                else f"{configuration_id}:{phase}:{repeat}:{question_id or 'prepare'}"
            ),
            "phase": phase,
            "run_id": run_id,
            "configuration_id": configuration_id,
            "method": method,
            "model_id": model_id,
            "parameters": dict(parameters),
            "repeat": repeat,
            "question_id": question_id,
            "query": str(case.get("query")) if case else None,
            "input_candidates": case.get("response", {}).get("results") if case else None,
            "raw_response": None,
            "status": "error",
            "error": f"{type(error).__name__}: {error}",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }

    @staticmethod
    async def _persist(record: dict[str, Any], callback: RecordCallback | None) -> None:
        if callback is None:
            return
        result = callback(record)
        if inspect.isawaitable(result):
            await result

    @staticmethod
    def _valid_duration(value: Any, name: str) -> float:
        duration = float(value)
        if not math.isfinite(duration) or duration < 0:
            raise ValueError(f"{name} must be finite and non-negative")
        return duration

    @staticmethod
    def _summary(
        run_id: str,
        model_id: str,
        parameters: Mapping[str, int],
        method: str,
        configuration_id: str,
        startup_ms: float | None,
        arguments: list[str],
        successful: list[dict[str, Any]],
        error_count: int,
    ) -> dict[str, Any]:
        return {
            "status": "error" if not successful else ("ok" if error_count == 0 else "completed_with_errors"),
            "run_id": run_id,
            "configuration_id": configuration_id,
            "method": method,
            "model_id": model_id,
            "parameters": dict(parameters),
            "completed": len(successful),
            "error_count": error_count,
            "ndcg_mean": sum(row["ndcg"] for row in successful) / len(successful) if successful else None,
            "latency_ms_mean": sum(row["elapsed_ms"] for row in successful) / len(successful) if successful else None,
            "top1_hits": sum(bool(row["top1_hit"]) for row in successful),
            "baseline_ndcg_mean": sum(row["baseline_ndcg"] for row in successful) / len(successful) if successful else None,
            "initialization_ms": startup_ms,
            "effective_arguments": list(arguments),
        }
