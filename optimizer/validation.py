from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from typing import Any

from .evaluator import BenchmarkEvaluator
from .persistence import RunStore


class FinalistValidator:
    """Run each non-dominated finalist on the complete benchmark three times."""

    def __init__(
        self,
        evaluator: BenchmarkEvaluator,
        store: RunStore,
        dataset: Mapping[str, Any],
    ) -> None:
        self._evaluator = evaluator
        self._store = store
        self._dataset = dataset

    async def run(
        self,
        finalists: Sequence[Mapping[str, Any]],
        repeats: int = 3,
        expected_cases: int = 50,
    ) -> list[dict[str, Any]]:
        if repeats < 1:
            raise ValueError("validation repeat count must be positive")
        if self._store.snapshot()["status"] != "running":
            raise ValueError("finalist validation requires a running optimization")
        if self._dataset.get("grades_pending") is not False:
            raise ValueError("finalist validation requires the human-graded benchmark")
        cases = self._dataset.get("cases")
        if not isinstance(cases, list) or len(cases) != expected_cases:
            raise ValueError(f"finalist validation requires exactly {expected_cases} questions")
        question_ids = [str(case.get("id")) for case in cases if isinstance(case, dict)]
        if len(question_ids) != expected_cases or len(set(question_ids)) != expected_cases:
            raise ValueError("finalist validation question IDs must be present and unique")

        run_id = self._store.snapshot()["run_id"]
        for finalist in finalists:
            configuration_id = str(finalist.get("configuration_id") or "")
            model_id = str(finalist.get("model_id") or "")
            parameters = finalist.get("parameters")
            method = str(finalist.get("method") or "")
            if not configuration_id or not model_id or not isinstance(parameters, dict) or not method:
                raise ValueError("finalist requires configuration_id, model_id, parameters and method")

            for repeat in range(1, repeats + 1):
                existing = [
                    row for row in self._store.snapshot()["evaluations"]
                    if row.get("record_type") == "optimizer_evaluation"
                    and row.get("configuration_id") == configuration_id
                    and row.get("phase") == "validation"
                    and row.get("repeat") == repeat
                ]
                if any(row.get("question_id") is None and row.get("status") == "error" for row in existing):
                    continue
                completed_ids = [str(row["question_id"]) for row in existing if row.get("question_id") is not None]
                if set(completed_ids) == set(question_ids):
                    continue
                await self._evaluator.evaluate_configuration(
                    run_id=run_id,
                    model_id=model_id,
                    parameters=parameters,
                    method=method,
                    configuration_id=configuration_id,
                    dataset=self._dataset,
                    on_record=self._store.add_evaluation,
                    repeat=repeat,
                    completed_question_ids=completed_ids,
                    question_ids=question_ids,
                    phase="validation",
                )
        return [self._summarize(finalist, repeats) for finalist in finalists]

    def _summarize(self, finalist: Mapping[str, Any], repeats: int) -> dict[str, Any]:
        configuration_id = finalist["configuration_id"]
        records = [
            row for row in self._store.snapshot()["evaluations"]
            if row.get("record_type") == "optimizer_evaluation"
            and row.get("configuration_id") == configuration_id
            and row.get("phase") == "validation"
        ]
        successful = [row for row in records if row.get("status") == "ok"]
        round_ndcg: list[float] = []
        round_latency: list[float] = []
        for repeat in range(1, repeats + 1):
            rows = [row for row in successful if row.get("repeat") == repeat]
            if rows:
                round_ndcg.append(statistics.mean(float(row["ndcg"]) for row in rows))
                round_latency.append(statistics.mean(float(row["elapsed_ms"]) for row in rows))

        def deviation(values: list[float]) -> float | None:
            return statistics.stdev(values) if len(values) > 1 else (0.0 if values else None)

        startup_by_repeat = {
            int(row["repeat"]): float(row["initialization_ms"])
            for row in records
            if row.get("initialization_ms") is not None
        }
        effective_arguments = next(
            (row["effective_arguments"] for row in records if row.get("effective_arguments")), []
        )
        return {
            "record_type": "optimizer_validation_summary",
            "configuration_id": configuration_id,
            "model_id": finalist["model_id"],
            "method": finalist["method"],
            "parameters": dict(finalist["parameters"]),
            "status": "ok" if len(successful) == repeats * 50 else "completed_with_errors",
            "repeats": len(round_ndcg),
            "completed": len(successful),
            "error_count": len(records) - len(successful),
            "ndcg_mean": statistics.mean(round_ndcg) if round_ndcg else None,
            "ndcg_sd": deviation(round_ndcg),
            "latency_ms_mean": statistics.mean(round_latency) if round_latency else None,
            "latency_ms_sd": deviation(round_latency),
            "top1_hits": sum(bool(row.get("top1_hit")) for row in successful),
            "initialization_ms_mean": statistics.mean(startup_by_repeat.values()) if startup_by_repeat else None,
            "effective_arguments": list(effective_arguments),
        }
