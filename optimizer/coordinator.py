from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .evaluator import BenchmarkEvaluator
from .pareto import ParetoArchive
from .persistence import RunStore
from .runner import OptimizationRunner
from .schedule import SearchBudget
from .search_space import SearchSpace


class MultiModelOptimizationRunner:
    """Search each model's independent space and checkpoint the combined run once."""

    def __init__(
        self,
        evaluator: BenchmarkEvaluator,
        spaces: Sequence[SearchSpace],
        store: RunStore,
        dataset: Mapping[str, Any],
        allocations: Mapping[str, int],
        seed: int | None = None,
    ) -> None:
        if not spaces:
            raise ValueError("at least one model search space is required")
        model_ids = [space.model_id for space in spaces]
        if len(set(model_ids)) != len(model_ids):
            raise ValueError("model search spaces must have unique model IDs")
        budget = SearchBudget(allocations)
        for space in spaces:
            if budget.total > space.cardinality:
                raise ValueError(
                    f"budget for {space.model_id} exceeds its discrete search space"
                )
        self._evaluator = evaluator
        self._spaces = list(spaces)
        self._store = store
        self._dataset = dataset
        self._allocations = dict(allocations)
        self._seed = seed

    async def run(self, finalize: bool = True) -> dict[str, Any]:
        snapshot = self._store.snapshot()
        if snapshot["status"] != "running":
            raise ValueError("optimization run must be in running state")
        for space in self._spaces:
            result = await OptimizationRunner(
                self._evaluator,
                space,
                self._store,
                self._dataset,
                self._allocations,
                seed=self._seed,
            ).run(finalize=False)
            if result["status"] == "failed":
                return self._result()
        if finalize:
            self._store.set_status("completed")
        return self._result()

    def _result(self) -> dict[str, Any]:
        snapshot = self._store.snapshot()
        summaries = [
            row for row in snapshot["evaluations"]
            if row.get("record_type") == "optimizer_configuration"
        ]
        archive = ParetoArchive()
        for row in summaries:
            if row.get("status") != "ok":
                continue
            if row.get("ndcg_mean") is None or row.get("latency_ms_mean") is None:
                continue
            archive.add(
                str(row["model_id"]),
                row["parameters"],
                float(row["ndcg_mean"]),
                float(row["latency_ms_mean"]),
                str(row["method"]),
            )
        return {
            "run_id": snapshot["run_id"],
            "status": snapshot["status"],
            "configurations_completed": len(summaries),
            "raw_evaluations": sum(
                row.get("record_type") == "optimizer_evaluation"
                for row in snapshot["evaluations"]
            ),
            "configurations": summaries,
            "pareto": archive.snapshot(),
        }
