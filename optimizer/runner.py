from __future__ import annotations

import statistics
from collections.abc import Mapping
from typing import Any

from .evaluator import BenchmarkEvaluator
from .mopso import DiscreteMOPSO, SearchSpaceExhausted as MOPSOExhausted
from .optuna_sampler import OptunaSampler, SearchSpaceExhausted as OptunaExhausted
from .pareto import ParetoArchive
from .persistence import RunStore
from .schedule import SearchBudget, SearchComplete
from .search_space import SearchSpace
from .sobol import SearchSpaceExhausted as SobolExhausted, SobolSampler


class OptimizationRunner:
    """Run one model's shared four-method search and persist every scored case."""

    def __init__(
        self,
        evaluator: BenchmarkEvaluator,
        space: SearchSpace,
        store: RunStore,
        dataset: Mapping[str, Any],
        allocations: Mapping[str, int],
        seed: int | None = None,
    ) -> None:
        self._evaluator = evaluator
        self._space = space
        self._store = store
        self._dataset = dataset
        self._budget = SearchBudget(allocations)
        self._sobol = SobolSampler(space, seed=seed)
        self._mopso = DiscreteMOPSO(space, seed=seed)
        self._tpe = OptunaSampler(space, "tpe", seed=seed)
        self._nsga2 = OptunaSampler(space, "nsga2", seed=seed)
        self._archive = ParetoArchive()

    async def run(self, finalize: bool = True) -> dict[str, Any]:
        snapshot = self._store.snapshot()
        if snapshot["status"] != "running":
            raise ValueError("optimization run must be in running state")
        evaluations = [
            row for row in snapshot["evaluations"]
            if row.get("model_id") == self._space.model_id
        ]
        summaries = self._configuration_summaries(evaluations)
        seen: set[str] = set()
        self._restore_progress(evaluations, seen)
        for summary in summaries:
            self._add_to_archive(summary)
        self._mopso.seed_history(summaries)

        try:
            for config_id, rows in self._incomplete_configurations(evaluations, summaries).items():
                first = rows[0]
                if any(row.get("question_id") is None for row in rows):
                    result = self._summarize(
                        first["run_id"], first["model_id"], first["parameters"],
                        first["method"], config_id, None, [], rows,
                    )
                    self._store.add_evaluation(result)
                    summaries.append(result)
                    self._add_to_archive(result)
                    self._mopso.seed_history([result])
                    continue
                await self._evaluate_one(
                    first["run_id"], first["method"], first["parameters"], config_id,
                    rows, None, summaries,
                )

            while True:
                method = self._budget.next_method()
                parameters, config_id, particle_id = self._propose(method, summaries, seen)
                await self._evaluate_one(
                    snapshot["run_id"], method, parameters, config_id, [], particle_id, summaries,
                )
        except SearchComplete:
            if finalize:
                self._store.set_status("completed")
        except (SobolExhausted, OptunaExhausted, MOPSOExhausted) as exc:
            self._store.set_status("failed", f"search space exhausted: {exc}")
        except Exception as exc:
            self._store.set_status("failed", f"{type(exc).__name__}: {exc}")
            raise
        return self._result()

    async def _evaluate_one(
        self,
        run_id: str,
        method: str,
        parameters: Mapping[str, int],
        config_id: str,
        existing_rows: list[dict[str, Any]],
        particle_id: int | None,
        summaries: list[dict[str, Any]],
    ) -> None:
        completed_ids = [
            str(row["question_id"])
            for row in existing_rows
            if row.get("question_id") is not None
        ]
        result = await self._evaluator.evaluate_configuration(
            run_id=run_id,
            model_id=self._space.model_id,
            parameters=parameters,
            method=method,
            configuration_id=config_id,
            dataset=self._dataset,
            on_record=self._store.add_evaluation,
            completed_question_ids=completed_ids,
        )
        records = [
            row for row in self._store.snapshot()["evaluations"]
            if row.get("record_type") == "optimizer_evaluation"
            and row.get("configuration_id") == config_id
        ]
        summary = self._summarize(
            run_id, self._space.model_id, parameters, method, config_id,
            result.get("initialization_ms"), result.get("effective_arguments", []), records,
        )
        self._store.add_evaluation(summary)
        summaries.append(summary)
        self._add_to_archive(summary)
        self._mopso.seed_history([summary])
        if particle_id is not None:
            self._mopso.observe(
                particle_id, summary.get("ndcg_mean"), summary.get("latency_ms_mean"),
            )

    def _restore_progress(self, evaluations: list[dict[str, Any]], seen: set[str]) -> None:
        ordered_configs: list[tuple[str, str]] = []
        for row in evaluations:
            if row.get("record_type") not in {"optimizer_evaluation", "optimizer_configuration"}:
                continue
            config_id = row.get("configuration_id")
            method = row.get("method")
            if isinstance(config_id, str) and isinstance(method, str) and config_id not in seen:
                seen.add(config_id)
                ordered_configs.append((config_id, method))
        for _, recorded_method in ordered_configs:
            scheduled_method = self._budget.next_method()
            if scheduled_method != recorded_method:
                raise ValueError(
                    "persisted method order does not match this run's method budget"
                )

    def _propose(
        self,
        method: str,
        history: list[dict[str, Any]],
        seen: set[str],
    ) -> tuple[dict[str, int], str, int | None]:
        if method == "sobol":
            proposal = self._sobol.sample(1, seen)[0]
            return proposal.parameters, proposal.configuration_id, None
        if method == "mopso":
            proposal = self._mopso.propose(seen)
            return proposal.parameters, proposal.configuration_id, proposal.particle_id
        sampler = self._tpe if method == "tpe" else self._nsga2
        normalized_history = [
            {**item, "ndcg": item.get("ndcg_mean"), "latency_ms": item.get("latency_ms_mean")}
            for item in history
        ]
        proposal = sampler.sample(1, normalized_history, seen)[0]
        return proposal.parameters, proposal.configuration_id, None

    def _add_to_archive(self, summary: Mapping[str, Any]) -> None:
        ndcg = summary.get("ndcg_mean")
        latency = summary.get("latency_ms_mean")
        if summary.get("status") != "ok" or ndcg is None or latency is None:
            return
        self._archive.add(
            self._space.model_id,
            summary["parameters"],
            float(ndcg),
            float(latency),
            str(summary["method"]),
        )

    @staticmethod
    def _summarize(
        run_id: str,
        model_id: str,
        parameters: Mapping[str, int],
        method: str,
        config_id: str,
        startup_ms: float | None,
        arguments: list[str],
        records: list[dict[str, Any]],
    ) -> dict[str, Any]:
        successful = [row for row in records if row.get("status") == "ok"]
        errors = len(records) - len(successful)
        status = "error" if not successful else ("completed_with_errors" if errors else "ok")

        def average(key: str) -> float | None:
            if not successful:
                return None
            return statistics.mean(float(row[key]) for row in successful)
        return {
            "schema_version": 1,
            "record_type": "optimizer_configuration",
            "evaluation_id": f"configuration:{config_id}",
            "run_id": run_id,
            "configuration_id": config_id,
            "method": method,
            "model_id": model_id,
            "parameters": dict(parameters),
            "status": status,
            "completed": len(successful),
            "error_count": errors,
            "ndcg_mean": average("ndcg"),
            "latency_ms_mean": average("elapsed_ms"),
            "top1_hits": sum(bool(row.get("top1_hit")) for row in successful),
            "baseline_ndcg_mean": average("baseline_ndcg"),
            "initialization_ms": startup_ms,
            "effective_arguments": list(arguments),
        }

    @staticmethod
    def _configuration_summaries(evaluations: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [row for row in evaluations if row.get("record_type") == "optimizer_configuration"]

    @staticmethod
    def _incomplete_configurations(
        evaluations: list[dict[str, Any]],
        summaries: list[dict[str, Any]],
    ) -> dict[str, list[dict[str, Any]]]:
        complete = {str(row["configuration_id"]) for row in summaries}
        pending: dict[str, list[dict[str, Any]]] = {}
        for row in evaluations:
            if row.get("record_type") != "optimizer_evaluation":
                continue
            config_id = str(row.get("configuration_id") or "")
            if config_id and config_id not in complete:
                pending.setdefault(config_id, []).append(row)
        return pending

    def _result(self) -> dict[str, Any]:
        saved = self._store.snapshot()
        evaluations = [
            row for row in saved["evaluations"]
            if row.get("model_id") == self._space.model_id
        ]
        summaries = self._configuration_summaries(evaluations)
        raw_count = sum(row.get("record_type") == "optimizer_evaluation" for row in evaluations)
        return {
            "run_id": saved["run_id"],
            "status": saved["status"],
            "configurations_completed": len(summaries),
            "raw_evaluations": raw_count,
            "configurations": summaries,
            "pareto": self._archive.snapshot(),
            "budget": self._budget.snapshot(),
        }
