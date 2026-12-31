import pytest

from optimizer.coordinator import MultiModelOptimizationRunner
from optimizer.evaluator import BenchmarkEvaluator, TRIAGE_QUESTION_IDS
from optimizer.persistence import RunStore
from optimizer.search_space import SearchSpace


class FakeController:
    async def prepare(self, model_id, parameters):
        return {"initialization_ms": 1.0, "effective_arguments": ["--ctx-size", str(parameters["--ctx-size"])]}


class FakeReranker:
    async def rerank(self, model_id, query, documents):
        return {"results": [{"index": index, "relevance_score": 1.0 - index / 10}
                            for index in range(len(documents))]}


def dataset():
    return {"grades_pending": False, "cases": [
        {"id": qid, "query": qid, "response": {"results": [
            {"content": "A", "relevance_grade": 2},
            {"content": "B", "relevance_grade": 1},
        ]}}
        for qid in TRIAGE_QUESTION_IDS
    ]}


@pytest.mark.asyncio
async def test_coordinator_searches_each_model_in_one_recoverable_run_file(tmp_path):
    store = RunStore.create(tmp_path / "multi.json", "run-multi", {
        "models": ["reranker-a", "llm-b"],
        "allocations": {"sobol": 1, "tpe": 0, "mopso": 0, "nsga2": 0},
    })
    spaces = [
        SearchSpace("reranker-a", {"--ctx-size": [2048, 4096]}),
        SearchSpace("llm-b", {"--ctx-size": [4096, 8192]}),
    ]

    result = await MultiModelOptimizationRunner(
        BenchmarkEvaluator(FakeController(), FakeReranker()),
        spaces,
        store,
        dataset(),
        {"sobol": 1, "tpe": 0, "mopso": 0, "nsga2": 0},
        seed=9,
    ).run()

    assert result["status"] == "completed"
    assert {item["model_id"] for item in result["configurations"]} == {"reranker-a", "llm-b"}
    assert set(result["pareto"]) == {"reranker-a", "llm-b"}
    saved = RunStore.open(tmp_path / "multi.json").snapshot()
    assert saved["status"] == "completed"
    assert len(saved["evaluations"]) == 12


@pytest.mark.asyncio
async def test_coordinator_can_leave_run_open_for_finalist_validation(tmp_path):
    store = RunStore.create(tmp_path / "validation.json", "run-validation", {})
    runner = MultiModelOptimizationRunner(
        BenchmarkEvaluator(FakeController(), FakeReranker()),
        [SearchSpace("reranker-a", {"--ctx-size": [2048]})],
        store,
        dataset(),
        {"sobol": 1, "tpe": 0, "mopso": 0, "nsga2": 0},
        seed=1,
    )

    result = await runner.run(finalize=False)

    assert result["status"] == "running"
    assert RunStore.open(tmp_path / "validation.json").snapshot()["status"] == "running"
