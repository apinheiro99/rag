import json

import pytest

from optimizer.evaluator import BenchmarkEvaluator, TRIAGE_QUESTION_IDS
from optimizer.persistence import RunStore
from optimizer.pareto import configuration_key
from optimizer.runner import OptimizationRunner
from optimizer.search_space import SearchSpace


class FakeController:
    async def prepare(self, model_id, parameters):
        return {"initialization_ms": 10.0, "effective_arguments": ["--ctx-size", str(parameters["--ctx-size"])]}


class FakeReranker:
    async def rerank(self, model_id, query, documents):
        return {"results": [{"index": index, "relevance_score": float(len(documents) - index)}
                            for index in range(len(documents))]}


def make_dataset():
    return {"grades_pending": False, "cases": [
        {"id": question_id, "query": f"query {question_id}", "response": {"results": [
            {"content": "A", "relevance_grade": 2},
            {"content": "B", "relevance_grade": 1},
            {"content": "C", "relevance_grade": 0},
        ]}}
        for question_id in TRIAGE_QUESTION_IDS
    ]}


@pytest.mark.asyncio
async def test_runner_executes_shared_method_budget_and_persists_raw_cases(tmp_path):
    store = RunStore.create(tmp_path / "run.json", "run-1", {"seed": 7})
    runner = OptimizationRunner(
        BenchmarkEvaluator(FakeController(), FakeReranker()),
        SearchSpace("model-a", {"--ctx-size": [2048, 4096, 8192], "--batch-size": [64, 128, 256]}),
        store,
        make_dataset(),
        {"sobol": 1, "tpe": 1, "mopso": 1, "nsga2": 1},
        seed=11,
    )

    result = await runner.run()

    assert result["status"] == "completed"
    assert result["configurations_completed"] == 4
    assert result["raw_evaluations"] == 20
    assert len({item["configuration_id"] for item in result["configurations"]}) == 4
    assert {item["method"] for item in result["configurations"]} == {"sobol", "tpe", "mopso", "nsga2"}
    assert all(item["ndcg_mean"] == 1.0 for item in result["configurations"])
    assert len(result["pareto"]["model-a"]) >= 1
    saved = RunStore.open(tmp_path / "run.json").snapshot()
    assert len(saved["evaluations"]) == 24
    assert saved["status"] == "completed"


@pytest.mark.asyncio
async def test_runner_marks_configuration_seen_and_does_not_repeat_on_resume(tmp_path):
    path = tmp_path / "run.json"
    store = RunStore.create(path, "run-2", {"seed": 5})
    runner = OptimizationRunner(
        BenchmarkEvaluator(FakeController(), FakeReranker()),
        SearchSpace("model-a", {"--ctx-size": [2048, 4096], "--batch-size": [64, 128]}),
        store,
        make_dataset(),
        {"sobol": 1, "tpe": 0, "mopso": 0, "nsga2": 0},
        seed=5,
    )
    await runner.run()
    completed_data = json.loads(path.read_text())
    original_ids = [row["evaluation_id"] for row in completed_data["evaluations"]]
    completed_data["status"] = "running"  # Simulate a crash before the final status checkpoint.
    path.write_text(json.dumps(completed_data))

    reopened = RunStore.open(path)
    resumed = OptimizationRunner(
        BenchmarkEvaluator(FakeController(), FakeReranker()),
        SearchSpace("model-a", {"--ctx-size": [2048, 4096], "--batch-size": [64, 128]}),
        reopened,
        make_dataset(),
        {"sobol": 1, "tpe": 0, "mopso": 0, "nsga2": 0},
        seed=5,
    )
    result = await resumed.run()

    assert result["configurations_completed"] == 1
    assert len(RunStore.open(path).snapshot()["evaluations"]) == len(original_ids)



@pytest.mark.asyncio
async def test_runner_resumes_partial_configuration_without_duplicate_questions(tmp_path):
    path = tmp_path / "partial.json"
    store = RunStore.create(path, "run-partial", {"seed": 21})
    parameters = {"--ctx-size": 4096, "--batch-size": 128}
    config_id = configuration_key("model-a", parameters)
    for question_id in TRIAGE_QUESTION_IDS[:2]:
        store.add_evaluation({
            "schema_version": 1,
            "record_type": "optimizer_evaluation",
            "evaluation_id": f"{config_id}:1:{question_id}",
            "run_id": "run-partial",
            "configuration_id": config_id,
            "method": "sobol",
            "model_id": "model-a",
            "parameters": parameters,
            "repeat": 1,
            "question_id": question_id,
            "status": "ok",
            "ndcg": 0.5,
            "baseline_ndcg": 0.5,
            "top1_hit": False,
            "elapsed_ms": 11.0,
        })

    result = await OptimizationRunner(
        BenchmarkEvaluator(FakeController(), FakeReranker()),
        SearchSpace("model-a", {"--ctx-size": [2048, 4096], "--batch-size": [64, 128]}),
        store,
        make_dataset(),
        {"sobol": 1, "tpe": 0, "mopso": 0, "nsga2": 0},
        seed=21,
    ).run()

    rows = [row for row in RunStore.open(path).snapshot()["evaluations"]
            if row.get("record_type") == "optimizer_evaluation"]
    assert result["configurations_completed"] == 1
    assert len(rows) == 5
    assert {row["question_id"] for row in rows} == set(TRIAGE_QUESTION_IDS)
    assert result["configurations"][0]["completed"] == 5
