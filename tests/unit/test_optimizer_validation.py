from math import isclose

import pytest

from optimizer.evaluator import BenchmarkEvaluator
from optimizer.persistence import RunStore
from optimizer.validation import FinalistValidator


class Controller:
    async def prepare(self, _model_id, parameters):
        return {"initialization_ms": 10.0, "effective_arguments": [str(parameters["--ctx-size"])]}


class Reranker:
    async def rerank(self, _model_id, _query, documents):
        return {
            "results": [
                {"index": index, "relevance_score": len(documents) - index}
                for index in range(len(documents))
            ]
        }


def graded_dataset():
    return {
        "grades_pending": False,
        "cases": [
            {
                "id": f"Q{index:03}",
                "query": f"question {index}",
                "response": {"results": [
                    {"content": "first", "relevance_grade": 2},
                    {"content": "second", "relevance_grade": 1},
                ]},
            }
            for index in range(50)
        ],
    }


@pytest.mark.asyncio
async def test_finalist_validation_runs_all_questions_three_times_and_resumes(tmp_path):
    dataset = graded_dataset()
    store = RunStore.create(tmp_path / "run.json", "run-validation", {})
    validator = FinalistValidator(BenchmarkEvaluator(Controller(), Reranker()), store, dataset)
    finalists = [{
        "configuration_id": "config-finalist",
        "model_id": "reranker-a",
        "parameters": {"--ctx-size": 4096},
        "method": "sobol",
    }]

    summaries = await validator.run(finalists)
    repeated = await validator.run(finalists)

    records = [row for row in store.snapshot()["evaluations"] if row.get("phase") == "validation"]
    assert len(records) == 150
    assert {row["repeat"] for row in records} == {1, 2, 3}
    assert len({row["question_id"] for row in records}) == 50
    assert summaries == repeated
    assert summaries[0]["ndcg_sd"] == 0
    assert isclose(summaries[0]["latency_ms_sd"], 0.0, abs_tol=0.01)


@pytest.mark.asyncio
async def test_finalist_validation_requires_the_full_graded_dataset(tmp_path):
    store = RunStore.create(tmp_path / "run.json", "run-short", {})
    validator = FinalistValidator(BenchmarkEvaluator(Controller(), Reranker()), store, graded_dataset())

    with pytest.raises(ValueError, match="49"):
        await validator.run([], expected_cases=49)
