import pytest

from optimizer.evaluator import BenchmarkEvaluator, TRIAGE_QUESTION_IDS


class FakeController:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []

    async def prepare(self, model_id, parameters):
        self.calls.append((model_id, parameters))
        if self.fail:
            raise RuntimeError("controller rejected configuration")
        return {"initialization_ms": 42.5, "effective_arguments": ["--ctx-size", "4096"]}


class FakeReranker:
    def __init__(self, fail_query=None, fail_first=False):
        self.calls = []
        self.fail_query = fail_query
        self.fail_first = fail_first

    async def rerank(self, model_id, query, documents):
        self.calls.append((model_id, query, documents))
        if self.fail_first and len(self.calls) == 1:
            raise RuntimeError("warmup failed")
        if query == self.fail_query:
            raise RuntimeError("inference failed")
        return {"results": [{"index": 1, "relevance_score": 0.9},
                            {"index": 0, "relevance_score": 0.2},
                            {"index": 2, "relevance_score": 0.1}]}


def make_dataset():
    return {"grades_pending": False, "cases": [{"id": question_id, "query": f"query for {question_id}",
                       "response": {"results": [
                           {"content": "first", "relevance_grade": 1},
                           {"content": "second", "relevance_grade": 2},
                           {"content": "third", "relevance_grade": 0},
                       ]}}
                      for question_id in TRIAGE_QUESTION_IDS]}


@pytest.mark.asyncio
async def test_evaluator_uses_fixed_triage_warms_once_and_checkpoints_each_raw_case():
    controller, reranker, persisted = FakeController(), FakeReranker(), []
    evaluator = BenchmarkEvaluator(controller, reranker)
    result = await evaluator.evaluate_configuration(
        "run-1", "reranker-a", {"--ctx-size": 4096}, "sobol", "config-1",
        make_dataset(), on_record=persisted.append,
    )
    assert result["status"] == "ok"
    assert result["completed"] == 5
    assert result["error_count"] == 0
    assert result["initialization_ms"] == 42.5
    assert result["effective_arguments"] == ["--ctx-size", "4096"]
    assert len(reranker.calls) == 6
    assert len(persisted) == 5
    assert all(record["raw_response"] is not None for record in persisted)
    assert persisted[0]["initialization_ms"] == 42.5
    assert persisted[0]["effective_arguments"] == ["--ctx-size", "4096"]
    assert persisted[0]["question_id"] == TRIAGE_QUESTION_IDS[0]


@pytest.mark.asyncio
async def test_evaluator_records_case_errors_and_does_not_hide_partial_failure():
    reranker = FakeReranker(fail_query="query for Q016")
    persisted = []
    result = await BenchmarkEvaluator(FakeController(), reranker).evaluate_configuration(
        "run-1", "reranker-a", {"--ctx-size": 4096}, "tpe", "config-2",
        make_dataset(), on_record=persisted.append,
    )
    assert result["status"] == "completed_with_errors"
    assert result["completed"] == 4
    assert result["error_count"] == 1
    assert persisted[-1]["status"] == "error"
    assert persisted[-1]["raw_response"] is None


@pytest.mark.asyncio
async def test_evaluator_records_controller_failure_as_configuration_error():
    persisted = []
    result = await BenchmarkEvaluator(FakeController(fail=True), FakeReranker()).evaluate_configuration(
        "run-1", "reranker-a", {"--ctx-size": 4096}, "mopso", "config-3",
        make_dataset(), on_record=persisted.append,
    )
    assert result["status"] == "error"
    assert result["error_count"] == 1
    assert len(persisted) == 1
    assert persisted[0]["question_id"] is None


@pytest.mark.asyncio
async def test_evaluator_excludes_failed_warmup_from_measured_case_records():
    persisted = []
    result = await BenchmarkEvaluator(FakeController(), FakeReranker(fail_first=True)).evaluate_configuration(
        "run-1", "reranker-a", {"--ctx-size": 4096}, "nsga2", "config-4",
        make_dataset(), on_record=persisted.append,
    )
    assert result["status"] == "error"
    assert result["completed"] == 0
    assert result["initialization_ms"] == 42.5
    assert len(persisted) == 1


def test_evaluator_rejects_incomplete_or_ambiguous_rerank_results():
    with pytest.raises(ValueError, match="duplicate"):
        BenchmarkEvaluator._ranked_grades(
            {"results": [{"index": 0, "relevance_score": 1.0},
                         {"index": 0, "relevance_score": 0.5}]}, [1, 2]
        )
    with pytest.raises(ValueError, match="every candidate"):
        BenchmarkEvaluator._ranked_grades({"results": []}, [1, 2])


def test_evaluator_requires_human_graded_dataset():
    with pytest.raises(ValueError, match="human-graded"):
        BenchmarkEvaluator._select_triage({"grades_pending": True, "cases": []})


@pytest.mark.asyncio
async def test_evaluator_skips_questions_already_checkpointed_during_resume():
    persisted = []
    reranker = FakeReranker()
    result = await BenchmarkEvaluator(FakeController(), reranker).evaluate_configuration(
        "run-1", "reranker-a", {"--ctx-size": 4096}, "sobol", "config-partial",
        make_dataset(), on_record=persisted.append,
        completed_question_ids={"Q157", "Q081"},
    )

    assert result["completed"] == 3
    assert len(persisted) == 3
    assert [row["question_id"] for row in persisted] == ["Q162", "Q109", "Q016"]
    assert len(reranker.calls) == 4  # One excluded warmup plus three measured questions.


@pytest.mark.asyncio
async def test_evaluator_validates_requested_questions_with_distinct_phase_ids():
    dataset = make_dataset()
    dataset["cases"].append({
        "id": "Q999",
        "query": "validation-only query",
        "response": {"results": [
            {"content": "first", "relevance_grade": 2},
            {"content": "second", "relevance_grade": 1},
            {"content": "third", "relevance_grade": 0},
        ]},
    })
    persisted = []

    result = await BenchmarkEvaluator(FakeController(), FakeReranker()).evaluate_configuration(
        "run-1", "reranker-a", {"--ctx-size": 4096}, "sobol", "config-5",
        dataset, on_record=persisted.append, repeat=2, question_ids=["Q999"], phase="validation",
    )

    assert result["completed"] == 1
    assert persisted[0]["phase"] == "validation"
    assert persisted[0]["evaluation_id"] == "config-5:validation:2:Q999"
