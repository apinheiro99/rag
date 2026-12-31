import json

import pytest

from optimizer.persistence import RunStore


def test_run_store_saves_raw_evaluations_in_one_recoverable_json_file(tmp_path):
    path = tmp_path / "run.json"
    store = RunStore.create(path, "run-1", {"model_id": "reranker-a", "parameters": {"--ctx-size": 4096}})
    assert store.add_evaluation({"evaluation_id": "e-1", "question_id": "q-1", "raw_response": {"results": [1, 2]}})

    restored = RunStore.open(path)
    record = json.loads(path.read_text())
    assert restored.snapshot()["evaluations"][0]["raw_response"] == {"results": [1, 2]}
    assert record["configuration"]["parameters"]["--ctx-size"] == 4096
    assert not list(tmp_path.glob("*.tmp"))


def test_duplicate_identical_evaluation_is_idempotent(tmp_path):
    store = RunStore.create(tmp_path / "run.json", "run-1", {"model_id": "a"})
    item = {"evaluation_id": "e-1", "question_id": "q-1", "status": "ok"}
    assert store.add_evaluation(item)
    assert not store.add_evaluation(item)
    assert len(store.snapshot()["evaluations"]) == 1


def test_duplicate_evaluation_id_with_different_raw_data_is_rejected(tmp_path):
    store = RunStore.create(tmp_path / "run.json", "run-1", {"model_id": "a"})
    store.add_evaluation({"evaluation_id": "e-1", "raw_response": "first"})
    with pytest.raises(ValueError, match="different data"):
        store.add_evaluation({"evaluation_id": "e-1", "raw_response": "second"})


def test_store_rejects_invalid_run_status_transition(tmp_path):
    store = RunStore.create(tmp_path / "run.json", "run-1", {"model_id": "a"})
    store.set_status("completed")
    with pytest.raises(ValueError, match="terminal"):
        store.set_status("running")


def test_open_rejects_malformed_run_file(tmp_path):
    path = tmp_path / "run.json"
    path.write_text("{broken")
    with pytest.raises(ValueError, match="invalid run file"):
        RunStore.open(path)


def test_open_rejects_evaluation_without_string_identifier(tmp_path):
    path = tmp_path / "run.json"
    path.write_text(json.dumps({
        "schema_version": 1,
        "run_id": "run-1",
        "status": "running",
        "configuration": {},
        "evaluations": [{"raw_response": "saved"}],
    }))
    with pytest.raises(ValueError, match="invalid run file"):
        RunStore.open(path)


def test_run_store_adds_report_batch_idempotently_with_one_checkpoint(tmp_path, monkeypatch):
    store = RunStore.create(tmp_path / "run.json", "run-batch", {})
    first = {"evaluation_id": "eval-1", "value": 1}
    second = {"evaluation_id": "eval-2", "value": 2}
    calls = 0
    original = store._checkpoint

    def checkpoint():
        nonlocal calls
        calls += 1
        original()

    monkeypatch.setattr(store, "_checkpoint", checkpoint)
    accepted, duplicates = store.add_evaluations([first, second, first])

    assert (accepted, duplicates) == (2, 1)
    assert calls == 1
    assert [row["evaluation_id"] for row in store.snapshot()["evaluations"]] == ["eval-1", "eval-2"]


def test_run_store_batch_rejects_conflicts_without_partial_mutation(tmp_path):
    store = RunStore.create(tmp_path / "run.json", "run-batch", {})
    store.add_evaluation({"evaluation_id": "eval-1", "value": 1})
    before = store.snapshot()

    with pytest.raises(ValueError, match="different data"):
        store.add_evaluations([
            {"evaluation_id": "eval-2", "value": 2},
            {"evaluation_id": "eval-1", "value": 3},
        ])

    assert store.snapshot() == before
