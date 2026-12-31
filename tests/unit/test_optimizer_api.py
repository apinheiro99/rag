import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from optimizer.api import ManualHandoffService, create_optimizer_router


def make_dataset(path):
    data = {
        "name": "graded benchmark",
        "source_file": "benchmark.json",
        "grades_pending": False,
        "top_k": 10,
        "cases": [
            {"id": f"Q{index:03}", "query": f"query {index}", "response": {"results": []}}
            for index in range(1, 51)
        ],
    }
    path.write_text(json.dumps(data))
    return data


def make_service(tmp_path):
    dataset_path = tmp_path / "benchmark.json"
    dataset = make_dataset(dataset_path)
    service = ManualHandoffService(dataset_path, tmp_path / "runs")
    return service, dataset


def test_dataset_status_exposes_metadata_without_returning_document_candidates(tmp_path):
    service, _ = make_service(tmp_path)

    status = service.dataset_status()

    assert status["cases"] == 50
    assert status["graded"] is True
    assert "source_file" in status
    assert "response" not in status


def test_create_run_returns_copyable_and_downloadable_manual_handoff_json(tmp_path):
    service, dataset = make_service(tmp_path)

    handoff = service.create_run({
        "model_ids": ["model-a"],
        "model_modes": {"model-a": "reranker"},
        "allocations": {"sobol": 2, "tpe": 1, "mopso": 1, "nsga2": 1},
        "seed": 17,
    })

    assert handoff["record_type"] == "optimizer_manual_handoff"
    assert handoff["dataset"]["cases"] == len(dataset["cases"])
    assert handoff["model_modes"] == {"model-a": "reranker"}
    assert handoff["run_id"]
    saved = service.get_run(handoff["run_id"])
    assert saved["configuration"]["model_ids"] == ["model-a"]


def test_import_report_is_idempotent_and_accepts_only_run_models(tmp_path):
    service, _ = make_service(tmp_path)
    handoff = service.create_run({
        "model_ids": ["model-a"],
        "model_modes": {"model-a": "reranker"},
        "allocations": {"sobol": 1, "tpe": 0, "mopso": 0, "nsga2": 0},
        "seed": 1,
    })
    configuration_id = "config-1"
    record = {
        "schema_version": 1,
        "record_type": "optimizer_evaluation",
        "phase": "search",
        "evaluation_id": f"{configuration_id}:1:Q001",
        "run_id": handoff["run_id"],
        "configuration_id": configuration_id,
        "method": "sobol",
        "model_id": "model-a",
        "parameters": {"--ctx-size": 4096},
        "repeat": 1,
        "question_id": "Q001",
        "raw_response": {"results": [{"index": 0, "relevance_score": 1.0}]},
        "status": "ok",
        "ndcg": 1.0,
        "baseline_ndcg": 1.0,
        "top1_hit": True,
        "elapsed_ms": 100.0,
    }
    report = {
        "schema_version": 1,
        "record_type": "optimizer_manual_report",
        "run_id": handoff["run_id"],
        "dataset_sha256": handoff["dataset"]["sha256"],
        "evaluations": [record, record],
    }

    result = service.import_report(handoff["run_id"], report)

    assert result["accepted"] == 1
    assert result["duplicates"] == 1
    assert len(service.get_run(handoff["run_id"])["evaluations"]) == 1
    bad_report = {**report, "evaluations": [{**record, "model_id": "other-model"}]}
    with pytest.raises(ValueError, match="model"):
        service.import_report(handoff["run_id"], bad_report)
    with pytest.raises(ValueError, match="fingerprint"):
        service.import_report(handoff["run_id"], {**report, "dataset_sha256": "different"})


def test_import_report_rejects_wrong_run_or_ungraded_dataset(tmp_path):
    service, _ = make_service(tmp_path)
    handoff = service.create_run({
        "model_ids": ["model-a"],
        "model_modes": {"model-a": "reranker"},
        "allocations": {"sobol": 1, "tpe": 0, "mopso": 0, "nsga2": 0},
        "seed": 1,
    })
    report = {
        "schema_version": 1,
        "record_type": "optimizer_manual_report",
        "run_id": "wrong",
        "dataset_sha256": handoff["dataset"]["sha256"],
        "evaluations": [],
    }
    with pytest.raises(ValueError, match="run_id"):
        service.import_report(handoff["run_id"], report)


def test_runner_bundle_contains_the_run_snapshot_dataset_and_local_runner(tmp_path):
    service, dataset = make_service(tmp_path)
    handoff = service.create_run({
        "model_ids": ["model-a"],
        "model_modes": {"model-a": "reranker"},
        "allocations": {"sobol": 1, "tpe": 0, "mopso": 0, "nsga2": 0},
        "seed": 1,
    })

    bundle = service.build_runner_bundle(handoff["run_id"])

    import io
    import subprocess
    import sys
    import zipfile

    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        names = set(archive.namelist())
        assert {"handoff.json", "benchmark.json", "README.txt", "requirements.txt"} <= names
        assert "scripts/rag_optimizer_runner.py" in names
        saved_handoff = json.loads(archive.read("handoff.json"))
        saved_dataset = json.loads(archive.read("benchmark.json"))
    assert saved_handoff["run_id"] == handoff["run_id"]
    assert saved_handoff["model_modes"] == {"model-a": "reranker"}
    assert saved_dataset == dataset
    extracted = tmp_path / "package"
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        archive.extractall(extracted)
    help_result = subprocess.run(
        [sys.executable, str(extracted / "scripts" / "rag_optimizer_runner.py"), "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert help_result.returncode == 0
    assert "locally" in help_result.stdout


def test_runner_download_route_returns_a_zip_attachment(tmp_path):
    service, _ = make_service(tmp_path)
    handoff = service.create_run({
        "model_ids": ["model-a"],
        "model_modes": {"model-a": "reranker"},
        "allocations": {"sobol": 1, "tpe": 0, "mopso": 0, "nsga2": 0},
        "seed": 1,
    })
    app = FastAPI()
    app.include_router(create_optimizer_router(service))

    response = TestClient(app).get(f"/api/v1/optimizer/runs/{handoff['run_id']}/runner")

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"
    assert f"rag-optimizer-runner-{handoff['run_id']}.zip" in response.headers["content-disposition"]


def test_application_imports_optimizer_routes_with_quoted_data_paths():
    import os
    import subprocess
    import sys
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "-c", "import app.main"],
        cwd=project_root,
        env={**os.environ, "POSTGRES_PASSWORD": "unit-test-only"},
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
