from pathlib import Path
import yaml


def test_ci_has_separate_blocking_validation_gates():
    ci = yaml.safe_load(Path(".gitlab-ci.yml").read_text())
    for job in (
        "Secret Scan",
        "Public Surface",
        "Static Checks",
    ):
        assert ci[job]["extends"] == ".validate"
    assert ci["Tests"]["trigger"]["strategy"] == "depend"


def test_delivery_follows_the_shared_model():
    ci = yaml.safe_load(Path(".gitlab-ci.yml").read_text())
    assert ci["stages"] == [
        "precheck", "validate", "package", "deploy_staging", "e2e_staging", "release", "deploy_production",
    ]
    assert set(ci["Build Release"]["needs"]) == {"Secret Scan", "Public Surface", "Static Checks", "Frontend Build", "Tests"}
    assert ci["Release Tag"]["needs"] == ["E2E Staging"]
    production = {x if isinstance(x, str) else x["job"] for x in ci["Deploy Production"]["needs"]}
    assert production == {"Build Release", "E2E Staging", "Release Tag", "Publish GitHub"}
    assert ci["Publish GitHub"]["script"] == ["tools/ci/publish-github.sh"]
    for job in ("Build Release", ".delivery"):
        assert "$CI_COMMIT_BRANCH == $CI_DEFAULT_BRANCH" in str(ci[job]["rules"])


def test_image_is_built_once_and_hosts_only_pull_it():
    deploy = Path("scripts/deploy-prod.sh").read_text()
    compose = Path("deploy/prod/compose.yml").read_text()
    dockerfile = Path("Dockerfile").read_text()
    assert "--build" not in deploy.replace("--no-build", "")
    assert "build:" not in compose and "${RAG_IMAGE:?" in compose
    assert "ARG RAG_BUILD_VERSION=dev" in dockerfile and "ARG RAG_BUILD_COMMIT=" in dockerfile
    assert 'missing $RUNTIME_ENV' in deploy


def test_mcp_get_document_offloads_extraction_from_event_loop():
    source = Path("app/mcp_server.py").read_text()
    assert "text = await asyncio.to_thread(_load_text)" in source


def test_ingest_start_rejects_ready_documents_and_e2e_defaults_are_local():
    api = Path("app/api.py").read_text()
    e2e = Path("scripts/e2e_check.py").read_text()
    assert "WHERE d.id = ANY(%s::uuid[]) AND d.status='staged'" in api
    assert 'http://localhost:8000' in e2e
    assert 'http://localhost:1234' in e2e


def test_reindex_blocks_active_documents_and_graph_enrichment_is_fail_open():
    api = Path("app/api.py").read_text()
    ingest = Path("app/ingest.py").read_text()
    assert 'SELECT id FROM documents WHERE collection_id=%s AND status IN {ACTIVE_STATUSES} FOR UPDATE' in api
    assert 'coleção possui documento em processamento; reindexe após a ingestão terminar' in api
    assert 'graph enrichment failed; background worker will retry' in ingest
    assert 'except Exception:' in ingest[ingest.index('await rebuild_document_mentions(doc_id)')-120:ingest.index('await rebuild_document_mentions(doc_id)')+220]


def test_ingest_and_search_gpu_work_use_single_runtime_fifo():
    ingest = Path("app/ingest.py").read_text()
    search = Path("app/search.py").read_text()
    rerank_runtime = Path("app/rerank_runtime.py").read_text()
    assert 'runtime_scheduler.run(\n                f"ingest-embed:{doc_id}"' in ingest
    assert 'requirements.append(ModelRequirement(reranker_model, context_length))' in ingest
    assert 'runtime_scheduler.run(\n            "search", client, requirements, execute_search_pipeline' in search
    assert 'runtime_scheduler.run(\n            "rerank"' in rerank_runtime


def test_integration_ci_reports_passed_diagnostics_for_explain_measurements():
    config = Path("tools/ci/test-config.mjs").read_text()
    assert '"-rP"' in config and "tests/integration/test_*.py" in config
