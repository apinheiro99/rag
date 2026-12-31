from __future__ import annotations
import hashlib, io, json, uuid, zipfile
from pathlib import Path
from typing import Any, Literal
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field
from .persistence import RunStore
from .schedule import SearchBudget

class StartManualRun(BaseModel):
    model_ids: list[str] = Field(min_length=1, max_length=32)
    model_modes: dict[str, Literal["reranker", "llm"]]
    allocations: dict[str, int]
    seed: int | None = None

class ManualHandoffService:
    def __init__(self, dataset_path: Path, run_directory: Path):
        self.dataset_path, self.run_directory = Path(dataset_path), Path(run_directory)
        self.bundle_root = Path(__file__).resolve().parent.parent

    def _dataset(self):
        data = json.loads(self.dataset_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("grades_pending") is not False or not isinstance(data.get("cases"), list):
            raise ValueError("benchmark dataset must be human graded")
        return data

    def dataset_status(self):
        data = self._dataset()
        return {"name": data.get("name"), "source_file": data.get("source_file") or self.dataset_path.name,
                "cases": len(data["cases"]), "top_k": data.get("top_k"), "graded": True,
                "relevance_scale": data.get("grades", {}).get("scale", {})}

    def create_run(self, request: dict[str, Any]):
        data = self._dataset()
        models = request.get("model_ids")
        if not isinstance(models, list) or not models or any(not isinstance(x, str) or not x.strip() for x in models):
            raise ValueError("model_ids must be unique non-empty strings")
        if len(models) != len(set(models)):
            raise ValueError("model_ids must be unique non-empty strings")
        model_modes = request.get("model_modes")
        if not isinstance(model_modes, dict) or set(model_modes) != set(models):
            raise ValueError("model_modes must define one mode for each selected model")
        if any(mode not in {"reranker", "llm"} for mode in model_modes.values()):
            raise ValueError("model modes must be reranker or llm")
        budget = SearchBudget(request.get("allocations"))
        seed = request.get("seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError("seed must be an integer or null")
        run_id = str(uuid.uuid4())
        digest = hashlib.sha256(self.dataset_path.read_bytes()).hexdigest()
        config = {"mode": "manual_handoff", "model_ids": models, "model_modes": model_modes,
                  "allocations": budget.allocations,
                  "seed": seed, "dataset_sha256": digest}
        RunStore.create(self._run_path(run_id), run_id, config)
        return {"schema_version": 1, "record_type": "optimizer_manual_handoff", "run_id": run_id,
                "dataset": {"name": data.get("name"), "source_file": data.get("source_file") or self.dataset_path.name,
                            "cases": len(data["cases"]), "sha256": digest},
                "model_ids": models, "model_modes": model_modes,
                "allocations": budget.allocations, "seed": seed,
                "report_contract": "optimizer_manual_report"}

    def get_run(self, run_id: str):
        return RunStore.open(self._run_path(self._uuid(run_id))).snapshot()

    def build_runner_bundle(self, run_id: str) -> bytes:
        run = self.get_run(run_id)
        configuration = run["configuration"]
        data = self._dataset()
        digest = hashlib.sha256(self.dataset_path.read_bytes()).hexdigest()
        if digest != configuration["dataset_sha256"]:
            raise ValueError("benchmark dataset changed after this run was configured")
        handoff = {
            "schema_version": 1,
            "record_type": "optimizer_manual_handoff",
            "run_id": run["run_id"],
            "model_ids": configuration["model_ids"],
            "model_modes": configuration["model_modes"],
            "allocations": configuration["allocations"],
            "seed": configuration.get("seed"),
            "dataset": {
                "name": data.get("name"),
                "source_file": data.get("source_file") or self.dataset_path.name,
                "cases": len(data["cases"]),
                "sha256": configuration["dataset_sha256"],
            },
            "report_contract": "optimizer_manual_report",
        }
        contents = io.BytesIO()
        with zipfile.ZipFile(contents, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("handoff.json", json.dumps(handoff, ensure_ascii=False, indent=2) + "\n")
            archive.writestr("benchmark.json", self.dataset_path.read_bytes())
            archive.writestr(
                "README.txt",
                "RAG Optimizer local runner\n\n"
                "1. Extract this package on the computer that will run llama-server.\n"
                "2. Install the listed Python requirements in that computer's Python installation.\n"
                "3. Run: python scripts/rag_optimizer_runner.py\n"
                "4. On first run, enter the llama-server executable, selected GGUF paths, and allowed values for flags discovered from that build.\n"
                "5. The runner screens on five questions, then validates every Pareto finalist on all 50 questions three times.\n"
                "6. The runner uses a dedicated local port and starts/stops only the llama-server child process it created.\n"
                "7. Import optimizer-report.json in the RAG Optimizer Results section.\n\n"
                "The package contains the selected graded benchmark. Keep the extracted files and report private.\n",
            )
            archive.write(self.bundle_root / "requirements-optimizer-runner.txt", "requirements.txt")
            source_files = [
                "scripts/rag_optimizer_runner.py", "app/rerank.py", "app/rerank_endpoint.py",
                "optimizer/coordinator.py", "optimizer/evaluator.py", "optimizer/local_runtime.py",
                "optimizer/metrics.py", "optimizer/mopso.py", "optimizer/optuna_sampler.py",
                "optimizer/pareto.py", "optimizer/persistence.py", "optimizer/reranker.py",
                "optimizer/runner.py", "optimizer/schedule.py", "optimizer/search_space.py",
                "optimizer/sobol.py", "optimizer/validation.py",
            ]
            for relative_path in source_files:
                source = self.bundle_root / relative_path
                if source.is_file():
                    archive.write(source, relative_path)
        return contents.getvalue()

    def import_report(self, run_id: str, report: dict[str, Any]):
        run_id = self._uuid(run_id)
        if report.get("record_type") != "optimizer_manual_report" or report.get("run_id") != run_id:
            raise ValueError("report type/run_id mismatch")
        rows = report.get("evaluations")
        if not isinstance(rows, list) or len(rows) > 50000:
            raise ValueError("evaluations must contain at most 50000 records")
        store = RunStore.open(self._run_path(run_id))
        snap = store.snapshot()
        if snap["status"] != "running":
            raise ValueError("run is not accepting records")
        if report.get("dataset_sha256") != snap["configuration"].get("dataset_sha256"):
            raise ValueError("report dataset fingerprint does not match this run")
        allowed = set(snap["configuration"]["model_ids"])
        questions = {str(c.get("id")) for c in self._dataset()["cases"]}
        for row in rows:
            if not isinstance(row, dict) or row.get("record_type") != "optimizer_evaluation" or row.get("run_id") != run_id:
                raise ValueError("invalid evaluation record")
            if row.get("phase") not in {"search", "validation"} or row.get("status") not in {"ok", "error"}:
                raise ValueError("invalid evaluation phase or status")
            question_id = row.get("question_id")
            startup_error = (
                question_id is None
                and row.get("status") == "error"
                and str(row.get("evaluation_id", "")).endswith(":prepare")
            )
            if row.get("model_id") not in allowed or (not startup_error and question_id not in questions):
                raise ValueError("evaluation model/question is outside this run")
        accepted, duplicates = store.add_evaluations(rows)
        return {"run_id": run_id, "accepted": accepted, "duplicates": duplicates, "status": store.snapshot()["status"]}

    def _run_path(self, run_id): return self.run_directory / f"{run_id}.json"
    @staticmethod
    def _uuid(value):
        try: return str(uuid.UUID(value))
        except (ValueError, TypeError, AttributeError) as exc: raise ValueError("invalid run_id") from exc

def create_optimizer_router(service: ManualHandoffService):
    router = APIRouter(prefix="/api/v1/optimizer", tags=["optimizer"])
    @router.get("/dataset")
    async def dataset_status():
        try: return service.dataset_status()
        except (ValueError, OSError) as exc: raise HTTPException(503, str(exc)) from exc
    @router.post("/runs", status_code=201)
    async def create_run(payload: StartManualRun):
        try: return service.create_run(payload.model_dump())
        except (ValueError, TypeError) as exc: raise HTTPException(400, str(exc)) from exc
    @router.get("/runs/{run_id}")
    async def get_run(run_id: str):
        try: return service.get_run(run_id)
        except (ValueError, OSError) as exc: raise HTTPException(404, str(exc)) from exc
    @router.get("/runs/{run_id}/handoff")
    async def download_handoff(run_id: str):
        try:
            run = service.get_run(run_id)
        except (ValueError, OSError) as exc:
            raise HTTPException(404, str(exc)) from exc
        config = run["configuration"]
        payload = {
            "schema_version": 1,
            "record_type": "optimizer_manual_handoff",
            "run_id": run["run_id"],
            "model_ids": config["model_ids"],
            "model_modes": config["model_modes"],
            "allocations": config["allocations"],
            "seed": config.get("seed"),
            "dataset_sha256": config["dataset_sha256"],
            "report_contract": "optimizer_manual_report",
        }
        return JSONResponse(
            payload,
            headers={"Content-Disposition": f'attachment; filename="rag-optimizer-{run_id}.json"'},
        )

    @router.get("/runs/{run_id}/runner")
    async def download_runner(run_id: str):
        try:
            bundle = service.build_runner_bundle(run_id)
        except (ValueError, OSError, KeyError) as exc:
            raise HTTPException(404, str(exc)) from exc
        return Response(
            content=bundle,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="rag-optimizer-runner-{run_id}.zip"'},
        )

    @router.post("/runs/{run_id}/report")
    async def import_report(run_id: str, report: dict[str, Any]):
        try: return service.import_report(run_id, report)
        except (ValueError, OSError) as exc: raise HTTPException(400, str(exc)) from exc
    return router
