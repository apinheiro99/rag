from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


_ALLOWED_TRANSITIONS = {
    "running": {"paused", "cancelled", "completed", "failed"},
    "paused": {"running", "cancelled", "failed"},
}
_TERMINAL = {"cancelled", "completed", "failed"}


class RunStore:
    """Atomically checkpoint one run as a single JSON document."""

    def __init__(self, path: Path, data: dict[str, Any]) -> None:
        self.path = Path(path)
        self._data = data

    @classmethod
    def create(
        cls,
        path: Path,
        run_id: str,
        configuration: dict[str, Any],
    ) -> RunStore:
        target = Path(path)
        if target.exists():
            raise FileExistsError(f"run file already exists: {target}")
        if not run_id.strip():
            raise ValueError("run_id cannot be empty")
        data = {
            "schema_version": 1,
            "run_id": run_id,
            "status": "running",
            "configuration": configuration,
            "evaluations": [],
        }
        store = cls(target, data)
        store._checkpoint()
        return store

    @classmethod
    def open(cls, path: Path) -> RunStore:
        target = Path(path)
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid run file: {target}") from exc
        if (
            not isinstance(data, dict)
            or data.get("schema_version") != 1
            or not isinstance(data.get("run_id"), str)
            or data.get("status") not in {"running", "paused", "cancelled", "completed", "failed"}
            or not isinstance(data.get("configuration"), dict)
            or not isinstance(data.get("evaluations"), list)
        ):
            raise ValueError(f"invalid run file: {target}")
        ids: list[str] = []
        for item in data["evaluations"]:
            if not isinstance(item, dict):
                raise ValueError(f"invalid run file: {target}")
            evaluation_id = item.get("evaluation_id")
            if not isinstance(evaluation_id, str) or not evaluation_id.strip():
                raise ValueError(f"invalid run file: {target}")
            ids.append(evaluation_id)
        if len(ids) != len(set(ids)):
            raise ValueError(f"invalid run file: {target}")
        return cls(target, data)

    def snapshot(self) -> dict[str, Any]:
        return json.loads(json.dumps(self._data, ensure_ascii=False, allow_nan=False))

    def add_evaluation(self, evaluation: dict[str, Any]) -> bool:
        accepted, _ = self.add_evaluations([evaluation])
        return accepted == 1

    def add_evaluations(self, evaluations: list[dict[str, Any]]) -> tuple[int, int]:
        if self._data["status"] != "running":
            raise ValueError("evaluations can only be added while a run is running")
        by_id = {row["evaluation_id"]: row for row in self._data["evaluations"]}
        additions: list[dict[str, Any]] = []
        duplicates = 0
        for evaluation in evaluations:
            if not isinstance(evaluation, dict):
                raise ValueError("evaluation must be an object")
            evaluation_id = evaluation.get("evaluation_id")
            if not isinstance(evaluation_id, str) or not evaluation_id.strip():
                raise ValueError("evaluation_id cannot be empty")
            normalized = json.loads(json.dumps(evaluation, allow_nan=False))
            existing = by_id.get(evaluation_id)
            if existing is not None:
                if existing == normalized:
                    duplicates += 1
                    continue
                raise ValueError("evaluation_id already exists with different data")
            by_id[evaluation_id] = normalized
            additions.append(normalized)
        if additions:
            self._data["evaluations"].extend(additions)
            self._checkpoint()
        return len(additions), duplicates

    def set_status(self, status: str, error: str | None = None) -> None:
        current = self._data["status"]
        if status == current:
            return
        if current in _TERMINAL:
            raise ValueError("run is terminal and cannot transition")
        if status not in _ALLOWED_TRANSITIONS.get(current, set()):
            raise ValueError(f"invalid run status transition: {current} -> {status}")
        self._data["status"] = status
        if error is None:
            self._data.pop("error", None)
        else:
            self._data["error"] = error
        self._checkpoint()

    def _checkpoint(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".tmp")
        payload = json.dumps(self._data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self.path)
        if os.name == "posix":
            directory_fd = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
