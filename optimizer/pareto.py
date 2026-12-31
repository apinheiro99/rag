from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from typing import Any


def configuration_key(model_id: str, parameters: Mapping[str, Any]) -> str:
    if not model_id.strip():
        raise ValueError("model_id cannot be empty")
    payload = json.dumps(
        {"model_id": model_id, "parameters": parameters},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def dominates(left: Mapping[str, float], right: Mapping[str, float]) -> bool:
    """Return whether left is no worse in nDCG/latency and strictly better once."""
    left_quality = float(left["ndcg"])
    right_quality = float(right["ndcg"])
    left_latency = float(left["latency_ms"])
    right_latency = float(right["latency_ms"])
    return (
        left_quality >= right_quality
        and left_latency <= right_latency
        and (left_quality > right_quality or left_latency < right_latency)
    )


class ParetoArchive:
    """Keep one non-dominated set per model; exact configurations are idempotent."""

    def __init__(self) -> None:
        self._models: dict[str, dict[str, dict[str, Any]]] = {}

    def add(
        self,
        model_id: str,
        parameters: Mapping[str, Any],
        ndcg: float,
        latency_ms: float,
        method: str,
    ) -> bool:
        quality = float(ndcg)
        latency = float(latency_ms)
        if not math.isfinite(quality) or not 0 <= quality <= 1:
            raise ValueError("ndcg must be finite and between 0 and 1")
        if not math.isfinite(latency) or latency <= 0:
            raise ValueError("latency_ms must be finite and greater than zero")
        if not method.strip():
            raise ValueError("method cannot be empty")

        key = configuration_key(model_id, parameters)
        frontier = self._models.setdefault(model_id, {})
        if key in frontier:
            return False

        candidate = {
            "configuration_id": key,
            "model_id": model_id,
            "parameters": json.loads(json.dumps(parameters, sort_keys=True, allow_nan=False)),
            "ndcg": quality,
            "latency_ms": latency,
            "method": method,
        }
        if any(dominates(existing, candidate) for existing in frontier.values()):
            return False

        dominated = [
            config_id for config_id, existing in frontier.items()
            if dominates(candidate, existing)
        ]
        for config_id in dominated:
            del frontier[config_id]
        frontier[key] = candidate
        return True

    def for_model(self, model_id: str) -> list[dict[str, Any]]:
        return [dict(item) for item in self._models.get(model_id, {}).values()]

    def snapshot(self) -> dict[str, list[dict[str, Any]]]:
        return {model_id: self.for_model(model_id) for model_id in sorted(self._models)}
