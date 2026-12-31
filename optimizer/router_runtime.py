"""Runtime controller for models served by an already running llama.cpp router."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Mapping

import httpx


class RouterController:
    """Load one router model at a time. The router owns the server flags."""

    def __init__(
        self, client: httpx.AsyncClient, timeout_seconds: float,
        poll_interval_seconds: float = 1.0,
    ) -> None:
        self._client = client
        self._timeout = timeout_seconds
        self._poll_interval = poll_interval_seconds

    async def prepare(self, model_id: str, parameters: Mapping[str, int]) -> Mapping[str, Any]:
        if parameters:
            raise ValueError("router models are fixed by presets; parameters are not supported")
        await self.unload(model_id)
        started = time.perf_counter()
        await self._post("/models/load", model_id)
        status = await self._wait_for(model_id, "loaded")
        return {
            "initialization_ms": (time.perf_counter() - started) * 1000,
            "effective_arguments": list(status["args"][1:]),
        }

    async def unload(self, model_id: str) -> None:
        """Unload the model; a model that is not loaded is left alone."""
        if (await self._status(model_id))["value"] == "unloaded":
            return
        await self._post("/models/unload", model_id)
        await self._wait_for(model_id, "unloaded")

    async def _post(self, path: str, model_id: str) -> None:
        response = await self._client.post(path, json={"model": model_id})
        response.raise_for_status()

    async def _status(self, model_id: str) -> Mapping[str, Any]:
        response = await self._client.get("/models")
        response.raise_for_status()
        for model in response.json()["data"]:
            if model["id"] == model_id:
                return model["status"]
        raise ValueError(f"model is not offered by the router: {model_id}")

    async def _wait_for(self, model_id: str, value: str) -> Mapping[str, Any]:
        deadline = time.monotonic() + self._timeout
        while True:
            status = await self._status(model_id)
            if status.get("failed"):
                raise RuntimeError(f"router failed to load or run {model_id}")
            if status["value"] == value:
                return status
            if time.monotonic() >= deadline:
                raise TimeoutError(f"router did not report {model_id} as {value}")
            await asyncio.sleep(self._poll_interval)
