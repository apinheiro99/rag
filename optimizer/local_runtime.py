from __future__ import annotations

import asyncio
import os
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import httpx

from .search_space import SearchSpace, supported_flags


@dataclass(frozen=True)
class ModelRuntime:
    path: Path
    mode: str


@dataclass(frozen=True)
class RuntimeProfile:
    server_executable: Path
    host: str
    port: int
    startup_timeout_seconds: float
    models: Mapping[str, ModelRuntime]
    parameter_values: Mapping[str, tuple[int, ...]]


def parse_runtime_profile(raw: Mapping[str, Any]) -> RuntimeProfile:
    expected = {
        "server_executable", "host", "port", "startup_timeout_seconds",
        "models", "parameter_values",
    }
    if set(raw) != expected:
        raise ValueError("runtime profile must contain exactly the documented fields")
    executable = raw.get("server_executable")
    host = raw.get("host")
    port = raw.get("port")
    timeout = raw.get("startup_timeout_seconds")
    if not isinstance(executable, str) or not executable.strip():
        raise ValueError("server_executable must be a non-empty path")
    if host not in {"127.0.0.1", "localhost"}:
        raise ValueError("llama-server must bind to a local host")
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError("port must be an integer between 1 and 65535")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 1 <= timeout <= 600:
        raise ValueError("startup_timeout_seconds must be between 1 and 600")

    raw_models = raw.get("models")
    if not isinstance(raw_models, dict) or not raw_models:
        raise ValueError("models must contain at least one model path")
    models: dict[str, ModelRuntime] = {}
    for model_id, settings in raw_models.items():
        if not isinstance(model_id, str) or not model_id.strip() or not isinstance(settings, dict):
            raise ValueError("each model must have a non-empty ID and settings object")
        if set(settings) != {"path", "mode"}:
            raise ValueError(f"model {model_id} must contain exactly path and mode")
        path, mode = settings.get("path"), settings.get("mode")
        if not isinstance(path, str) or not path.strip():
            raise ValueError(f"model {model_id} path must be a non-empty path")
        if mode not in {"reranker", "llm"}:
            raise ValueError(f"model {model_id} mode must be reranker or llm")
        models[model_id] = ModelRuntime(Path(path), mode)

    raw_values = raw.get("parameter_values")
    if not isinstance(raw_values, dict) or not raw_values:
        raise ValueError("parameter_values must contain at least one parameter")
    values: dict[str, tuple[int, ...]] = {}
    for flag, candidates in raw_values.items():
        if not isinstance(flag, str) or not flag.startswith("--") or not flag[2:].replace("-", "").isalnum():
            raise ValueError("parameter names must be llama.cpp long flags")
        if not isinstance(candidates, list) or not candidates:
            raise ValueError(f"{flag} must contain at least one allowed value")
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in candidates):
            raise ValueError(f"{flag} values must be non-negative integers")
        if len(candidates) != len(set(candidates)):
            raise ValueError(f"{flag} values must be unique")
        values[flag] = tuple(candidates)

    return RuntimeProfile(Path(executable), host, port, float(timeout), models, values)


def build_server_arguments(
    server_executable: Path,
    model_path: Path,
    host: str,
    port: int,
    parameters: Mapping[str, int],
    supported: set[str] | frozenset[str],
    reranker_mode: bool = False,
) -> list[str]:
    required = {"--model", "--host", "--port"}
    if reranker_mode:
        required.add("--reranking")
    unsupported = sorted((set(parameters) | required) - set(supported))
    if unsupported:
        raise ValueError(f"llama-server build does not support flags: {unsupported}")
    if not host or isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError("host and valid port are required")
    arguments = [
        str(server_executable), "--model", str(model_path), "--host", host,
        "--port", str(port),
    ]
    if reranker_mode:
        arguments.append("--reranking")
    for flag in sorted(parameters):
        value = parameters[flag]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{flag} must be an integer")
        arguments.extend((flag, str(value)))
    return arguments


class LlamaServerController:
    """Owns only the llama-server child process it starts for this manual run."""

    def __init__(
        self,
        profile: RuntimeProfile,
        log_path: Path,
        process_factory: Callable[..., Any] = subprocess.Popen,
        client_factory: Callable[..., Any] = httpx.AsyncClient,
        help_text_provider: Callable[[Path], str] | None = None,
        poll_interval_seconds: float = 0.25,
    ) -> None:
        self._profile = profile
        self._log_path = Path(log_path)
        self._process_factory = process_factory
        self._client_factory = client_factory
        self._help_text_provider = help_text_provider
        self._poll_interval = poll_interval_seconds
        self._process: Any | None = None
        self._log_handle: Any | None = None
        self._help_text: str | None = None

    async def prepare(self, model_id: str, parameters: Mapping[str, int]) -> Mapping[str, Any]:
        model = self._profile.models.get(model_id)
        if model is None:
            raise ValueError(f"model is not configured in runtime profile: {model_id}")
        if not model.path.is_file():
            raise FileNotFoundError(f"GGUF model file does not exist: {model.path}")
        SearchSpace(model_id, self._profile.parameter_values).validate(parameters)
        supported = self._discover_flags()
        arguments = build_server_arguments(
            self._profile.server_executable,
            model.path,
            self._profile.host,
            self._profile.port,
            parameters,
            supported,
            reranker_mode=model.mode == "reranker",
        )
        self._stop_owned_process()
        self._ensure_port_available()
        started = time.perf_counter()
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_handle = self._log_path.open("ab")
        launch_options: dict[str, Any] = {
            "cwd": str(self._profile.server_executable.parent),
            "stdout": self._log_handle,
            "stderr": subprocess.STDOUT,
            "shell": False,
        }
        if os.name == "nt":
            launch_options["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self._process = self._process_factory(arguments, **launch_options)
            await self._wait_until_healthy()
        except Exception:
            self._stop_owned_process()
            raise
        elapsed_ms = (time.perf_counter() - started) * 1000
        return {"initialization_ms": elapsed_ms, "effective_arguments": arguments[1:]}

    def _discover_flags(self) -> frozenset[str]:
        if self._help_text is None:
            if self._help_text_provider is not None:
                help_text = self._help_text_provider(self._profile.server_executable)
            else:
                completed = subprocess.run(
                    [str(self._profile.server_executable), "--help"],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=30,
                    shell=False,
                )
                help_text = f"{completed.stdout}\n{completed.stderr}"
            flags = supported_flags(help_text)
            if not flags:
                raise RuntimeError("could not discover llama-server flags from --help")
            self._help_text = help_text
        return supported_flags(self._help_text)

    async def _wait_until_healthy(self) -> None:
        url = f"http://{self._profile.host}:{self._profile.port}/health"
        deadline = time.monotonic() + self._profile.startup_timeout_seconds
        async with self._client_factory(timeout=2.0) as client:
            while time.monotonic() < deadline:
                if self._process is None or self._process.poll() is not None:
                    raise RuntimeError(f"llama-server exited during startup; see {self._log_path}")
                try:
                    response = await client.get(url)
                    if response.is_success:
                        return
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(self._poll_interval)
        raise TimeoutError(f"llama-server did not become healthy; see {self._log_path}")

    def _stop_owned_process(self) -> None:
        process, self._process = self._process, None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None

    def _ensure_port_available(self) -> None:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
                listener.bind((self._profile.host, self._profile.port))
        except OSError as exc:
            raise RuntimeError(
                f"dedicated local port {self._profile.port} is already in use; "
                "choose another port without stopping the existing process"
            ) from exc

    def close(self) -> None:
        self._stop_owned_process()
