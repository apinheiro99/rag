import socket
from pathlib import Path

import pytest

from optimizer.local_runtime import (
    LlamaServerController,
    build_server_arguments,
    parse_runtime_profile,
)


def test_runtime_profile_requires_model_paths_modes_and_supported_value_lists():
    profile = parse_runtime_profile(
        {
            "server_executable": "C:/llama/llama-server.exe",
            "host": "127.0.0.1",
            "port": 1236,
            "startup_timeout_seconds": 30,
            "models": {
                "qwen-reranker": {
                    "path": "C:/models/qwen.gguf",
                    "mode": "reranker",
                }
            },
            "parameter_values": {"--ctx-size": [2048, 4096]},
        }
    )

    assert profile.server_executable == Path("C:/llama/llama-server.exe")
    assert profile.models["qwen-reranker"].mode == "reranker"
    assert profile.parameter_values == {"--ctx-size": (2048, 4096)}


@pytest.mark.parametrize(
    "updates",
    [
        {"port": 0},
        {"port": 65536},
        {"models": {}},
        {"parameter_values": {"--ctx-size": []}},
        {"parameter_values": {"ctx-size": [1]}},
    ],
)
def test_runtime_profile_rejects_invalid_ports_models_and_parameter_names(updates):
    data = {
        "server_executable": "llama-server.exe",
        "host": "127.0.0.1",
        "port": 1236,
        "startup_timeout_seconds": 30,
        "models": {"model-a": {"path": "model.gguf", "mode": "reranker"}},
        "parameter_values": {"--ctx-size": [2048]},
    }
    data.update(updates)

    with pytest.raises(ValueError):
        parse_runtime_profile(data)


def test_server_arguments_use_only_build_supported_flags_and_integer_values():
    arguments = build_server_arguments(
        server_executable=Path("llama-server.exe"),
        model_path=Path("model.gguf"),
        host="127.0.0.1",
        port=1236,
        parameters={"--ctx-size": 4096, "--threads": 8},
        supported={"--model", "--host", "--port", "--ctx-size", "--threads"},
    )

    assert arguments == [
        "llama-server.exe",
        "--model",
        "model.gguf",
        "--host",
        "127.0.0.1",
        "--port",
        "1236",
        "--ctx-size",
        "4096",
        "--threads",
        "8",
    ]


def test_server_arguments_reject_unsupported_flags_and_non_integer_values():
    with pytest.raises(ValueError, match="does not support"):
        build_server_arguments(
            Path("llama-server.exe"), Path("model.gguf"), "127.0.0.1", 1236,
            {"--ctx-size": 4096}, {"--model", "--host", "--port"},
        )
    with pytest.raises(ValueError, match="integer"):
        build_server_arguments(
            Path("llama-server.exe"), Path("model.gguf"), "127.0.0.1", 1236,
            {"--ctx-size": "4096"}, {"--model", "--host", "--port", "--ctx-size"},
        )


@pytest.mark.asyncio
async def test_controller_starts_and_stops_only_its_child_process(tmp_path):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"fixture")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    profile = parse_runtime_profile(
        {
            "server_executable": str(tmp_path / "llama-server.exe"),
            "host": "127.0.0.1",
            "port": port,
            "startup_timeout_seconds": 5,
            "models": {"model-a": {"path": str(model), "mode": "reranker"}},
            "parameter_values": {"--ctx-size": [2048]},
        }
    )
    started = []

    class Process:
        terminated = False

        def poll(self):
            return None

        def terminate(self):
            self.terminated = True

        def wait(self, timeout):
            return 0

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def get(self, _url):
            class Response:
                is_success = True
            return Response()

    def process_factory(arguments, **options):
        started.append((arguments, options))
        return Process()

    controller = LlamaServerController(
        profile,
        tmp_path / "server.log",
        process_factory=process_factory,
        client_factory=lambda **_kwargs: Client(),
        help_text_provider=lambda _path: "--model --host --port --reranking --ctx-size",
    )
    result = await controller.prepare("model-a", {"--ctx-size": 2048})
    child = controller._process
    controller.close()

    assert result["effective_arguments"] == [
        "--model", str(model), "--host", "127.0.0.1", "--port", str(port),
        "--reranking", "--ctx-size", "2048",
    ]
    assert started[0][1]["shell"] is False
    assert child.terminated is True
