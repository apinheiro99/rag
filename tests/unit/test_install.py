"""install.sh reuses the private folder when it exists and creates it when it does not."""
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def clone(tmp_path: Path, name: str) -> Path:
    target = tmp_path / name
    target.mkdir()
    for item in ("install.sh", ".env.example"):
        shutil.copy(ROOT / item, target / item)
    return target


def install(tmp_path: Path, source: Path, private: Path) -> subprocess.CompletedProcess:
    fake = tmp_path / "bin"
    fake.mkdir(exist_ok=True)
    for command in ("docker", "curl"):
        (fake / command).write_text("#!/bin/sh\nexit 0\n")
        (fake / command).chmod(0o755)
    env = {"PATH": f"{fake}:{os.environ['PATH']}", "RAG_PRIVATE_PATH": str(private)}
    return subprocess.run(["bash", str(source / "install.sh")], env=env, capture_output=True, text=True)


def test_first_install_creates_and_reinstall_reuses(tmp_path):
    private = tmp_path / "private"
    first = install(tmp_path, clone(tmp_path, "first"), private)
    assert first.returncode == 0, first.stderr
    settings = (private / ".env").read_text()
    assert "change-me-strong-password" not in settings
    assert f"RAG_PRIVATE_PATH={private}\n" in settings

    second = clone(tmp_path, "second")
    again = install(tmp_path, second, private)
    assert again.returncode == 0, again.stderr
    assert (private / ".env").read_text() == settings
    assert (second / ".env").resolve() == private / ".env"


def test_database_without_settings_is_not_given_a_new_password(tmp_path):
    private = tmp_path / "private"
    (private / "postgres" / "pgdata").mkdir(parents=True)
    result = install(tmp_path, clone(tmp_path, "clone"), private)
    assert result.returncode != 0
    assert not (private / ".env").exists()
