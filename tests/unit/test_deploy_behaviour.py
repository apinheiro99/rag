"""Runs the real deploy scripts against fake ssh, sudo, docker and curl, and checks what they leave on the host."""
import base64
import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def fakes(folder: Path, **scripts: str) -> str:
    folder.mkdir()
    for name, body in scripts.items():
        path = folder / name
        path.write_text(f"#!/bin/sh\n{body}\n")
        path.chmod(0o755)
    return f"{folder}{os.pathsep}{os.environ['PATH']}"


def test_a_new_release_never_deletes_the_folder_the_running_container_reads(tmp_path):
    root = tmp_path / "private"
    env = {
        **os.environ,
        # The fake host is this machine: ssh runs the command here and sudo just runs it (the host script itself is skipped).
        "PATH": fakes(
            tmp_path / "bin",
            ssh='for command; do :; done; exec sh -c "$command"',
            sudo='shift; case "$*" in *deploy-prod.sh*) cat >/dev/null ;; *) exec "$@" ;; esac',
            docker="exit 0",
        ),
        "RAG_ROOT": str(root),
        "STAGING_HOST": "host.example",
        "STAGING_KNOWN_HOSTS": "/dev/null",
        "DEPLOY_USER": "deploy",
        "DEPLOY_SSH_KEY_B64": base64.b64encode(b"key").decode(),
        "CI_REGISTRY": "registry.example",
        "CI_REGISTRY_USER": "ci",
        "CI_REGISTRY_PASSWORD": "password",
        "CI_COMMIT_SHA": "a" * 40,
    }
    env.pop("CI_SERVER_TLS_CA_FILE", None)

    def deploy():
        subprocess.run(["bash", "scripts/deploy-remote.sh", "staging", "deploy", "v1"], cwd=REPO, env=env, check=True)

    deploy()
    mounted = (root / "release").stat().st_ino
    deploy()

    assert (root / "release.previous").stat().st_ino == mounted
    assert (root / "release.previous" / "repository" / "README.md").is_file()


class Host:
    """The target host: deploy-prod.sh runs for real; the running commit is whatever the fake compose started."""

    def __init__(self, tmp_path: Path):
        self.root = tmp_path / "private"
        (self.root / "release").mkdir(parents=True)
        (self.root / "images").write_text("".join(f"{self.image(n)}\n" for n in ("zero", "one", "two")))
        self.path = fakes(
            tmp_path / "bin",
            docker=f"""case "$1" in
  login) cat >/dev/null ;;
  inspect) echo true ;;
  exec) echo dump ;;
  images) cat {self.root}/images ;;
  rmi) echo "$2" >> {self.root}/removed ;;
  compose) case " $* " in *" up "*) case "$RAG_IMAGE" in *broken) : > {self.root}/running ;; *) echo "$RAG_BUILD_COMMIT" > {self.root}/running ;; esac ;; esac ;;
esac""",
            curl=f"""printf '{{"status":"ok","build":{{"commit":"%s"}}}}\\n' "$(cat {self.root}/running 2>/dev/null)" """,
            sleep="exit 0",
        )

    @staticmethod
    def image(name: str) -> str:
        return f"registry.example/rag/rag:{name}"

    def run(self, name: str, action: str = "deploy") -> int:
        env = {
            **os.environ,
            "PATH": self.path,
            "RAG_TARGET": "staging",
            "RAG_ACTION": action,
            "RAG_PRIVATE_PATH": str(self.root),
            "RAG_IMAGE": self.image(name),
            "RAG_BUILD_VERSION": name,
            "RAG_BUILD_COMMIT": name,
            "CI_REGISTRY": "registry.example",
            "CI_REGISTRY_USER": "ci",
        }
        return subprocess.run(["bash", str(REPO / "scripts/deploy-prod.sh")], env=env, input="password\n", text=True).returncode

    def current(self) -> str:
        return (self.root / "last-successful-deploy").read_text().split()[1]


@pytest.fixture
def host(tmp_path):
    host = Host(tmp_path)
    assert host.run("one") == 0
    return host


def test_a_good_version_is_recorded_after_a_backup_and_old_images_go(host):
    assert host.run("two") == 0
    assert host.current() == "two"
    assert (host.root / "backup" / "database.dump").read_text() == "dump\n"
    assert (host.root / "removed").read_text().splitlines()[-1] == host.image("zero")


def test_a_version_that_does_not_answer_fails_and_the_previous_one_comes_back(host):
    assert host.run("broken") != 0
    assert host.current() == "one"
    assert (host.root / "running").read_text().strip() == "one"


def test_rollback_goes_back_and_a_second_one_goes_forward_again(host):
    assert host.run("two") == 0
    assert host.run("two", "rollback") == 0
    assert host.current() == "one"
    assert host.run("two", "rollback") == 0
    assert host.current() == "two"
