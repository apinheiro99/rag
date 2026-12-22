#!/usr/bin/env bash
# Runs on the central runner: sends the deploy files to the host over SSH and runs deploy-prod.sh there.
# usage: deploy-remote.sh <staging|production> <deploy|check|rollback> [version]
set -euo pipefail
target=$1 action=$2 version=${3:-}
root=${RAG_ROOT:-/projects/rag-private}
if [ "$target" = production ]; then host=$PROD_HOST hosts=$PROD_KNOWN_HOSTS; else host=$STAGING_HOST hosts=$STAGING_KNOWN_HOSTS; fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
(umask 077; echo "$DEPLOY_SSH_KEY_B64" | base64 -d > "$work/key")
remote() { ssh -i "$work/key" -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile="$hosts" "$DEPLOY_USER@$host" "$@"; }

if [ "$action" = check ]; then
  curl -fsS --retry 10 --retry-delay 3 --retry-all-errors "http://$host:8000/api/health" |
    python3 -c 'import json,os,sys; h=json.load(sys.stdin); assert h["status"]=="ok" and h["build"]["commit"]==os.environ["CI_COMMIT_SHA"], h'
  remote "sudo -n docker exec -i rag python -" < scripts/check_mcp.py
  exit 0
fi

# The repository itself is a corpus of the application: ship a clean clone of the tested commit, without remotes.
git clone -q --depth 1 "file://$PWD" "$work/repository"
git -C "$work/repository" remote remove origin
mkdir -p "$work/release"
cp -r deploy scripts/deploy-prod.sh scripts/install-host.sh "$work/release/"
if [ -n "${CI_SERVER_TLS_CA_FILE:-}" ]; then
  mkdir -p "$work/release/registry-ca/$CI_REGISTRY" && cp "$CI_SERVER_TLS_CA_FILE" "$work/release/registry-ca/$CI_REGISTRY/ca.crt"
fi
mv "$work/repository" "$work/release/repository"
# Production data is moved by an operator, never created here: an empty root would start an empty database.
if [ "$target" = staging ]; then remote "sudo -n mkdir -p -m 700 $root"; fi
remote "sudo -n test -d $root" || { echo "$root does not exist on $target" >&2; exit 1; }
# The running container still reads the previous release: it is moved aside, never deleted under it.
tar -C "$work/release" -czf - . | remote "sudo -n sh -c 'rm -rf $root/release.previous && { [ ! -d $root/release ] || mv $root/release $root/release.previous; } && mkdir $root/release && tar -xzf - -C $root/release'"
remote "sudo -n bash $root/release/install-host.sh $root/release"
printf '%s\n' "$CI_REGISTRY_PASSWORD" | remote "sudo -n env RAG_TARGET=$target RAG_ACTION=$action RAG_PRIVATE_PATH=$root \
  RAG_IMAGE='${RAG_IMAGE:-}' RAG_BUILD_VERSION='$version' RAG_BUILD_COMMIT='$CI_COMMIT_SHA' \
  CI_REGISTRY='$CI_REGISTRY' CI_REGISTRY_USER='$CI_REGISTRY_USER' bash $root/release/deploy-prod.sh"
