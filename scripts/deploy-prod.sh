#!/usr/bin/env bash
set -euo pipefail

# Runs on the target host, as root, from $RAG_PRIVATE_PATH/release. The image comes from the Registry:
# nothing is built here. The registry password arrives on stdin.
: "${RAG_PRIVATE_PATH:?RAG_PRIVATE_PATH must point to the durable production private root}"
PRIVATE="$(realpath -m "$RAG_PRIVATE_PATH")"
RUNTIME_ENV="$PRIVATE/.env"

TARGET="${RAG_TARGET:?}"
ACTION="${RAG_ACTION:-deploy}"
ROOT="$PRIVATE/release"
LAST_GOOD_FILE="$PRIVATE/last-successful-deploy"
# One line: image, version, commit. The previous one is what a manual rollback returns to.
read -r LAST_GOOD_IMAGE LAST_GOOD_VERSION LAST_GOOD_COMMIT < <(cat "$LAST_GOOD_FILE" 2>/dev/null || true) || true
IFS= read -r registry_password || true
if [ "$TARGET" = production ] && [ ! -f "$RUNTIME_ENV" ]; then
  echo "missing $RUNTIME_ENV: move the production data here before deploying" >&2
  exit 1
fi

# Mirrors REACH: deployment owns one persistent host root. Existing roots are
# reused; missing roots are created once. Deployment never deletes/replaces it.
if [ ! -e "$PRIVATE" ]; then
  install -d -m 700 "$PRIVATE"
fi
[ -d "$PRIVATE" ] || { echo "RAG_PRIVATE_PATH is not a directory: $PRIVATE" >&2; exit 1; }
[ -w "$PRIVATE" ] || { echo "RAG_PRIVATE_PATH is not writable: $PRIVATE" >&2; exit 1; }

# Existing persistent directories may be owned by the containers that use them
# (not by the gitlab-runner account). Preserve ownership/permissions exactly as-is.
# Only create a directory when it does not exist yet.
for persistent_dir in "$PRIVATE/data" "$PRIVATE/postgres"; do
  if [ ! -e "$persistent_dir" ]; then
    mkdir "$persistent_dir"
  fi
  [ -d "$persistent_dir" ] || { echo "persistent path is not a directory: $persistent_dir" >&2; exit 1; }
done

# Empty-root first deployment: create only infrastructure bootstrap values.
# Installation-specific state subsequently remains in this root across deploys.
if [ ! -f "$RUNTIME_ENV" ]; then
  umask 077
  db_password="$(python3 -c 'import secrets; print(secrets.token_urlsafe(36))')"
  api_token="$(python3 -c 'import secrets; print(secrets.token_urlsafe(36))')"
  {
    printf '%s=%s\n' RAG_PRIVATE_PATH "$PRIVATE"
    printf '%s=%s\n' RAG_PORT "${RAG_PORT:-8000}"
    printf '%s=%s\n' POSTGRES_DB "${POSTGRES_DB:-rag}"
    printf '%s=%s\n' POSTGRES_USER "${POSTGRES_USER:-rag}"
    printf '%s=%s\n' POSTGRES_PASSWORD "$db_password"
    printf '%s=%s\n' LMSTUDIO_URL "${LMSTUDIO_URL:-http://host.docker.internal:1234}"
    printf '%s=%s\n' RAG_API_TOKEN "$api_token"
    printf '%s=%s\n' MCP_ENABLED "${MCP_ENABLED:-true}"
    printf '%s=%s\n' MCP_NAME "${MCP_NAME:-rag-server}"
    printf '%s=%s\n' MCP_ALLOWED_HOSTS "${MCP_ALLOWED_HOSTS:-}"
    printf '%s=%s\n' LOG_LEVEL "${LOG_LEVEL:-INFO}"
  } > "$RUNTIME_ENV"
  echo "created first-run runtime environment at $RUNTIME_ENV"
fi

# The path is deployment policy; ensure an old env cannot point Compose elsewhere.
if grep -q '^RAG_PRIVATE_PATH=' "$RUNTIME_ENV"; then
  sed -i "s|^RAG_PRIVATE_PATH=.*$|RAG_PRIVATE_PATH=$PRIVATE|" "$RUNTIME_ENV"
else
  printf '\nRAG_PRIVATE_PATH=%s\n' "$PRIVATE" >> "$RUNTIME_ENV"
fi

# The pipeline decides what runs; the runtime environment file never overrides it.
image=${RAG_IMAGE:-} version=${RAG_BUILD_VERSION:-} commit=${RAG_BUILD_COMMIT:-}
set -a
# shellcheck disable=SC1090
. "$RUNTIME_ENV"
set +a

export RAG_IMAGE="$image" RAG_BUILD_VERSION="$version" RAG_BUILD_COMMIT="$commit" RAG_PRIVATE_PATH="$PRIVATE"
export RAG_REPOSITORY_PATH="$ROOT/repository"
cd "$ROOT"
COMPOSE_ARGS=(-p rag -f deploy/prod/compose.yml)
TUNNEL=false
if [ "$TARGET" = production ] && [ -d "$PRIVATE/tunnel" ]; then
  # Provisioned once by the operator; the directory belongs to the container user.
  export RAG_TUNNEL_BINARY="$PRIVATE/bin/tunnel-client" RAG_TUNNEL_DIR="$PRIVATE/tunnel"
  [ -f "$RAG_TUNNEL_BINARY" ] || { echo "missing tunnel client binary: $RAG_TUNNEL_BINARY" >&2; exit 1; }
  COMPOSE_ARGS+=(-f deploy/tunnel.compose.yml)
  TUNNEL=true
fi

DOCKER_CONFIG="$(mktemp -d)"
export DOCKER_CONFIG
trap 'rm -rf "$DOCKER_CONFIG"' EXIT
pull_image() { printf '%s' "$registry_password" | docker login -u "$CI_REGISTRY_USER" --password-stdin "$CI_REGISTRY" >/dev/null && docker pull -q "$1"; }
up() { docker compose --env-file "$RUNTIME_ENV" "${COMPOSE_ARGS[@]}" up -d --no-build; }

HEALTH_URL="http://127.0.0.1:${RAG_PORT:-8000}/api/health"

wait_app_ready() {
  expected_commit="$1"
  for attempt in $(seq 1 30); do
    health_json="$(curl -fsS "$HEALTH_URL" 2>/dev/null || true)"
    if [ -n "$health_json" ]; then
      reported_commit="$(printf '%s' "$health_json" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("build",{}).get("commit",""))' 2>/dev/null || true)"
      reported_status="$(printf '%s' "$health_json" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("status",""))' 2>/dev/null || true)"
      if [ "$reported_status" = "ok" ] && [ "$reported_commit" = "$expected_commit" ]; then
        return 0
      fi
    fi
    sleep 2
  done
  return 1
}


wait_system_quiescent() {
  required="${RAG_DEPLOY_QUIESCENT_CHECKS:-3}"
  attempts="${RAG_DEPLOY_QUIESCENT_ATTEMPTS:-300}"
  interval="${RAG_DEPLOY_QUIESCENT_INTERVAL_SECONDS:-2}"
  consecutive=0
  for attempt in $(seq 1 "$attempts"); do
    health_json="$(curl -fsS "$HEALTH_URL" 2>/dev/null || true)"
    idle=false
    if [ -n "$health_json" ]; then
      idle="$(printf '%s' "$health_json" | python3 -c '
import json,sys
h=json.load(sys.stdin)
idle=(
    h.get("status")=="ok"
    and not h.get("worker",{}).get("current_document")
    and not h.get("classification_worker",{}).get("current_document")
    and not h.get("source_worker",{}).get("current_source")
    and not h.get("graph_worker",{}).get("current_document")
    and int(h.get("model_runtime",{}).get("queued",0) or 0)==0
    and not h.get("model_runtime",{}).get("current_job")
)
print("true" if idle else "false")
' 2>/dev/null || echo false)"
    fi
    if [ "$idle" = true ]; then
      consecutive=$((consecutive + 1))
      if [ "$consecutive" -ge "$required" ]; then
        return 0
      fi
    else
      consecutive=0
    fi
    sleep "$interval"
  done
  return 1
}

DEPLOY_PAUSE_ACTIVE=false

pause_background_workers() {
  curl -fsS -X POST ${RAG_API_TOKEN:+-H "Authorization: Bearer $RAG_API_TOKEN"} "${HEALTH_URL%/api/health}/api/runtime/deploy-pause" >/dev/null
  DEPLOY_PAUSE_ACTIVE=true
}

restore_background_workers() {
  if [ "$DEPLOY_PAUSE_ACTIVE" = true ]; then
    curl -fsS -X POST ${RAG_API_TOKEN:+-H "Authorization: Bearer $RAG_API_TOKEN"} "${HEALTH_URL%/api/health}/api/runtime/deploy-resume" >/dev/null 2>&1 || true
    DEPLOY_PAUSE_ACTIVE=false
  fi
}

ROLLBACK_ARMED=false
rollback_on_failure() {
  status=$?
  trap - EXIT
  restore_background_workers
  rm -rf "$DOCKER_CONFIG"
  if [ "$status" -eq 0 ] || [ "$ROLLBACK_ARMED" != true ]; then
    exit "$status"
  fi
  if [ -z "$LAST_GOOD_COMMIT" ] || [ "$LAST_GOOD_COMMIT" = "$commit" ]; then
    echo "deploy failed and no earlier healthy commit is recorded for rollback" >&2
    exit "$status"
  fi
  echo "deploy validation failed; rolling back to last healthy commit $LAST_GOOD_COMMIT" >&2
  export RAG_IMAGE="$LAST_GOOD_IMAGE" RAG_BUILD_VERSION="$LAST_GOOD_VERSION" RAG_BUILD_COMMIT="$LAST_GOOD_COMMIT"
  if up && wait_app_ready "$LAST_GOOD_COMMIT"; then
    echo "rollback recovered production at $LAST_GOOD_COMMIT" >&2
  else
    echo "rollback attempt failed; production requires operator attention" >&2
  fi
  exit "$status"
}
# Only the images of the current and the previous deploy stay on the host.
prune_images() {
  keep="$(awk '{print $1}' "$LAST_GOOD_FILE" "$PRIVATE/previous-deploy" 2>/dev/null || true)"
  docker images --format '{{.Repository}}:{{.Tag}}' | grep '/rag/rag:' | while read -r old; do
    grep -qxF "$old" <<<"$keep" || docker rmi "$old" >/dev/null 2>&1 || true
  done
}

# One dump of the database as it was before this version.
backup_database() {
  [ "$(docker inspect -f '{{.State.Running}}' rag-postgres 2>/dev/null || true)" = true ] || return 0
  install -d -m 700 "$PRIVATE/backup"
  (umask 077; docker exec rag-postgres sh -c 'pg_dump -U "$POSTGRES_USER" -Fc -Z1 "$POSTGRES_DB"' > "$PRIVATE/backup/database.dump.new")
  mv "$PRIVATE/backup/database.dump.new" "$PRIVATE/backup/database.dump"
}

if [ "$ACTION" = rollback ]; then
  previous="$PRIVATE/previous-deploy"
  [ -f "$previous" ] || { echo "no previous deploy recorded" >&2; exit 1; }
  read -r RAG_IMAGE RAG_BUILD_VERSION RAG_BUILD_COMMIT < "$previous"
  up
  wait_app_ready "$RAG_BUILD_COMMIT"
  # The two records swap places, so a second rollback goes forward again.
  target_record="$(cat "$previous")"
  cp "$LAST_GOOD_FILE" "$previous"
  printf '%s\n' "$target_record" > "$LAST_GOOD_FILE"
  exit 0
fi
pull_image "$image"
backup_database
trap rollback_on_failure EXIT
ROLLBACK_ARMED=true

up
wait_app_ready "$commit" || { echo "application readiness failed: $HEALTH_URL did not report commit $commit" >&2; exit 1; }
pause_background_workers

# Data migrations are explicit deploy steps, never application-startup side effects.
docker compose --env-file "$RUNTIME_ENV" "${COMPOSE_ARGS[@]}" exec -T app   python -m app.migrate_library_taxonomy

if [ "$TUNNEL" = true ]; then
  TUNNEL_READY=false
  for attempt in $(seq 1 30); do
    if docker exec "${RAG_TUNNEL_CONTAINER_NAME:-rag-tunnel}" /usr/local/bin/tunnel-client health --port 8080 --require-control-plane-poll >/dev/null 2>&1; then
      TUNNEL_READY=true
      break
    fi
    sleep 2
  done
  [ "$TUNNEL_READY" = true ] || { echo "secure MCP tunnel did not become ready" >&2; exit 1; }
fi

wait_system_quiescent || {
  echo "in-flight background work did not drain while workers were paused" >&2
  exit 1
}

EVAL_ARGS=(
  python /srv/rag/scripts/evaluate_retrieval.py
  --url http://127.0.0.1:8000/mcp
  --cases /srv/rag/examples/evaluation/retrieval.json
  --output /tmp/rag-retrieval-eval.json
  --k 5 --min-recall 0.80 --min-mrr 0.60 --max-avg-ms 1500
  --warmup-rounds "${RAG_DEPLOY_WARMUP_ROUNDS:-1}"
)
if [ -n "${RAG_API_TOKEN:-}" ]; then
  EVAL_ARGS+=(--bearer-token "$RAG_API_TOKEN")
fi
# The retrieval evaluation needs the real library; staging starts empty.
if [ "$TARGET" = production ]; then
  docker compose --env-file "$RUNTIME_ENV" "${COMPOSE_ARGS[@]}" exec -T app "${EVAL_ARGS[@]}"
fi
restore_background_workers
if [ -n "$LAST_GOOD_IMAGE" ] && [ "$LAST_GOOD_IMAGE" != "$image" ]; then cp "$LAST_GOOD_FILE" "$PRIVATE/previous-deploy"; fi
printf '%s %s %s\n' "$image" "$version" "$commit" > "$LAST_GOOD_FILE"
ROLLBACK_ARMED=false
trap - EXIT
rm -rf "$DOCKER_CONFIG"
prune_images
