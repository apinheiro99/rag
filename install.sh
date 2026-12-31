#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

info()  { printf '\033[1;34m[install]\033[0m %s\n' "$*"; }
ok()    { printf '\033[1;32m[ok]\033[0m %s\n' "$*"; }
fail()  { printf '\033[1;31m[erro]\033[0m %s\n' "$*" >&2; exit 1; }

command -v docker >/dev/null 2>&1 || fail "Docker não encontrado."
docker info >/dev/null 2>&1 || fail "Docker daemon indisponível ou usuário sem permissão."

if docker compose version >/dev/null 2>&1; then
  COMPOSE="docker compose"
elif command -v docker-compose >/dev/null 2>&1; then
  COMPOSE="docker-compose"
else
  fail "Docker Compose não encontrado."
fi

# Everything to keep, settings included, lives in one private folder outside the clone:
# it is reused when it exists and created when it does not.
PRIVATE_PATH="${RAG_PRIVATE_PATH:-}"
if [ -z "$PRIVATE_PATH" ] && [ -f .env ]; then
  PRIVATE_PATH="$(sed -n 's/^RAG_PRIVATE_PATH=//p' .env | tail -1)"
fi
if [ -z "$PRIVATE_PATH" ]; then
  PRIVATE_PATH=../rag-private
  if [ -d /projects/rag-private ]; then PRIVATE_PATH=/projects/rag-private; fi
fi
mkdir -p "$PRIVATE_PATH"
PRIVATE_PATH="$(cd "$PRIVATE_PATH" && pwd)"
[ -w "$PRIVATE_PATH" ] || fail "RAG_PRIVATE_PATH não é gravável: $PRIVATE_PATH"
ENV_FILE="$PRIVATE_PATH/.env"

if [ -f .env ] && [ ! -L .env ]; then
  if [ -f "$ENV_FILE" ]; then
    mv .env .env.replaced
    info "Usando $ENV_FILE; o .env do clone ficou em .env.replaced"
  else
    mv .env "$ENV_FILE"
  fi
fi
if [ ! -f "$ENV_FILE" ]; then
  # A new password would not open a database that already exists.
  db="$PRIVATE_PATH/postgres"
  if [ -d "$db" ] && { [ ! -r "$db" ] || [ -n "$(ls -A "$db")" ]; }; then
    fail "Há um banco em $db sem $ENV_FILE. Restaure esse arquivo antes de instalar."
  fi
  (umask 077; cp .env.example "$ENV_FILE")
  info "$ENV_FILE criado a partir de .env.example"
fi
chmod 600 "$ENV_FILE"
ln -sfn "$ENV_FILE" .env
if grep -q '^RAG_PRIVATE_PATH=' "$ENV_FILE"; then
  sed -i "s|^RAG_PRIVATE_PATH=.*|RAG_PRIVATE_PATH=$PRIVATE_PATH|" "$ENV_FILE"
else
  printf '\nRAG_PRIVATE_PATH=%s\n' "$PRIVATE_PATH" >> "$ENV_FILE"
fi

if grep -q '^POSTGRES_PASSWORD=change-me-strong-password$' "$ENV_FILE"; then
  PASS="$(od -An -N24 -tx1 /dev/urandom | tr -d ' \n')"
  sed -i "s|^POSTGRES_PASSWORD=change-me-strong-password$|POSTGRES_PASSWORD=${PASS}|" "$ENV_FILE"
  ok "Senha do PostgreSQL gerada."
fi

mkdir -p "$PRIVATE_PATH/data/blobs" "$PRIVATE_PATH/data/extracted" "$PRIVATE_PATH/data/tmp" "$PRIVATE_PATH/postgres"
ok "Persistência privada: $PRIVATE_PATH"

info "Construindo e subindo a stack..."
$COMPOSE up -d --build

PORT="$(grep -E '^RAG_PORT=' .env | tail -1 | cut -d= -f2-)"
PORT="${PORT:-8000}"
info "Aguardando http://localhost:${PORT}/api/health"

for _ in $(seq 1 60); do
  if curl -sf "http://localhost:${PORT}/api/health" >/dev/null 2>&1      || python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:${PORT}/api/health', timeout=3)" >/dev/null 2>&1; then
    ok "RAG MCP no ar."
    echo "Interface: http://localhost:${PORT}/"
    echo "API:       http://localhost:${PORT}/docs"
    echo "MCP:       http://localhost:${PORT}/mcp"
    exit 0
  fi
  sleep 2
done

fail "Servidor não respondeu. Rode: $COMPOSE logs -f app"
