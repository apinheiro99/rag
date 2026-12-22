#!/usr/bin/env bash
# Runs as root on the target before every deploy: an empty host only needs the deploy account.
set -euo pipefail
release=$1
if ! command -v curl >/dev/null || ! command -v python3 >/dev/null; then
  apt-get update -qq && apt-get install -y -qq curl python3 ca-certificates >/dev/null
fi
command -v docker >/dev/null || curl -fsSL https://get.docker.com | sh
# The registry certificate travels with the release, so an empty host can pull the image.
if [ -d "$release/registry-ca" ]; then mkdir -p /etc/docker/certs.d && cp -r "$release/registry-ca/." /etc/docker/certs.d/; fi
