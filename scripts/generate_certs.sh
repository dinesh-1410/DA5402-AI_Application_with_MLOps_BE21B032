#!/usr/bin/env bash
# Self-signed TLS for local nginx. Requires openssl.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/nginx/certs"
openssl req -x509 -nodes -days 365 -newkey rsa:2048 \
  -keyout "$ROOT/nginx/certs/server.key" \
  -out "$ROOT/nginx/certs/server.crt" \
  -subj "/CN=localhost"
