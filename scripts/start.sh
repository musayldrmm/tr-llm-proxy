#!/usr/bin/env bash
# Start the translation proxy. Point UPSTREAM at your OpenAI-compatible model server.
#   UPSTREAM=http://127.0.0.1:8080  PROXY_PORT=8090  ./scripts/start.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY="./.venv/bin/python"
[ -x "$PY" ] || PY="python3"
exec "$PY" proxy.py
