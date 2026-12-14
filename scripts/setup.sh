#!/usr/bin/env bash
# One-time setup: create a virtualenv, install deps, download the translation model.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
./.venv/bin/pip install --upgrade pip
./.venv/bin/pip install -r requirements.txt
./scripts/download-model.sh
echo
echo "Setup done. Start the proxy with:  ./scripts/start.sh"
