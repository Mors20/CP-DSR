#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-python3}
"$PYTHON" -m venv --system-site-packages "$ROOT/environment/venv"
"$ROOT/environment/venv/bin/python" -m pip install \
  -r "$ROOT/third_party/TokAN/requirements.txt" \
  -r "$ROOT/requirements-extra.txt"
