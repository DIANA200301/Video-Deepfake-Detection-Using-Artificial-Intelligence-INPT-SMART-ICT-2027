#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export MODEL_PYTHON="${MODEL_PYTHON:-$HOME/.venvs/deepfake-mtcnn/bin/python}"
export PYTHONDONTWRITEBYTECODE=1
exec "${API_PYTHON:-$HOME/.venvs/prisme-api/bin/python}" -m uvicorn backend.main:app --host 127.0.0.1 --port "${PORT:-8080}" --workers 1 --no-access-log --no-proxy-headers
