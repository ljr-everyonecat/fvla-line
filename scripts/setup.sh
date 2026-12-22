#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
for name in uv ffmpeg ffprobe; do
  command -v "$name" >/dev/null || { echo "缺少 $name" >&2; exit 1; }
done
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
uv sync --inexact --project vendor/openpi --frozen --no-dev --python "${FVLA_PYTHON:-3.11}" \
  --no-install-project --no-install-package openpi-client
opts=()
if [[ -d .wheels ]]; then opts+=(--find-links "$PWD/.wheels"); fi
uv pip install --python .venv/bin/python "${opts[@]}" -r requirements.txt
uv pip check --python .venv/bin/python
mkdir -p datasets qc aligned runs reports
[[ -e episodes.csv ]] || cp episodes.example.csv episodes.csv
