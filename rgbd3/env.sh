#!/usr/bin/env bash
set -euo pipefail
export PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export FVLA_ROOT="$(dirname "$PROJECT")"
export OPENPI="$FVLA_ROOT/vendor/openpi"
export PY="$FVLA_ROOT/.venv/bin/python"
export PYTHONPATH="$PROJECT:$FVLA_ROOT:$OPENPI/src:$OPENPI/packages/openpi-client/src"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export LC_ALL=C.UTF-8 HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS="${JAX_PLATFORMS:-cuda}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$HOME/.cache/openpi}"
export FVLA_PARAMS="${FVLA_PARAMS:-$OPENPI_DATA_HOME/openpi-assets/checkpoints/pi05_base/params}"
export FVLA_INBOX="${FVLA_INBOX:-$FVLA_ROOT/datasets}"
