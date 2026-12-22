#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
mode="${1:-help}"
shift || true
case "$mode" in
  qc) file=qc3.py ;;
  force) file=../force_qc.py ;;
  force-lab) file=force_lab.py ;;
  policy-shadow) file=policy_shadow.py ;;
  pack) file=pack.py ;;
  inspect) file=inspect_packs.py ;;
  train) file=train_depth.py ;;
  eval) file=evaluate_depth.py ;;
  snapshot) file=predict_snapshot.py ;;
  test) file="";;
  check) export JAX_PLATFORMS=cpu; file=check_openpi.py ;;
  *) echo "bash rgbd3/run.sh test | check | qc | force | force-lab | policy-shadow | pack | inspect | train | eval | snapshot"; [[ "$mode" == help ]]; exit ;;
esac
[[ -x "$PY" ]] || { echo '请先在项目目录执行 bash scripts/setup.sh' >&2; exit 1; }
if [[ "$mode" == test ]]; then
  exec "$PY" -m unittest discover -s "$PROJECT" -p "test_*.py" -v "$@"
fi
exec "$PY" "$PROJECT/$file" "$@"
