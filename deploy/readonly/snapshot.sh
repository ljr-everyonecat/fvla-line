#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
umask 077
sha256sum --check --quiet SHA256SUMS
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
source /opt/ros/humble/setup.bash
source "$HOME/workspace/rm_robot_ws/install/setup.bash"
mkdir -p reports
out="$(mktemp -d reports/obs-XXXXXXXX)"
echo "$PWD/$out"
exec /usr/bin/python3 -B readonly_rgbd.py "$out/snapshot.npz" --prompt "${1:?需要传入训练时的完整提示词}"
