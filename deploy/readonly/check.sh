#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
umask 077
sha256sum --check --quiet SHA256SUMS
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
source /opt/ros/humble/setup.bash
source "$HOME/workspace/rm_robot_ws/install/setup.bash"
case "${1:-}" in
    test) cd rgbd3; /usr/bin/python3 -B -c 'import ros_feedback,force_preflight,force_scan_executor,line_demo,probe_fk'; /usr/bin/python3 -B -m unittest test_line_loop test_scan_bridge ;;
    hover|sim)
        mkdir -p reports
        out="$(mktemp -d "reports/$1-XXXXXXXX")"
        echo "$PWD/$out"
        case "$1" in
            hover) /usr/bin/python3 -B rgbd3/force_preflight.py --out "$out/hover.json" ;;
            sim) nice -n 10 /usr/bin/python3 -B rgbd3/force_lab.py --out "$out/bench" ;;
        esac ;;
    *) echo 'test 自检 | sim 纯仿真 | hover 仅确认悬空静止后检查。没有运动入口。'; exit 2 ;;
esac
