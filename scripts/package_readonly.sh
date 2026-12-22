#!/usr/bin/env bash
# Build from one committed revision. No SSH, ROS, installation or motion.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export LC_ALL=C
rev=$(git rev-parse --verify HEAD)
if [[ -n "$(git status --porcelain -- rgbd3 deploy/readonly scripts/package_readonly.sh)" ]]; then
  echo "源码或打包脚本与提交不一致，请先核对工作区。" >&2
  exit 1
fi
out=$(mktemp -d "${TMPDIR:-/tmp}/fvla-readonly.XXXXXXXX")
loop="$out/${rev:0:7}"
snap="$out/snapshot-${rev:0:7}"
mkdir -p "$loop/rgbd3" "$snap"
git show "$rev:deploy/readonly/check.sh" > "$loop/check.sh"
git show "$rev:deploy/readonly/snapshot.sh" > "$snap/snapshot.sh"
for name in force_lab force_preflight force_scan force_scan_executor line_demo openpi_fvla policy_shadow probe_fk ros_feedback test_line_loop test_scan_bridge; do
  git show "$rev:rgbd3/$name.py" > "$loop/rgbd3/$name.py"
done
for name in readonly_rgbd rgbd ros_feedback; do
  git show "$rev:rgbd3/$name.py" > "$snap/$name.py"
done
(cd "$loop" && sha256sum check.sh rgbd3/*.py > SHA256SUMS && sha256sum --quiet -c SHA256SUMS)
(cd "$snap" && sha256sum snapshot.sh *.py > SHA256SUMS && sha256sum --quiet -c SHA256SUMS)
printf '%s\n' "$rev" > "$out/REVISION"
printf '%s\n' "$out"
