#!/usr/bin/env bash
# Offline checks use only test data and CPU. No training or robot connection.
set -euo pipefail
cd "$(dirname "$0")/.."
source rgbd3/env.sh
export JAX_PLATFORMS=cpu
"$PY" - <<'PY'
import os, runpy, sys
from pathlib import Path
root = Path.cwd()
assert Path(sys.prefix).resolve() == root / ".venv", sys.prefix
import openpi, openpi_client, recording, openpi_fvla, depth_policy, wrist
from openpi.policies import policy_config
for m in [openpi, openpi_client, recording, openpi_fvla, depth_policy, wrist]:
    file = Path(m.__file__).resolve()
    assert file.is_relative_to(root), file
    print(m.__name__, file.relative_to(root))
runpy.run_path("vendor/openpi/scripts/train.py", run_name="_import_only")
for name, mod in tuple(sys.modules.items()):
    if name.split(".")[0] in ("openpi", "openpi_client") and getattr(mod, "__file__", None):
        assert Path(mod.__file__).resolve().is_relative_to(root / "vendor/openpi"), mod.__file__
params = Path(os.environ["FVLA_PARAMS"])
for file in [params / "manifest.ocdbt", params / "_METADATA",
             Path(os.environ["OPENPI_DATA_HOME"]) / "big_vision/paligemma_tokenizer.model"]:
    if not file.is_file():
        raise SystemExit(f"Missing external asset: {file}")
    print("Found", file.name)
PY
bash rgbd3/run.sh test
bash rgbd3/run.sh check
