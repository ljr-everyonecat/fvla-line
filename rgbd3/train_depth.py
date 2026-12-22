"""Train only inside an isolated OpenPI process using complete within-episode horizons."""

import argparse
import json
import os
import sys
import runpy
import subprocess
from pathlib import Path
from depth_policy import Dataset, CONFIG, REPO, config_for, stats, require


def version_record(steps):
    """Record code identity without collecting private paths, remotes or credentials."""
    root = Path(__file__).resolve().parents[1]
    result = dict(config=CONFIG, steps=steps, commit=None, dirty=None)
    if not (root / ".git").exists():
        return result

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    try:
        result.update(commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")))
    except (OSError, subprocess.CalledProcessError):
        pass
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("run", type=Path)
    ap.add_argument("--steps", required=True, type=int)
    a = ap.parse_args()
    require(a.steps >= 2, "need at least two updates")
    run = a.run.resolve()
    data = Dataset(a.folder, "train")
    run.mkdir(parents=True, exist_ok=False)
    (run / "version.json").write_text(json.dumps(version_record(a.steps), indent=2) + "\n")
    cfg = config_for(run)
    (run / "training_sources.json").write_text(json.dumps(data.sources, indent=2))
    stats(data, cfg.assets_dirs / REPO)
    print("training windows", len(data), "episodes", len(data.rows))
    from openpi.training import data_loader

    original = data_loader.create_torch_dataset

    def create(data_config, action_horizon, model_config):
        if data_config.repo_id != REPO:
            return original(data_config, action_horizon, model_config)
        require(action_horizon == 10 and model_config.pi05, "wrong horizon")
        return data

    data_loader.create_torch_dataset = create
    script = Path(os.environ["OPENPI"]) / "scripts/train.py"
    sys.argv = [
        str(script),
        CONFIG,
        "--exp-name",
        "fit",
        "--num-train-steps",
        str(a.steps),
        "--log-interval",
        str(min(10, a.steps // 2)),
        "--lr-schedule.warmup-steps",
        str(min(20, a.steps // 2)),
        "--lr-schedule.peak-lr",
        "1.4e-5",
        "--lr-schedule.decay-steps",
        str(a.steps),
    ]
    runpy.run_path(str(script), run_name="__main__")
    cp = run / "checkpoints" / CONFIG / "fit" / str(a.steps - 1)
    require((cp / "params/manifest.ocdbt").is_file(), "checkpoint missing")
    (run / "checkpoint.txt").write_text(str(cp) + "\n")


if __name__ == "__main__":
    main()
