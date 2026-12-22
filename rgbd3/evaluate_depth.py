"""Read-only held-out replay. Absolute predictions never leave this process."""

import argparse
import json
import time
from pathlib import Path
import numpy as np
from depth_policy import Dataset, config_for, KEY, require, CONFIG, REPO


class ReadOnlyPolicy:
    def __init__(self, run):
        from openpi.policies import policy_config

        cp = Path((run / "checkpoint.txt").read_text().strip())
        require(
            cp.parent.parent.name == CONFIG and (cp / "assets" / REPO / "norm_stats.json").is_file(),
            "expected a three-view checkpoint with matching normalization",
        )
        self.policy = policy_config.create_trained_policy(config_for(run.resolve()), cp)
        self.noise = np.random.default_rng(1216).standard_normal((10, 32), dtype=np.float32)

    def predict(self, obs):
        require("actions" not in obs, "labels in policy input")
        a = np.asarray(self.policy.infer(obs, noise=self.noise.copy())["actions"])
        require(a.shape == (10, 7) and np.isfinite(a).all(), "invalid output")
        return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("run", type=Path)
    ap.add_argument("--split", choices=("val", "test"), default="val")
    a = ap.parse_args()
    data = Dataset(a.folder, a.split)
    trained = set(json.loads((a.run / "training_sources.json").read_text()))
    require(trained.isdisjoint(data.sources), "evaluation overlaps training data")
    model = ReadOnlyPolicy(a.run)
    hold = []
    diffs = []
    maes = []
    swap_maes = []
    durations = []
    repeats = []
    for i, (ep, j) in enumerate(data.indices):
        row = data[i]
        label = row.pop("actions")
        hold.append(float(np.abs(np.rad2deg(row["observation.state"] - label)).mean()))
        t = time.monotonic()
        out = model.predict(row)
        if i:
            durations.append(1000 * (time.monotonic() - t))
        if i == 0 or j == 0:
            repeats.append(float(np.max(np.abs(out - model.predict(row)))))
        # Only the depth map changes; the label is never supplied. This is a diagnostic control.
        frames = data.rows[ep][KEY]
        other = model.predict(dict(row, **{KEY: frames[(j + len(frames) // 2) % len(frames)]}))
        diffs.append(float(np.max(np.abs(out - other))))
        maes.append(float(np.abs(np.rad2deg(out - label)).mean()))
        swap_maes.append(float(np.abs(np.rad2deg(other - label)).mean()))
    report = dict(
        split=a.split,
        hold_mae_deg=float(np.mean(hold)),
        episodes=len(data.rows),
        windows=len(diffs),
        shape=[10, 7],
        motions=0,
        max_repeat_delta_rad=max(repeats),
        changed_windows=sum(v > max(repeats) + 1e-7 for v in diffs),
        max_depth_swap_delta_rad=max(diffs),
        mae_deg=float(np.mean(maes)),
        wrong_depth_mae_deg=float(np.mean(swap_maes)),
        warm_policy_ms_p50_p95=np.round(np.percentile(durations, [50, 95]), 2).tolist() if durations else [],
    )
    print(json.dumps(report, indent=2))
    (a.run / f"eval_{a.split}.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    if not report["changed_windows"]:
        print("REVIEW: no detected depth contribution")


if __name__ == "__main__":
    main()
