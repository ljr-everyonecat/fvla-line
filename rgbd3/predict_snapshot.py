"""A6000 snapshot inference. Reports only diagnostic magnitudes."""

import argparse
from pathlib import Path
import numpy as np
from depth_policy import FIELDS
from evaluate_depth import ReadOnlyPolicy
from rgbd import require, SCHEMA, KEY, RGB, AGE_MS


def read_snapshot(path):
    with np.load(path, allow_pickle=False) as z:
        require(z["schema"].item() == SCHEMA, "wrong schema")
        require(int(z["arm_stamp_ns"]) > 0 and int(z["arm_arrival_ns"]) > 0, "missing arm timing")
        for k, ms in zip((*RGB, KEY), AGE_MS, strict=True):
            require(0 <= int(z["arm_stamp_ns"]) - int(z[k + "_stamp_ns"]) <= ms * 1e6, "invalid image age")
            require(0 < int(z[k + "_arrival_ns"]) <= int(z["arm_arrival_ns"]), "noncausal arrival")
        require("left_wrist_image" not in z, "unexpected fourth view")
        return dict(prompt=z["prompt"].item(), **{k: z[k] for k in FIELDS})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("file", type=Path)
    ap.add_argument("run", type=Path)
    a = ap.parse_args()
    sample = read_snapshot(a.file)
    pred = ReadOnlyPolicy(a.run).predict(sample)
    print(
        "read-only inference",
        pred.shape,
        "mean |delta| (rad)",
        np.abs(pred - sample["observation.state"]).mean(),
        "moves 0",
    )
