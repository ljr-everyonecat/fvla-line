"""Single schema for packing, loading and independent auditing."""

import argparse
import json
from pathlib import Path
import numpy as np
from rgbd import KEY, RGB, CAMERA_BUDGET, SCHEMA, SPLITS, require, encode_depth

FIELDS = (*RGB, KEY, "observation.state", "observation.force", "observation.force_valid")


def validate(z, name):
    require(np.asarray(z["schema"]).item() == SCHEMA, "expected " + SCHEMA)
    require(not any("left_wrist" in k for k in z), "unexpected left wrist field")
    split = np.asarray(z["split"]).item()
    require(split in SPLITS and str(np.asarray(z["prompt"]).item()).strip(), "split or prompt")
    stamps = z["arm_stamp_ns"]
    logs = z["arm_log_ns"]
    n = len(stamps)
    require(n >= 15, "too few frames")

    def times(k):
        t = z[k]
        require(t.shape == (n,) and t.dtype == np.int64 and (t > 0).all(), "invalid " + k)
        return t

    for k in ("arm_stamp_ns", "arm_log_ns", "force_stamp_ns", "target_log_ns"):
        dt = np.diff(times(k))
        require((dt > 0).all(), "non-increasing " + k)
        if k.startswith("arm"):
            require(dt.max() < 160_000_000, "arm gap")
    skew = stamps - z["force_stamp_ns"]
    require(np.all((skew >= 0) & (skew <= 20_000_000)), "force skew")
    valid = z["observation.force_valid"]
    require(valid.dtype == bool and valid.shape == (n, 1) and valid.all(), "invalid force")
    wait = z["target_log_ns"] - logs
    require(np.all((wait >= 0) & (wait <= 100_000_000)), "target wait")
    for k, d in [("actions", 7), ("observation.state", 7), ("observation.force", 6)]:
        a = z[k]
        require(a.shape == (n, d) and a.dtype == np.float32 and np.isfinite(a).all(), "invalid " + k)
    result = dict(
        file=name,
        split=split,
        frames=n,
        windows=n - 9,
        ages_ms_p50_p95_max={},
        max_target_wait_ms=float(wait.max() / 1e6),
    )
    for k, ms in CAMERA_BUDGET.items():
        data = z[k]
        ts = times(k + "_stamp_ns")
        arrival = times(k + "_log_ns")
        age = (stamps - ts) / 1e6
        require(
            np.all(np.diff(ts) >= 0)
            and np.all(np.diff(arrival) >= 0)
            and np.all(arrival <= logs)
            and np.all((age >= 0) & (age <= ms)),
            "noncausal/stale " + k,
        )
        result["ages_ms_p50_p95_max"][k] = np.round(np.percentile(age, [50, 95, 100]), 3).tolist()
        if k == KEY:
            require(data.shape == (n, 224, 224) and data.dtype == np.uint16, "bad depth array")
            for d in data:
                encode_depth(d)
            ratios = z["depth_valid_ratio"]
            require(ratios.shape == (n,) and np.all((ratios >= 0.1) & (ratios <= 1)), "bad depth ratios")
            result["min_valid"] = round(float(ratios.min()), 4)
            result["depth_rgb_abs_stamp_ms_p95"] = round(
                float(np.percentile(np.abs(ts - z[RGB[0] + "_stamp_ns"]), 95) / 1e6), 3
            )
        else:
            require(data.shape == (n, 224, 224, 3) and data.dtype == np.uint8, "bad RGB " + k)
    return result


def episodes(folder):
    paths = sorted(Path(folder).glob("*.npz"))
    require(paths, "no NPZ files in " + str(folder))
    seen = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            digest = z["source_sha256"].item()
            require(
                isinstance(digest, str) and len(digest) == 64 and digest not in seen,
                "invalid or duplicate source " + str(path),
            )
            seen.add(digest)
            require(z["schema"].item() == SCHEMA, "incompatible data " + str(path))
            yield path, z


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    reports = [validate(z, p.name) for p, z in episodes(args.folder)]
    print(json.dumps(reports, ensure_ascii=False, indent=2))
