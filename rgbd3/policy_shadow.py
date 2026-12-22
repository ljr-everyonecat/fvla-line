"""Pair one frozen policy's raw axial forecasts with the requested feedback velocity.

Diagnostic on held-out observations, no robot and no counterfactual measured forces.
"""

import argparse
import json
from pathlib import Path
import numpy as np

from force_scan import _tool_axis, axial_delta
from force_lab import bench_config, save_csv, DT
from probe_fk import RightProbeFK


def compare(policy, observation, fk, bias_n, cfg):
    if "actions" in observation or np.asarray(observation["observation.force_valid"]).item() is not True:
        raise ValueError("unexpected labels or invalid force")
    q = observation["observation.state"]
    now = fk(q)
    axis = _tool_axis(now.quaternion_xyzw)
    wrench = observation["observation.force"]
    f = -float(axis @ wrench[:3]) - bias_n
    chunk = np.asarray(policy.predict(observation))
    if chunk.shape != (10, 7) or not np.isfinite(chunk).all():
        raise ValueError("invalid prediction")
    candidate = fk(chunk[0])
    delta = (np.array(candidate.position_m) - now.position_m) * 1000
    raw = float(delta @ axis)
    try:
        speed = axial_delta(cfg, f, DT) * 1000 / DT
        if f < cfg.contact_off_n:
            speed = None
    except ValueError:
        speed = None
    return dict(
        pressure_n=f,
        raw_first_axial_mm=raw,
        tangent_mm=float(np.linalg.norm(delta - raw * axis)),
        feedback_velocity_mm_s=speed,
        opposite=bool(raw * speed < 0) if speed is not None else None,
    )


def main():
    from evaluate_depth import ReadOnlyPolicy
    from inspect_packs import validate, FIELDS
    from force_qc import samples, assess
    from recording import sha256

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("episode", type=Path)
    ap.add_argument("run", type=Path)
    ap.add_argument("recording", type=Path)
    ap.add_argument("kinematics", type=Path)
    ap.add_argument("--hover", nargs=2, type=float, required=True)
    ap.add_argument("--sweep", nargs=2, type=float, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    fk = RightProbeFK(json.loads(a.kinematics.read_text()))
    with np.load(a.episode, allow_pickle=False) as z:
        validate(z, a.episode.name)
        digest = z["source_sha256"].item()
        if z["split"].item() not in ("val", "test") or digest in json.loads(
            (a.run / "training_sources.json").read_text()
        ):
            raise ValueError("need unseen held-out data")
        (bag,) = a.recording.glob("*.mcap")
        if sha256(bag) != digest:
            raise ValueError("recording mismatch")
        qc = assess(samples(a.recording), a.hover, a.sweep)
        if qc["review"] or not qc["pressure_fraction_pass"]:
            raise ValueError(f"resolve demonstration quality first: {qc['review']}")
        times = z["bag_t_s"]
        if len(times) != len(z["arm_log_ns"]) or not np.all(np.diff(times) > 0):
            raise ValueError("invalid bag timestamps")
        ix = np.flatnonzero((times >= a.sweep[0]) & (times < a.sweep[1]))
        if len(ix) < 2 or times[ix[0]] - a.sweep[0] > 0.16 or a.sweep[1] - times[ix[-1]] > 0.16:
            raise ValueError("incomplete sweep")
        data = {k: z[k] for k in FIELDS}
        prompt = z["prompt"].item()
    model = ReadOnlyPolicy(a.run)
    cfg = bench_config()
    rows = []
    for j in ix:
        obs = dict(prompt=prompt, **{k: v[j] for k, v in data.items()})
        rows.append(dict(bag_s=times[j], **compare(model, obs, fk, qc["baseline_n"], cfg)))
    a.out.mkdir(parents=True, exist_ok=False)
    save_csv(a.out / "paired.csv", rows)
    report = dict(
        mode="policy_direction_only",
        motions=0,
        source=digest,
        checkpoint=(a.run / "checkpoint.txt").read_text().strip(),
        observations=len(rows),
        opposed=sum(r["opposite"] is True for r in rows),
        blocked=sum(r["opposite"] is None for r in rows),
        closed_loop_verified=False,
    )
    (a.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report)


if __name__ == "__main__":
    main()
