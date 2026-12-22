"""Read-only right-arm forward kinematics in the recorded RealBot01 TCP frame."""

import numpy as np

from force_scan import Pose


def rotation(axis, angle):
    result = np.eye(4)
    i, j = (axis + 1) % 3, (axis + 2) % 3
    result[i, i] = result[j, j] = np.cos(angle)
    result[j, i] = np.sin(angle)
    result[i, j] = -result[j, i]
    return result


def translation(x, y, z):
    result = np.eye(4)
    result[:3, 3] = (x, y, z)
    return result


def controller_pose(values):
    x, y, z, rx, ry, rz = values
    return (
        translation(x * 1e-6, y * 1e-6, z * 1e-6)
        @ rotation(2, rz * 1e-3)
        @ rotation(1, ry * 1e-3)
        @ rotation(0, rx * 1e-3)
    )


def quaternion_xyzw(r):
    skew = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    trace = np.trace(r)
    matrix = np.empty((4, 4))
    matrix[:3, :3] = r + r.T - trace * np.eye(3)
    matrix[:3, 3] = matrix[3, :3] = skew
    matrix[3, 3] = trace
    return np.linalg.eigh(matrix)[1][:, -1]


class RightProbeFK:
    def __init__(self, snapshot):
        dh = snapshot["get_DH_data"]
        tool = snapshot["get_current_tool_frame"]
        work = snapshot["get_current_work_frame"]
        if tool["tool_name"] != "US" or work["frame_name"] != "Base":
            raise ValueError("This forward-kinematics adapter was verified for US and recorded Base")
        if tool["pose"] != [0, 0, 123800, 0, 0, 0] or work["pose"] != [0, 0, 0, 0, -1571, 0]:
            raise ValueError("Expected calibrated 130 mm US setup and archived work frame")
        rows = np.asarray([dh[f"joint_{index}"] for index in range(1, 9)], dtype=float)
        if rows.shape != (8, 4) or not np.isfinite(rows).all():
            raise ValueError("Expected seven moving DH rows and the controller's fixed flange row")
        rows *= np.array([np.pi / 180000, 1e-6, 1e-6, np.pi / 180000])
        self._fixed = tuple(translation(a, 0, 0) @ rotation(0, alpha) for alpha, a, _, _ in rows)
        self._d = rows[:, 2]
        self._offset = rows[:, 3]
        self._tool = controller_pose(tool["pose"])

    def matrix(self, joints):
        q = np.asarray(joints, dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError("Expected seven finite right-arm angles in radians")
        result = np.eye(4)
        for fixed, theta, distance in zip(self._fixed, np.r_[q, 0.0] + self._offset, self._d, strict=True):
            result = result @ fixed @ rotation(2, theta) @ translation(0, 0, distance)
        return result @ self._tool

    def __call__(self, joints):
        result = self.matrix(joints)
        return Pose(tuple(result[:3, 3]), tuple(quaternion_xyzw(result[:3, :3])))


def pose_error(modeled, reference_position, reference_quaternion):
    ref = np.asarray(reference_quaternion, dtype=float)
    ref = ref / np.linalg.norm(ref)
    position = 1000 * np.linalg.norm(np.asarray(modeled.position_m) - reference_position)
    angle = 2 * np.arccos(np.clip(abs(np.dot(modeled.quaternion_xyzw, ref)), 0, 1))
    return position, np.rad2deg(angle)


def audit(snapshot, directory):
    """Compare reconstructed seven-axis pose to the recorded right-arm TCP."""
    import recording as r

    fk = RightProbeFK(snapshot)
    (bag,) = directory.glob("*.mcap")
    r.check_mcap_boundaries(bag)
    errors = []
    with bag.open("rb") as stream:
        reader = r.make_reader(stream, validate_crcs=True, decoder_factories=[r.DecoderFactory()])
        for _, _, raw, msg in reader.iter_decoded_messages(topics=[r.ARM_TOPIC]):
            arm = r.parse_arm(msg, raw.log_time)
            q = msg.pose.orientation
            errors.append(pose_error(fk(arm.joints), arm.position, (q.x, q.y, q.z, q.w)))
    if not errors or not np.isfinite(errors).all():
        raise ValueError("missing or invalid kinematics samples")
    return dict(
        samples=len(errors),
        p95_mm_deg=np.percentile(errors, 95, axis=0).tolist(),
        max_mm_deg=np.max(errors, axis=0).tolist(),
    )
