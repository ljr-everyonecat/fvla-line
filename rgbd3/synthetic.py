"""Tiny synthetic ROS2 MCAP for file-format checks only. No recorded data required."""

import json
import subprocess
import cv2
import numpy as np
from mcap_ros2.writer import Writer, CompressionType
from rgbd import CAMERA_TOPICS, KEY, RGB


def make_bag(path, with_depth=True):
    frame = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=96x64",
            "-frames:v",
            "1",
            "-c:v",
            "libx265",
            "-x265-params",
            "pools=none:log-level=error",
            "-f",
            "hevc",
            "-",
        ]
    )
    rgb = cv2.imencode(".jpg", np.full((64, 96, 3), 80, np.uint8))[1].tobytes()
    depth = cv2.imencode(".png", np.full((64, 96), 800, np.uint16))[1].tobytes()
    writer = Writer(str(path), compression=CompressionType.NONE)

    def schema(name, fields, **parts):
        for k, v in parts.items():
            fields += "\n" + "=" * 80 + "\nMSG: demo/" + k + "\n" + v
        return writer.register_msgdef("demo/msg/" + name, fields + "\n")

    headers = dict(Header="demo/Time stamp\nstring frame_id", Time="int32 sec\nuint32 nanosec")
    image = schema("Image", "demo/Header header\nstring format\nuint8[] data", **headers)
    wrist = schema(
        "HEVC", "demo/Header header\nstring encoding\nuint32 width\nuint32 height\nuint8[] data", **headers
    )
    cmd = schema("Command", "string data")
    v = "float64 x\nfloat64 y\nfloat64 z"
    arm = schema(
        "Arm",
        "demo/Header header\ndemo/Joints joint_state\ndemo/WrenchStamped wrench_stamped\ndemo/Pose pose",
        **headers,
        Joints="string[] name\nfloat64[] position",
        WrenchStamped="demo/Header header\ndemo/Wrench wrench",
        Wrench="demo/Vec force\ndemo/Vec torque",
        Pose="demo/Vec position\ndemo/Quat orientation",
        Vec=v,
        Quat=v + "\nfloat64 w",
    )
    zero = dict(x=0.0, y=0.0, z=0.0)
    for i in range(320):
        t = 1000000000 + 5000000 * i
        h = dict(stamp=dict(sec=t // 10**9, nanosec=t % 10**9), frame_id="right")
        if i % 4 == 0:
            writer.write_message(CAMERA_TOPICS[RGB[0]], image, dict(header=h, format="jpeg", data=rgb), t)
            if with_depth:
                writer.write_message(
                    CAMERA_TOPICS[KEY], image, dict(header=h, format="16UC1; compressedDepth", data=depth), t
                )
            writer.write_message(
                CAMERA_TOPICS[RGB[1]],
                wrist,
                dict(header=h, width=96, height=64, encoding="hevc", data=frame),
                t,
            )
        writer.write_message(
            "/mcap/slave_arm_right",
            arm,
            dict(
                header=h,
                joint_state=dict(name=["joint" + str(k) for k in range(1, 8)], position=[0.0] * 7),
                wrench_stamped=dict(header=h, wrench=dict(force=dict(zero, z=-5000.0), torque=zero)),
                pose=dict(position=zero, orientation=dict(zero, w=1.0)),
            ),
            t + 1,
        )
        if i % 2 == 0:
            writer.write_message(
                "/robot_master/cmd", cmd, dict(data=json.dumps({"arm_right": {"position": [i] * 7}})), t + 2
            )
    writer.finish()
