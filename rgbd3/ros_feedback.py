"""Optional read-only ROS2 dependencies. Imported only for robot snapshots."""

import math
import time
from dataclasses import dataclass
import cv2
import numpy as np
import rclpy as rclpy
from rclpy.executors import SingleThreadedExecutor as SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data as qos_profile_sensor_data
from rm_robot_interfaces.msg import ArmSlaveData as ArmSlaveData
from sensor_msgs.msg import CompressedImage as CompressedImage

ARM_TOPIC = "/mcap/slave_arm_right"


JOINTS = tuple(f"joint{i}" for i in range(1, 8))


IMAGE_SIZE = 224


@dataclass(frozen=True)
class ArmFeedback:
    source_ns: int
    arrival_ns: int
    state_rad: tuple
    wrench_si: tuple
    tcp_mm: tuple
    moment_nm: tuple
    quaternion_xyzw: tuple
    wrench_ns: int

    @property
    def joint_mdeg(self):
        return tuple(round(math.degrees(value) * 1000) for value in self.state_rad)

    @property
    def force_n(self):
        return self.wrench_si[:3]

    @property
    def tool_axis(self):
        x, y, z, w = self.quaternion_xyzw
        return (2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y))


def stamp_ns(header):
    return header.stamp.sec * 10**9 + header.stamp.nanosec


def to_model_rgb(encoded):
    bgr = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Cannot decode the current JPEG")
    height, width = bgr.shape[:2]
    factor = IMAGE_SIZE / max(height, width)
    height, width = round(height * factor), round(width * factor)
    resized = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    image = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    x, y = (IMAGE_SIZE - width) // 2, (IMAGE_SIZE - height) // 2
    image[y : y + height, x : x + width] = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return image


class LiveObservation:
    def right_arm(self, msg):
        stamp = stamp_ns(msg.header)
        wrench = msg.wrench_stamped
        if (
            stamp <= 0
            or wrench.header.frame_id != "right"
            or not 0 <= stamp - stamp_ns(wrench.header) <= 20_000_000
        ):
            return
        names = msg.joint_state.name
        if len(names) != 7 or set(names) != set(JOINTS) or len(msg.joint_state.position) != 7:
            return
        joints = dict(zip(names, msg.joint_state.position, strict=True))
        state = tuple(joints[name] for name in JOINTS)
        f, t = wrench.wrench.force, wrench.wrench.torque
        force = tuple(value / 1000 for value in (f.x, f.y, f.z, t.x, t.y, t.z))
        moment = tuple(value / 1000 for value in (t.x, t.y, t.z))
        pos = msg.pose.position
        xyz = tuple(value * 1000 for value in (pos.x, pos.y, pos.z))
        orientation = msg.pose.orientation
        quaternion = (orientation.x, orientation.y, orientation.z, orientation.w)
        values = (*state, *force, *moment, *xyz, *quaternion)
        if all(math.isfinite(value) for value in values):
            sample = ArmFeedback(
                stamp, time.time_ns(), state, force, xyz, moment, quaternion, stamp_ns(wrench.header)
            )
            with self.updated:
                if self.arm and stamp <= self.arm[-1].source_ns:
                    return
                self.arm.append(sample)
                self.updated.notify()
