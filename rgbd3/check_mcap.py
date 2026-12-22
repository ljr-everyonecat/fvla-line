#!/usr/bin/env python3
"""Read-only, batch RealBot01 recording quality checks."""

import argparse
from bisect import bisect_right
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import re
import shutil
from struct import error as StructError
import subprocess
import sys
import tempfile
import zlib

import cv2
from mcap.exceptions import McapError
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory, McapROS2DecodeError
import numpy as np
import yaml

from convert_mcap import (
    CameraStream,
    JOINTS,
    POSITION_PATTERN,
    check_mcap_boundaries,
    source_files,
    stamp_ns,
    xyz,
)
from depth_export import decode_depth, valid_depth
from force_scan import Pose, _pose_arrays, _tool_axis

NS = 1_000_000_000
IMAGE_KINDS = {"rgb", "hevc", "depth"}
# ffmpeg showinfo's first plane is video-range luma for these wrist streams.
VIDEO_STATS = re.compile(r"mean:\[(\d+).*?\]\s+stdev:\[([\d.]+)")
PROFILE_PATH = Path(__file__).with_name("profiles.json")
TASK_CHOICES = {"generic", "press", "scan"}


@dataclass
class Issue:
    level: str
    stream: str
    reason: str
    start_s: float | None = None
    end_s: float | None = None


@dataclass
class Series:
    name: str
    kind: str
    topic: str
    options: dict
    seen: int = 0
    faults: Counter = field(default_factory=Counter)
    first_fault: dict = field(default_factory=dict)
    logs: list = field(default_factory=list)
    stamps: list = field(default_factory=list)
    quality: list = field(default_factory=list)
    signatures: list = field(default_factory=list)
    shapes: set = field(default_factory=set)
    joints: list = field(default_factory=list)
    wrench: list = field(default_factory=list)
    wrench_stamps: list = field(default_factory=list)
    positions: list = field(default_factory=list)
    axial: list = field(default_factory=list)
    targets: list = field(default_factory=list)

    def add(self, log, stamp=0):
        self.logs.append(log)
        self.stamps.append(stamp or 0)

    def fault(self, reason, log):
        self.faults[reason] += 1
        self.first_fault.setdefault(reason, log)


class Review:
    def __init__(self, folder, title):
        self.folder = folder
        self.title = title
        self.origin = None
        self.end = None
        self.issues = []
        self.stats = {}

    def relative(self, log):
        return None if log is None or self.origin is None else round((int(log) - self.origin) / NS, 3)

    def add(self, level, stream, reason, start=None, end=None):
        self.issues.append(Issue(level, stream, reason, self.relative(start), self.relative(end)))

    def result(self):
        levels = {issue.level for issue in self.issues}
        verdict = next((v for v in ("检查未完成", "不通过", "需复核") if v in levels), "通过")
        return {
            "path": str(self.folder),
            "profile": self.title,
            "verdict": verdict,
            "duration_s": self.relative(self.end),
            "checks": self.stats,
            "issues": [asdict(issue) for issue in self.issues],
        }


def read_profile(name, config):
    profiles = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
    profile = {**profiles["defaults"], **profiles["profiles"][name]}
    if config:
        custom = json.loads(config.read_text(encoding="utf-8"))
        if not isinstance(custom, dict) or set(custom) - set(profile):
            raise ValueError("自定义配置需为对象，且只能覆盖 profiles.json 中的已知参数")
        profile.update(custom)
    if (
        profile["task"] not in TASK_CHOICES
        or not isinstance(profile["streams"], dict)
        or not profile["streams"]
    ):
        raise ValueError("无效的 task 或 streams 配置")
    for key, value in profile.items():
        if key in {"streams", "title", "task", "reference_arm"}:
            continue
        if key == "peak_force_review_n" and value is None:
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} 需要为正数")
    if not 0 < profile["min_depth_valid_fraction"] <= 1:
        raise ValueError("min_depth_valid_fraction 应介于 0 和 1")
    if profile["review_alignment_coverage"] > 1 or profile["training_hz"] > 1000:
        raise ValueError("review_alignment_coverage 不得超过 1，training_hz 不得超过 1000")
    if profile["release_n"] >= profile["contact_n"]:
        raise ValueError("release_n 必须小于 contact_n")
    for name, spec in profile["streams"].items():
        if (
            not isinstance(spec, dict)
            or spec.get("kind") not in IMAGE_KINDS | {"arm", "target"}
            or not isinstance(spec.get("topic"), str)
            or not spec["topic"].startswith("/")
        ):
            raise ValueError(f"流 {name} 的 topic 或 kind 无效")
        if spec["kind"] in {"arm", "target"} and spec.get("side") not in {"left", "right"}:
            raise ValueError(f"流 {name} 必须指定 left 或 right")
        if "age_ms" in spec and (
            type(spec["age_ms"]) not in (int, float)
            or not math.isfinite(spec["age_ms"])
            or spec["age_ms"] <= 0
        ):
            raise ValueError(f"流 {name} 的 age_ms 需要为正数")
    reference = profile["streams"].get(profile["reference_arm"])
    if (
        profile["reference_arm"] is not None
        and (not reference or reference["kind"] != "arm")
        or profile["task"] != "generic"
        and not reference
    ):
        raise ValueError("reference_arm 必须指向 streams 中的 arm 流；generic 可设为 null")
    return profile


def inspect_layout(folder):
    if not folder.is_dir():
        raise ValueError("请选择上一级时间戳目录")
    bag = folder
    if not (bag / "metadata.yaml").is_file() and (folder / "bag" / "metadata.yaml").is_file():
        bag = folder / "bag"
    metadata_file = bag / "metadata.yaml"
    if not metadata_file.is_file():
        raise ValueError("缺少 metadata.yaml，可能尚未保存或复制完整")
    with metadata_file.open(encoding="utf-8") as stream:
        info = yaml.safe_load(stream)["rosbag2_bagfile_information"]
    if info["storage_identifier"].lower() != "mcap":
        raise ValueError("metadata.yaml 指向的存储格式不是 MCAP")
    files = source_files(bag)
    expected = info["relative_file_paths"]
    if (
        not isinstance(expected, list)
        or len(expected) != len(files)
        or set(expected) != {path.name for path in files}
    ):
        raise ValueError("metadata.yaml 列出的 MCAP 分卷与目录文件不符")
    if len(files) == 1 and (match := re.search(r"_(\d+)$", files[0].stem)) and int(match[1]) != 0:
        raise ValueError("单个 MCAP 卷的编号不为 0，请检查是否缺卷")
    for file in files:
        check_mcap_boundaries(file)
    counts = Counter()
    for entry in info["topics_with_message_count"]:
        counts[entry["topic_metadata"]["name"]] += entry["message_count"]
    return files, int(info["message_count"]), counts


def add_pixels(series, message, log):
    payload = bytes(message.data)
    if series.kind == "depth":
        image, encoding, _ = decode_depth(message)
        validity = valid_depth(image, encoding, np)
        valid = float(np.count_nonzero(validity) / image.size)
        h, w = image.shape
        center = validity[h // 4 : max(h // 4 + 1, 3 * h // 4), w // 4 : max(w // 4 + 1, 3 * w // 4)]
        factor = 1000 if encoding == "32FC1" else 1
        middle = float(np.median(image[validity]) * factor) if valid else None
        series.quality.append((valid, float(center.mean()), middle))
        series.shapes.add((w, h, encoding))
    else:
        image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None or not image.size:
            raise ValueError("胸部 RGB 图像无法解码")
        h, w = image.shape
        reduced = cv2.resize(image, (64, 48), interpolation=cv2.INTER_AREA)
        series.quality.append((float(reduced.mean()), float(reduced.std())))
        series.shapes.add((w, h))
    series.signatures.append(zlib.crc32(payload))
    series.add(log, stamp_ns(message.header))


def add_arm(series, message, log):
    joint_state = message.joint_state
    joints = dict(zip(joint_state.name, joint_state.position, strict=True))
    if len(joint_state.name) != len(JOINTS) or set(joints) != set(JOINTS):
        raise ValueError("无法识别完整的 joint1–joint7")
    angles = np.array([joints[key] for key in JOINTS])
    if not np.isfinite(angles).all():
        raise ValueError("关节反馈含非有限值")
    pose, wrench = message.pose, message.wrench_stamped
    position, quaternion = _pose_arrays(
        Pose(tuple(xyz(pose.position)), (*xyz(pose.orientation), pose.orientation.w))
    )
    raw = np.array((*xyz(wrench.wrench.force), *xyz(wrench.wrench.torque)))
    if not np.isfinite(raw).all():
        raise ValueError("六维力含非有限值")
    if wrench.header.frame_id != series.options["side"]:
        raise ValueError(f"六维力参考系为 {wrench.header.frame_id!r}，与配置臂侧不符")
    values = raw / 1000.0
    series.add(log, stamp_ns(message.header))
    series.joints.append(angles)
    series.positions.append(position)
    series.wrench.append(values)
    series.wrench_stamps.append(stamp_ns(wrench.header))
    series.axial.append(float(-values[:3] @ _tool_axis(quaternion)))


def add_target(series, message, log):
    data = json.loads(message.data)
    if not isinstance(data, dict):
        raise ValueError("指令的 JSON 根不是对象")
    arm = data.get(f"arm_{series.options['side']}")
    if arm is None:
        return
    values = arm.get("position") if isinstance(arm, dict) else None
    if (
        not isinstance(values, list)
        or len(values) != len(JOINTS)
        or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
    ):
        raise ValueError("指令含所选机械臂字段，但缺少有效七轴目标")
    series.add(log)
    series.targets.append(values)


def decode_wrist(series, camera, ffmpeg, review):
    if not camera.offsets:
        return
    log_file = camera.raw.with_suffix(".decode.log")
    with log_file.open("wb") as stderr:
        run = subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-hide_banner",
                "-nostats",
                "-v",
                "info",
                "-xerror",
                "-threads",
                "2",
                "-f",
                "hevc",
                "-i",
                str(camera.raw),
                "-vf",
                "showinfo",
                "-vsync",
                "0",
                "-f",
                "null",
                "-",
            ],
            stdout=subprocess.DEVNULL,
            stderr=stderr,
        )
    mapped = {}
    by_frame = {}
    raw_size = camera.raw.stat().st_size
    last_error = ""
    with log_file.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            # Recent ffmpeg showinfo has dropped pos. Save luma by decoded
            # frame and accept it only with an independently verified packet map.
            frame = re.search(r"\bn:\s*(\d+)\s+pts:", line)
            brightness = VIDEO_STATS.search(line)
            if frame and brightness:
                by_frame[int(frame[1])] = (
                    max(0.0, (float(brightness[1]) - 16) * 255 / 219),
                    float(brightness[2]),
                )
            if match := POSITION_PATTERN.search(line):
                pos = int(match[1])
                index = bisect_right(camera.offsets, pos) - 1
                brightness = VIDEO_STATS.search(line)
                if index < 0 or pos >= raw_size or index in mapped or not brightness:
                    continue
                mapped[index] = (max(0.0, (float(brightness[1]) - 16) * 255 / 219), float(brightness[2]))
            elif "error" in line.lower() or "invalid" in line.lower():
                last_error = line.strip()[:160]
    if (
        not mapped
        and run.returncode == 0
        and shutil.which("ffprobe")
        and set(by_frame) == set(range(len(camera.offsets)))
    ):
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-threads",
                "2",
                "-f",
                "hevc",
                "-show_frames",
                "-show_entries",
                "frame=pkt_pos",
                "-of",
                "json",
                str(camera.raw),
            ],
            capture_output=True,
        )
        if result.returncode == 0 and not result.stderr:
            positions = [int(row.get("pkt_pos", -1)) for row in json.loads(result.stdout).get("frames", [])]
            if len(positions) == len(camera.offsets) and all(
                pos - off in (0, 1) and bisect_right(camera.offsets, pos) - 1 == i
                for i, (pos, off) in enumerate(zip(positions, camera.offsets))
            ):
                mapped = by_frame
    series.shapes.add(camera.dimensions)
    missing = [i for i in range(len(camera.offsets)) if i not in mapped]
    if missing or run.returncode:
        start = camera.samples[missing[0]][1] if missing else camera.samples[0][1]
        review.add(
            "不通过",
            series.name,
            f"H.265 解码或逐帧映射失败，确认 {len(mapped)}/{len(camera.offsets)} 帧"
            + (f"（{last_error}）" if last_error else ""),
            start,
        )
    for i in sorted(mapped):
        stamp, log = camera.samples[i]
        series.add(log, stamp)
        series.quality.append(mapped[i])


def read_messages(files, streams, scratch, review):
    by_topic = {}
    for stream in streams.values():
        by_topic.setdefault(stream.topic, []).append(stream)
    counts = Counter()
    with ExitStack() as handles:
        cameras = {}
        for s in streams.values():
            if s.kind == "hevc":
                camera = CameraStream(scratch / f"view-{len(cameras)}.hevc")
                cameras[s.name] = camera, handles.enter_context(camera.raw.open("wb"))
        for path in files:
            with path.open("rb") as file:
                reader = make_reader(file, validate_crcs=True)
                factory = DecoderFactory()
                for schema, channel, message in reader.iter_messages(log_time_order=False):
                    log = message.log_time
                    review.origin = log if review.origin is None else min(review.origin, log)
                    review.end = log if review.end is None else max(review.end, log)
                    counts[channel.topic] += 1
                    if channel.topic not in by_topic:
                        continue
                    selected = by_topic[channel.topic]
                    try:
                        decode = factory.decoder_for(channel.message_encoding, schema)
                        if decode is None:
                            raise ValueError("缺少可读取的 ROS 2 消息结构")
                        record = decode(message.data)
                    except (
                        ValueError,
                        McapROS2DecodeError,
                        StructError,
                        EOFError,
                        AttributeError,
                        AssertionError,
                    ) as exc:
                        for s in selected:
                            s.seen += 1
                            s.fault(f"消息反序列化失败（{type(exc).__name__}）", log)
                        continue
                    for s in selected:
                        s.seen += 1
                        try:
                            if s.kind in {"rgb", "depth"}:
                                add_pixels(s, record, log)
                            elif s.kind == "arm":
                                add_arm(s, record, log)
                            elif s.kind == "target":
                                add_target(s, record, log)
                            else:
                                camera, output = cameras[s.name]
                                camera.add(output, record, log)
                                s.signatures.append(zlib.crc32(bytes(record.data)))
                        except (ValueError, TypeError, IndexError, AttributeError, cv2.error) as exc:
                            s.fault(str(exc).splitlines()[0][:180] if str(exc) else type(exc).__name__, log)
        for camera, output in cameras.values():
            output.flush()
        for name, (camera, _) in cameras.items():
            decode_wrist(streams[name], camera, shutil.which("ffmpeg"), review)
    return counts


def spans(mask, stamps, length_s=0.0):
    transitions = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [(a, b - 1) for a, b in transitions.reshape(-1, 2) if (stamps[b - 1] - stamps[a]) / NS >= length_s]


def warn_spans(review, stream, mask, times, message, min_s=0.15):
    ranges = spans(mask, times, min_s)
    for start, end in ranges[:3]:
        review.add("需复核", stream, message, times[start], times[end])
    if len(ranges) > 3:
        review.add("需复核", stream, f"另有 {len(ranges) - 3} 处同类区间")


def check_stream(series, review, profile):
    stats = {"topic": series.topic, "messages": series.seen, "usable": len(series.logs)}
    review.stats[series.name] = stats
    if len(series.logs) < 2:
        review.add("不通过", series.name, f"需要至少两条有效数据，实得 {len(series.logs)}（{series.topic}）")
    for reason, count in series.faults.most_common(3):
        level = "需复核" if series.kind == "target" and len(series.logs) >= 2 else "不通过"
        review.add(level, series.name, f"{count} 条异常：{reason}", series.first_fault[reason])
    if len(series.faults) > 3:
        review.add(level, series.name, f"还有 {len(series.faults) - 3} 类异常")
    if len(series.logs) < 2:
        return
    times = np.asarray(series.logs, dtype=np.int64)
    gaps = np.diff(times)
    stats["recorded_max_gap_ms"] = round(float(gaps.max()) / 1e6, 2)
    stats["approx_hz"] = (
        round(float((len(times) - 1) * NS / (times.max() - times.min())), 2) if np.ptp(times) else None
    )
    if len(series.shapes) > 1:
        review.add("不通过", series.name, "图像尺寸或编码中途改变")
    if series.kind != "target":
        max_gap = (profile["camera_gap_ms"] if series.kind in IMAGE_KINDS else profile["arm_gap_ms"]) * 1e6
        if largest := np.flatnonzero(gaps > max_gap).size:
            index = int(gaps.argmax())
            review.add(
                "需复核",
                series.name,
                f"{largest} 处录制间隔超出配置，最长 {gaps[index] / 1e6:.1f} ms",
                times[index],
                times[index + 1],
            )
        headers = np.asarray(series.stamps, dtype=np.int64)
        invalid = np.r_[False, np.diff(headers) <= 0] | (headers <= 0)
        if np.any(invalid):
            idx = int(np.flatnonzero(invalid)[0])
            review.add("需复核", series.name, f"{invalid.sum()} 个消息头时间为零、重复或倒序", times[idx])
        if (headers > 0).all():
            stats["record_minus_header_median_ms"] = round(float(np.median(times - headers)) / 1e6, 2)
    if np.any(gaps < 0):
        review.add(
            "需复核", series.name, "MCAP 写入顺序中出现倒序时间", times[np.flatnonzero(gaps < 0)[0] + 1]
        )
    if series.kind == "depth":
        ratio, mid_ratio = np.asarray([q[:2] for q in series.quality]).T
        depths = [q[2] for q in series.quality if q[2] is not None]
        stats.update(
            depth_valid_median=float(np.median(ratio)),
            center_valid_median=float(np.median(mid_ratio)),
            frame_median_depth_mm=float(np.median(depths)) if depths else None,
        )
        if not np.any(ratio > 0):
            review.add(
                "不通过", series.name, "全部深度帧无有效像素（零、饱和值或非有限值）", times[0], times[-1]
            )
        else:
            empty = np.flatnonzero(ratio == 0)
            if empty.size:
                review.add(
                    "需复核", series.name, f"{empty.size} 帧没有有效深度，标出首个空帧", times[empty[0]]
                )
            limit = profile["min_depth_valid_fraction"]
            warn_spans(
                review, series.name, mid_ratio < limit, times, f"中央区域有效深度像素占比连续低于 {limit:.0%}"
            )
    elif series.kind in IMAGE_KINDS:
        brightness, contrast = np.asarray(series.quality).T
        blank = ((brightness < 8) | (brightness > 248)) & (contrast < 2.5)
        if blank.all():
            review.add("不通过", series.name, "全段近全黑或近全白", times[0], times[-1])
        elif blank.any():
            warn_spans(review, series.name, blank, times, "画面连续接近全黑或全白")
    elif series.kind == "arm":
        wrench_stamps = np.asarray(series.wrench_stamps)
        invalid = (wrench_stamps <= 0) | np.r_[False, np.diff(wrench_stamps) <= 0]
        if np.any(invalid):
            review.add(
                "需复核", series.name, "六维力消息时间为零、重复或倒序", times[np.flatnonzero(invalid)[0]]
            )
        stats["wrench_joint_source_skew_p95_ms"] = float(
            np.percentile(np.abs(wrench_stamps - series.stamps), 95) / 1e6
        )
        if not np.any(series.wrench):
            review.add("需复核", series.name, "六维力六轴全程为零，检查传感器反馈", times[0], times[-1])
    elif series.kind == "target" and np.ptp(np.asarray(series.targets), axis=0).max() == 0:
        review.add(
            "需复核", series.name, "七轴目标全段保持同一姿态，检查是否录到了遥操作目标", times[0], times[-1]
        )
    if len(series.signatures) == len(times):
        repeated = np.r_[False, np.diff(np.asarray(series.signatures, dtype=np.int64)) == 0]
        warn_spans(
            review, series.name, repeated, times, "连续载荷完全相同，检查是否卡帧", profile["freeze_s"]
        )


def task_checks(profile, arm, review):
    times = np.asarray(arm.logs, dtype=np.int64)
    if times.size < 3 or np.any(np.diff(times) <= 0):
        if profile["task"] != "generic":
            review.add("需复核", "任务", "关节与力数据不足或时间异常，无法检查动作阶段")
        return None
    if profile["task"] == "generic":
        return None
    positions = np.vstack(arm.positions)
    axial = np.asarray(arm.axial)
    window = int(round(0.1 * NS / np.median(np.diff(times)))) | 1
    window = max(1, min(window, len(times) - (len(times) % 2 == 0), 101))
    padded = np.pad(axial, window // 2, mode="edge")
    filtered = np.median(np.lib.stride_tricks.sliding_window_view(padded, window), axis=1)
    initial = times <= times[0] + 0.5 * NS
    baseline = float(np.median(filtered[initial]))
    summary = {"initial_axial_median_n": round(baseline, 3), "peak_axial_n": round(float(filtered.max()), 3)}
    review.stats["task"] = summary
    peak_limit = profile["peak_force_review_n"]
    if peak_limit is not None and filtered.max() > peak_limit:
        peak = int(filtered.argmax())
        review.add(
            "需复核",
            "接触力",
            f"滤波后轴向力峰值 {filtered[peak]:.2f} N，超过该任务的 {peak_limit:g} N 复核阈值",
            times[peak],
        )
    contacts = spans(filtered >= profile["contact_n"], times, profile["min_contact_s"])
    summary["contact_intervals_s"] = [
        [review.relative(times[a]), review.relative(times[b])] for a, b in contacts
    ]
    if abs(baseline) > profile["release_n"]:
        review.add(
            "需复核",
            "任务",
            "起点轴向力偏离悬空区间，检查探头起始接触或力基线",
            times[0],
            times[np.flatnonzero(initial)[-1]],
        )
    if not contacts:
        if abs(baseline) <= profile["release_n"] and np.any(arm.wrench):
            review.add(
                "不通过",
                "任务",
                f"没有达到 {profile['contact_n']:g} N × {profile['min_contact_s']:g} 秒的持续接触",
                times[0],
                times[-1],
            )
        else:
            review.add(
                "需复核", "任务", "没有检测到持续接触，请核对力方向、基线和录制画面", times[0], times[-1]
            )
        return None
    start, end = contacts[0][0], contacts[-1][1]
    if len(contacts) > 1:
        for a, b in contacts[1:4]:
            review.add(
                "需复核",
                "任务",
                "再次检测到持续接触，确认是重新按下、暂时卸力还是数据间断",
                times[a],
                times[b],
            )
    active_start = max(times[0], times[start] - int(profile["pre_contact_s"] * NS))
    active_end = times[-1]
    if profile["task"] == "scan":
        review.add(
            "需复核", "扫查路径", "核对目标区域、覆盖和轨迹方向；力信号已检查", times[start], times[end]
        )
        return active_start, active_end
    if times[start] - times[0] < profile["pre_contact_s"] * NS:
        review.add("需复核", "点按", "接触前的悬空准备段偏短，检查是否完整记录接近", times[0], times[start])
    if np.ptp(positions, axis=0).max() < profile["lift_distance_mm"] / 1000:
        review.add("不通过", "点按", "探头位姿全段几乎未动，未录到完整的接近与抬离", times[0], times[-1])
    release = spans(
        (filtered <= profile["release_n"]) & (np.arange(times.size) > end), times, profile["min_release_s"]
    )
    if not release:
        if filtered[-1] >= profile["contact_n"]:
            review.add("不通过", "抬离", "录制结束时仍达到接触力阈值，没有持续卸载", times[end], times[-1])
        else:
            review.add(
                "需复核", "抬离", "末段未见足够长的卸载平台，回看是否抬离后立即停录", times[end], times[-1]
            )
    else:
        released_at = release[0][0]
        end_mask = times >= times[-1] - int(profile["min_release_s"] * NS)
        delta = float(np.linalg.norm(np.median(positions[end_mask], axis=0) - positions[end]))
        summary.update(
            release_at_s=review.relative(times[released_at]), lift_distance_mm=round(delta * 1000, 2)
        )
        if delta * 1000 < profile["lift_distance_mm"]:
            review.add(
                "需复核",
                "抬离",
                f"记录到卸载，但末端相对接触点只移动 {delta * 1000:.1f} mm",
                times[released_at],
                times[-1],
            )
        if np.linalg.norm(np.ptp(positions[end_mask], axis=0)) > profile["lift_distance_mm"] / 1000:
            review.add(
                "需复核",
                "结束停稳",
                "末端在录制收尾仍有明显位移",
                times[np.flatnonzero(end_mask)[0]],
                times[-1],
            )
    return active_start, active_end


def check_alignment(streams, profile, interval, review):
    arm = streams.get(profile["reference_arm"])
    if not arm or len(arm.logs) < 2:
        return
    logs, source, wrench = [np.asarray(x, dtype=np.int64) for x in (arm.logs, arm.stamps, arm.wrench_stamps)]
    start, end = interval or (logs[0], logs[-1])
    grid = np.arange(start, end + 1, int(NS / profile["training_hz"]), dtype=np.int64)
    if grid.size == 0 or (np.diff(logs) < 0).any() or (np.diff(source) < 0).any():
        review.add("需复核", "对齐", "参考机械臂时间倒序，无法计算观测配对", start, end)
        return
    indices = np.maximum(np.searchsorted(logs, grid, side="right") - 1, 0)
    arm_age = grid - logs[indices]
    force_skew = source[indices] - wrench[indices]
    good = (
        (arm_age >= 0)
        & (arm_age <= profile["arm_gap_ms"] * 1e6)
        & (source[indices] > 0)
        & (wrench[indices] > 0)
        & (force_skew >= 0)
        & (force_skew <= profile["wrench_age_ms"] * 1e6)
    )
    if not good.all():
        review.add(
            "需复核",
            "关节与六维力",
            f"{(~good).sum()}/{len(grid)} 个网格缺少按现有时间戳可配对的观测",
            grid[np.flatnonzero(~good)[0]],
            grid[np.flatnonzero(~good)[-1]],
        )
    for s in streams.values():
        if s.kind not in IMAGE_KINDS or not s.logs:
            continue
        stamps, arrivals = np.asarray(s.stamps, dtype=np.int64), np.asarray(s.logs, dtype=np.int64)
        if (np.diff(stamps) < 0).any() or (np.diff(arrivals) < 0).any():
            review.add("需复核", s.name, "时间倒序，无法核验按来源时间与记录时间的配对", start, end)
            good &= False
            continue
        indices_by_arrival = np.searchsorted(arrivals, grid, side="right")
        distance = grid - arrivals[np.maximum(indices_by_arrival - 1, 0)]
        recorded = (indices_by_arrival > 0) & (distance <= profile["camera_gap_ms"] * 1e6)
        if not recorded.any():
            review.add("不通过", s.name, "在检查区间内完全没有按 MCAP 记录时间可用的观测帧", start, end)
        available = np.minimum(indices_by_arrival, np.searchsorted(stamps, source[indices], side="right")) - 1
        last_stamp = stamps[np.maximum(available, 0)]
        age = source[indices] - last_stamp
        exists = (available >= 0) & (last_stamp > 0)
        limit_ms = s.options.get("age_ms", profile["camera_age_ms"])
        eligible = exists & (age >= 0) & (age <= limit_ms * 1e6)
        good &= eligible
        percentile = float(np.percentile(age[exists], 95) / 1e6) if exists.any() else None
        review.stats[s.name].update(
            age_p95_ms=percentile, aligned_grid_count=int(eligible.sum()), observation_grid_count=len(grid)
        )
        if not eligible.all():
            coverage = eligible.mean()
            if coverage < profile["review_alignment_coverage"]:
                first, last = max(spans(~eligible, grid), key=lambda item: item[1] - item[0])
                hint = f"，已匹配帧龄 P95 {percentile:.1f} ms" if percentile is not None else ""
                review.add(
                    "需复核",
                    s.name,
                    f"按 {limit_ms:g} ms 帧龄条件可配对 "
                    f"{eligible.sum()}/{len(grid)} 个网格{hint}，标出最长的未配对区间",
                    grid[first],
                    grid[last],
                )
            elif any((grid[b] - grid[a]) / NS >= 0.2 for a, b in spans(~eligible, grid)):
                warn_spans(review, s.name, ~eligible, grid, "连续观测网格缺少合格的相机帧", 0.2)
    review.stats["alignment"] = {
        "grid_hz": profile["training_hz"],
        "tested_grid_count": len(grid),
        "joint_force_and_images_grid_count": int(good.sum()),
        "clock_basis": "ROS message headers and MCAP log time",
    }
    for s in streams.values():
        if s.kind != "target" or len(s.logs) < 2:
            continue
        times = np.asarray(s.logs, dtype=np.int64)
        if np.any(np.diff(times) < 0):
            continue
        target_values = np.asarray(s.targets)
        grid_in_target = grid[(grid >= times[0]) & (grid <= times[-1])]
        target_idx = np.searchsorted(times, grid_in_target)
        target_wait = times[target_idx] - grid_in_target
        bad = np.flatnonzero(target_wait > profile["target_gap_ms"] * 1e6)
        if len(bad):
            review.add(
                "需复核",
                s.name,
                f"指令覆盖段内 {len(bad)} 个网格等不到近邻未来目标",
                grid_in_target[bad[0]],
                grid_in_target[bad[-1]],
            )
        if profile["task"] != "generic" and interval:
            a = review.stats["task"]["contact_intervals_s"][0][0]
            contact_first = review.origin + round(a * NS)
            if not times[0] <= contact_first <= times[-1]:
                review.add(
                    "需复核", s.name, "指令记录未覆盖首次接触，不能直接作为完整动作标签", contact_first
                )
        feedback = streams.get(profile["reference_arm"])
        if feedback.options["side"] != s.options["side"]:
            continue
        common_start, common_end = max(start, times[0]), min(end, times[-1])
        q_mask = (logs >= common_start) & (logs <= common_end)
        target_mask = (times >= common_start) & (times <= common_end)
        if q_mask.sum() >= 2 and target_mask.sum() >= 2:
            cmd_span_deg = np.ptp(target_values[target_mask], axis=0) / 1000
            feedback_span_deg = np.rad2deg(np.ptp(np.asarray(arm.joints)[q_mask], axis=0))
            stuck = (cmd_span_deg >= profile["joint_target_motion_deg"]) & (feedback_span_deg <= 0.05)
            if stuck.any():
                names = "、".join(JOINTS[i] for i in np.flatnonzero(stuck))
                review.add(
                    "需复核", arm.name, f"{names} 的目标有变化，反馈几乎固定", common_start, common_end
                )


def inspect(folder, profile, scratch_parent):
    review = Review(folder, profile["title"])
    try:
        files, expected_total, expected_topics = inspect_layout(folder)
    except PermissionError as exc:
        review.add("检查未完成", "目录", str(exc))
        return review.result()
    except (OSError, ValueError, TypeError, KeyError, AttributeError, yaml.YAMLError) as exc:
        review.add("不通过", "目录", str(exc).splitlines()[0])
        return review.result()
    streams = {
        name: Series(name, spec["kind"], spec["topic"], spec) for name, spec in profile["streams"].items()
    }
    if any(s.kind == "hevc" for s in streams.values()) and not shutil.which("ffmpeg"):
        review.add("检查未完成", "环境", "缺少 FFmpeg")
        return review.result()

    def fingerprint(path):
        info = path.stat()
        return info.st_size, info.st_mtime_ns

    try:
        fingerprints = [fingerprint(f) for f in files]
        with tempfile.TemporaryDirectory(prefix="mcap-qc-", dir=scratch_parent) as temp:
            counts = read_messages(files, streams, Path(temp), review)
        if any(fingerprint(f) != old for f, old in zip(files, fingerprints)):
            review.add("检查未完成", "目录", "检查期间 MCAP 仍在变化，请保存完成后重试")
            return review.result()
    except OSError as exc:
        review.add("检查未完成", "读取或临时空间", str(exc).splitlines()[0])
        return review.result()
    except (McapError, ValueError, StructError, EOFError, OverflowError) as exc:
        review.add("不通过", "MCAP", f"无法完整遍历文件（{type(exc).__name__}）")
        return review.result()
    if sum(counts.values()) != expected_total or counts != expected_topics:
        changed = [t for t in counts.keys() | expected_topics.keys() if counts[t] != expected_topics[t]]
        review.add(
            "不通过",
            "元数据",
            f"metadata.yaml 期望 {expected_total} 条，实读 {sum(counts.values())} 条"
            + (f"，计数有差异：{'、'.join(sorted(changed)[:3])}" if changed else ""),
        )
    for s in streams.values():
        check_stream(s, review, profile)
    arm = streams.get(profile["reference_arm"])
    interval = task_checks(profile, arm, review) if arm else None
    check_alignment(streams, profile, interval, review)
    return review.result()


def recent_folders(root, limit):
    if not root.is_dir():
        return []
    groups = [root, *[p for p in root.iterdir() if p.is_dir() and p.name.isdigit()]]
    candidates = {
        p
        for group in groups
        for p in group.iterdir()
        if p.is_dir()
        and (
            re.match(r"^(?:flashcheck_)?\d{8}_\d{6}", p.name)
            or (p / "metadata.yaml").is_file()
            or (p / "bag" / "metadata.yaml").is_file()
        )
    }
    return sorted(candidates, key=lambda p: (p.name, str(p)), reverse=True)[:limit]


def choose_folders(root, limit):
    options = recent_folders(root, limit)
    if not options:
        raise ValueError(f"{root} 下未找到录制目录，请直接传入目录路径")
    for i, p in enumerate(options, 1):
        print(f"  {i:>2}  {p.relative_to(root)}")
    selection = input("选择录制编号（可用空格、逗号、范围，如 1 3-5；直接回车退出）  ").strip()
    indices = {}
    for part in re.split(r"[\s,，]+", selection):
        if not part:
            continue
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not match:
            raise ValueError(f"无法识别编号 {part!r}")
        start, end = int(match[1]), int(match[2] or match[1])
        if not 1 <= start <= end <= len(options):
            raise ValueError(f"编号范围无效：{part}")
        indices.update((i, options[i - 1]) for i in range(start, end + 1))
    return list(indices.values())


def print_result(result, details):
    name = Path(result["path"]).name
    duration = result["duration_s"]
    print(f"[{result['verdict']}] {name}" + (f"  {duration:.1f} 秒" if duration is not None else ""))
    for issue in result["issues"]:
        location = ""
        if issue["start_s"] is not None:
            location = f"  {issue['start_s']:.3f}s"
            if issue["end_s"] is not None:
                location += f"–{issue['end_s']:.3f}s"
        print(f"  {issue['level']} | {issue['stream']}{location} | {issue['reason']}")
    if details:
        for stream, values in result["checks"].items():
            print(f"  {stream} | {json.dumps(values, ensure_ascii=False)}")


def main():
    parser = argparse.ArgumentParser(description="批量检查 RealBot01 录制目录。时间以录制起点为零。")
    parser.add_argument("folders", nargs="*", type=Path, metavar="录制目录")
    parser.add_argument(
        "--profile",
        choices=sorted(TASK_CHOICES),
        default="generic",
        help="generic 通用数据质量；press 单点按压；scan 接触扫查",
    )
    parser.add_argument("--config", type=Path, help="以 JSON 覆盖所选配置的参数或流清单")
    parser.add_argument(
        "--root", type=Path, default=Path.home() / "ssd/rm_mcap", help="无路径参数时用于编号选择"
    )
    parser.add_argument("--limit", type=int, default=20, help="编号选择显示的最近目录数")
    parser.add_argument("--scratch", type=Path, help="放临时码流的现有目录，例如 ~/ssd")
    parser.add_argument(
        "--json", type=Path, dest="report_path", help="保存完整报告到指定 JSON 文件，新建文件"
    )
    parser.add_argument("--details", action="store_true", help="显示各流计数、深度有效率及时间统计")
    args = parser.parse_intermixed_args()
    try:
        if args.limit <= 0:
            raise ValueError("--limit 必须为正数")
        profile = read_profile(args.profile, args.config)
        if not args.folders and not sys.stdin.isatty():
            raise ValueError("请传入一个或多个录制目录，或在交互式终端打开编号选择")
        folders = args.folders or choose_folders(args.root.expanduser(), args.limit)
        if args.scratch and not args.scratch.is_dir():
            raise ValueError("--scratch 必须为已存在的目录")
        if args.report_path and args.report_path.exists():
            raise ValueError("JSON 报告路径已存在，请换一个文件名")
    except (EOFError, OSError, ValueError) as exc:
        print(f"检查未开始 | {exc}", file=sys.stderr)
        return 3
    if not folders:
        return 0
    print(f"质检配置 {profile['title']} | 问题时间为录制相对秒", flush=True)
    results = []
    for folder in dict.fromkeys(p.expanduser().resolve() for p in folders):
        if sys.stderr.isatty():
            print(f"检查中  {folder.name}", file=sys.stderr, flush=True)
        result = inspect(folder, profile, args.scratch)
        results.append(result)
        print_result(result, args.details)
        sys.stdout.flush()
    summary = Counter(r["verdict"] for r in results)
    print(
        "汇总  "
        + "  ".join(f"{level} {summary[level]}" for level in ("通过", "需复核", "不通过", "检查未完成"))
    )
    print("结论依据当前配置和包内时间戳。实际采样同步、任务区域和训练效果需另验。")
    if args.report_path:
        try:
            with args.report_path.open("x", encoding="utf-8") as output:
                json.dump(
                    {"summary": summary, "configuration": profile, "recordings": results},
                    output,
                    ensure_ascii=False,
                    indent=2,
                    allow_nan=False,
                )
                output.write("\n")
        except OSError as exc:
            print(f"无法保存 JSON 报告 | {exc}", file=sys.stderr)
            return 3
    return max(
        ({"通过": 0, "需复核": 1, "不通过": 2, "检查未完成": 3}[r["verdict"]] for r in results), default=0
    )


if __name__ == "__main__":
    sys.exit(main())
