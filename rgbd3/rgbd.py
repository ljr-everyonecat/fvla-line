"""One camera-specific depth encoding shared by offline packing and read-only inference."""

import numpy as np
import cv2

TOPIC = "/chest_depth_cam/depth/image_raw/compressedDepth"
KEY = "chest_depth_u16"
VIEW = "chest_depth"
RGB = ("chest_rgb_image", "right_wrist_image")
AGE_MS = (150, 80, 120)
SIZE = 224
MIN_VALID = 0.10
SCHEMA = "realbot01-line-rgbd3-v1"
PNG = b"\x89PNG\r\n\x1a\n"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def decode_depth(fmt, payload):
    require(
        fmt.split(";")[0].strip() == "16UC1" and "compressedDepth" in fmt, "expected compressedDepth 16UC1"
    )
    raw = bytes(payload)
    ix = raw.find(PNG)
    require(ix in (0, 12) and len(raw) > ix + 32 and raw[ix + 12 : ix + 16] == b"IHDR", "bad PNG header")
    w, h = (int.from_bytes(raw[ix + j : ix + j + 4], "big") for j in [16, 20])
    require(
        0 < w <= 4096 and 0 < h <= 4096 and raw[ix + 24 : ix + 26] == b"\x10\x00", "expected 16-bit grayscale"
    )
    a = cv2.imdecode(np.frombuffer(raw[ix:], np.uint8), cv2.IMREAD_UNCHANGED)
    require(a is not None and a.shape == (h, w) and a.dtype == np.uint16, "cannot decode depth")
    valid = (a > 0) & (a < 65535)
    ratio = float(valid.mean())
    require(ratio >= MIN_VALID, "insufficient depth pixels")
    # Nearest neighbour never averages in holes. Keep the original 16-bit codes.
    scale = SIZE / max(h, w)
    ww, hh = round(scale * w), round(scale * h)
    y, x = (SIZE - hh) // 2, (SIZE - ww) // 2
    out = np.zeros((SIZE, SIZE), np.uint16)
    out[y : y + hh, x : x + ww] = cv2.resize(
        np.where(valid, a, 0).astype(np.uint16), (ww, hh), interpolation=cv2.INTER_NEAREST
    )
    return out, ratio


def encode_depth(a):
    a = np.asarray(a)
    require(a.dtype == np.uint16 and a.shape == (SIZE, SIZE), "missing/invalid 16-bit depth")
    valid = (a > 0) & (a < 65535)
    require(valid.mean() >= 0.05, "empty depth view")
    # Fixed ranges in raw camera units. Never normalize each frame independently.
    x = a.astype(np.float32)
    wide = np.clip(x / 2048.0, 0, 1)
    close = np.clip((x - 250.0) / 1000.0, 0, 1)
    return np.rint(255 * np.stack([wide * valid, close * valid, valid], axis=-1)).astype(np.uint8)


def align(source, arrival, arm_source, arm_arrival, budget_ms):
    source, arrival, arm_source, arm_arrival = [
        np.asarray(v, dtype=np.int64) for v in (source, arrival, arm_source, arm_arrival)
    ]
    for a in (source, arrival, arm_source, arm_arrival):
        require(
            a.ndim == 1 and len(a) and (a > 0).all() and (np.diff(a) > 0).all(),
            "empty, duplicate or unordered timestamps",
        )
    require(
        source.shape == arrival.shape and arm_source.shape == arm_arrival.shape, "timestamp count mismatch"
    )
    i = (
        np.minimum(
            np.searchsorted(source, arm_source, "right"), np.searchsorted(arrival, arm_arrival, "right")
        )
        - 1
    )
    require((i >= 0).all(), "no causal camera frame")
    age = arm_source - source[i]
    require((age <= budget_ms * 1_000_000).all(), "stale camera: %.2f ms" % (age.max() / 1e6))
    return i, age


CAMERA_BUDGET = dict(zip((*RGB, KEY), AGE_MS, strict=True))
CAMERA_TOPICS = {
    RGB[0]: "/chest_depth_cam/color/image_raw/compressed",
    KEY: TOPIC,
    RGB[1]: "/right_arm_wide_cam/color/image_raw/h265",
}
LIVE_TOPICS = {**CAMERA_TOPICS, RGB[1]: "/right_arm_wide_cam/color/image_raw/compressed"}
MODEL_KEYS = ("base_0_rgb", VIEW, "right_wrist_0_rgb")
SPLITS = ("pilot", "train", "val", "test")
