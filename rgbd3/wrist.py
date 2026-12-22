"""Verify H.265 packet offsets before taking the selected frames."""

import json
import subprocess
import cv2
import numpy as np
import openpi_fvla as fvla


def selected_images(movie, indices):
    result = np.empty((len(indices), fvla.IMAGE_SIZE, fvla.IMAGE_SIZE, 3), dtype=np.uint8)
    video = cv2.VideoCapture(str(movie))
    try:
        if not video.isOpened():
            raise ValueError(f"Unable to open {movie}")
        for frame in range(int(indices[-1]) + 1):
            if not video.grab():
                raise ValueError(f"Video ended at frame {frame}")
            lo = int(np.searchsorted(indices, frame))
            if lo >= len(indices) or indices[lo] != frame:
                continue
            ok, bgr = video.retrieve()
            if not ok:
                raise ValueError(f"Cannot decode selected video frame {frame}")
            height, width = bgr.shape[:2]
            scale = fvla.IMAGE_SIZE / max(height, width)
            w, h = round(width * scale), round(height * scale)
            rgb = cv2.cvtColor(cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            frame_rgb = np.zeros(result.shape[1:], dtype=np.uint8)
            x, y = (fvla.IMAGE_SIZE - w) // 2, (fvla.IMAGE_SIZE - h) // 2
            frame_rgb[y : y + h, x : x + w] = rgb
            result[lo : np.searchsorted(indices, frame, side="right")] = frame_rgb
    finally:
        video.release()
    return result


def decode(stream, scratch, origin_ns, selected):
    cmd = [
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
        str(stream.raw),
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True)
    if proc.stderr:
        raise ValueError(proc.stderr.decode()[:300])
    positions = [int(i["pkt_pos"]) for i in json.loads(proc.stdout)["frames"]]
    if (
        len(positions) != len(stream.offsets)
        or not np.isin(np.subtract(positions, stream.offsets), [0, 1]).all()
        or not np.array_equal(
            np.searchsorted(stream.offsets, positions, side="right") - 1, np.arange(len(positions))
        )
    ):
        raise ValueError("HEVC frame offsets differ from MCAP packets")
    mapping = np.asarray([(i, *v) for i, v in enumerate(stream.samples)], np.int64)
    return (
        mapping,
        selected_images(stream.raw, selected),
        dict(messages=len(positions), decoded_frames=len(positions), frame_mapping_verified=True),
    )
