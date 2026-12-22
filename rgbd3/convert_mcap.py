"""MCAP validation, timestamp and compressed stream helpers."""

from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
import re

JOINTS = tuple(f"joint{i}" for i in range(1, 8))


POSITION_PATTERN = re.compile(r"\bn:\s*\d+\s+pts:.*?\bpos:\s*(-?\d+)\b")


MCAP_MAGIC = b"\x89MCAP0\r\n"


@dataclass
class CameraStream:
    raw: Path
    offsets: list = field(default_factory=list)
    samples: list = field(default_factory=list)
    dimensions: tuple | None = None
    codec: str = "hevc"

    def add(self, stream, message, log_time):
        data = bytes(message.data)
        if not data:
            raise ValueError("相机消息没有有效载荷")
        if self.codec == "mjpeg":
            try:
                from PIL import Image
            except ImportError as exc:
                raise ValueError("缺少胸部图像解码库，请按 requirements.txt 安装 Pillow。") from exc
            try:
                with Image.open(BytesIO(data)) as image:
                    if image.format != "JPEG":
                        raise ValueError("胸部广角消息应为 JPEG 图像。")
                    dimensions = image.size
            except OSError as exc:
                raise ValueError("无法读取胸部广角 JPEG 图像。") from exc
        else:
            if message.encoding.lower() not in {"h265", "hevc"}:
                raise ValueError(f"相机编码为 {message.encoding}，需要 H.265／HEVC")
            dimensions = message.width, message.height
        if self.dimensions is not None and self.dimensions != dimensions:
            raise ValueError("相机分辨率中途变化")
        self.dimensions = dimensions
        self.offsets.append(stream.tell())
        self.samples.append((stamp_ns(message.header), log_time))
        stream.write(data)


def source_files(source):
    if source.is_file() and source.suffix.lower() == ".mcap":
        return [source]
    if not source.is_dir():
        raise ValueError("请选择 .mcap 文件或直接包含该文件的录制目录。")
    files = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() == ".mcap")
    if not files:
        raise ValueError("选中的目录中没有 .mcap 文件。")
    if len(files) == 1:
        return files
    parts = [re.fullmatch(r"(.+)_(\d+)", p.stem) for p in files]
    if any(p is None for p in parts) or len({p[1] for p in parts}) != 1:
        raise ValueError("目录中有多条不同录制，请分别选择各录制的目录或单个 MCAP。")
    indexed = sorted(zip((int(p[2]) for p in parts), files))
    if [n for n, _ in indexed] != list(range(len(files))):
        raise ValueError("录制分卷编号不连续，请核对复制是否完整。")
    return [p for _, p in indexed]


def check_mcap_boundaries(path):
    with path.open("rb") as stream:
        header = stream.read(len(MCAP_MAGIC))
        size = stream.seek(0, 2)
        source = f"{path.name}（{size:,} 字节）"
        if size < 2 * len(MCAP_MAGIC):
            raise ValueError(f"{source} 太小，无法读出完整的 MCAP。请重新复制机器人上的原包。")
        if header != MCAP_MAGIC:
            raise ValueError(f"{source} 的文件头不符合 MCAP 格式。请核对所选文件。")
        stream.seek(-len(MCAP_MAGIC), 2)
        if stream.read(len(MCAP_MAGIC)) != MCAP_MAGIC:
            raise ValueError(
                f"{source} 缺少 MCAP 的结束标记。录制可能还在保存，或本地副本尚未复制完整。"
                "请等达尔文平台完成保存后，从机器人重新复制，并核对两边的文件大小。"
            )


def stamp_ns(header):
    if header is None:
        return None
    return header.stamp.sec * 10**9 + header.stamp.nanosec


def xyz(vector):
    return [vector.x, vector.y, vector.z]
