"""Depth integrity checks for recorded camera messages."""

from io import BytesIO

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def valid_depth(values, encoding, np):
    valid = np.isfinite(values) & (values > 0)
    if encoding == "16UC1":
        valid &= values < 65535
    return valid


def decode_depth(msg):
    """Decode the original metric pixels without writing preview files."""
    try:
        import numpy as np
        from PIL import Image
    except ImportError as exc:
        raise ValueError("缺少深度解码库，请按 requirements.txt 安装 NumPy 和 Pillow。") from exc

    png = None
    if hasattr(msg, "format"):
        if msg.format.partition(";")[0].strip().upper() != "16UC1" or "compressedDepth" not in msg.format:
            raise ValueError(f"当前支持 16UC1 PNG 压缩深度，收到 {msg.format}。")
        payload = bytes(msg.data)
        start = payload.find(PNG_MAGIC)
        if start < 0:
            raise ValueError("压缩深度消息中缺少 PNG 数据。")
        png = payload[start:]
        try:
            with Image.open(BytesIO(png)) as image:
                if image.mode not in {"I;16", "I;16L", "I;16B", "I"} or png[24:26] != b"\x10\x00":
                    raise ValueError("深度 PNG 应为 16 位灰度图。")
                values = np.asarray(image, dtype=np.uint16)
        except OSError as exc:
            raise ValueError("无法解码深度 PNG 图像。") from exc
        encoding = "16UC1"
    else:
        encoding = msg.encoding.upper()
        if encoding not in {"16UC1", "32FC1"}:
            raise ValueError(f"未知深度编码 {msg.encoding}。")
        dtype = np.dtype((">" if msg.is_bigendian else "<") + ("u2" if encoding == "16UC1" else "f4"))
        payload = bytes(msg.data)
        if (
            msg.width <= 0
            or msg.height <= 0
            or msg.step < msg.width * dtype.itemsize
            or len(payload) != msg.height * msg.step
        ):
            raise ValueError("深度数据长度或行步长与图像尺寸不符。")
        values = np.ndarray(
            (msg.height, msg.width), dtype=dtype, buffer=payload, strides=(msg.step, dtype.itemsize)
        )

    return values, encoding, png
