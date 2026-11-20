"""Video decoding helpers for the off-center colour checks.

Frames are decoded with ffmpeg at full (PC) range: the renderer encodes with Blender's FFmpeg, which writes full-range
YUV without tagging it, so a default (limited-range) decode is 4-7 grey levels too dark.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys

import numpy as np


def ffmpeg_exe() -> str:
    """System ffmpeg; otherwise the static binary of imageio-ffmpeg (installed on demand)."""
    p = shutil.which("ffmpeg")
    if p:
        return p
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "imageio-ffmpeg"], check=True)
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()


_RAW_SIZE = re.compile(r"Video: rawvideo.*?[,\s](\d{2,5})x(\d{2,5})(?=[\s,\[])")


def decode_raw(path: str, vf: str, n: int, exe: str, extra: tuple = ()) -> np.ndarray:
    """Decode the first n frames of an mp4 with ffmpeg (filter vf) into rgb24 -> (nf, h, w, 3) uint8. The frame size is read
        from ffmpeg's output stream information (1280x720 canonical, 640x360 new views); unreadable sizes or partial frames
        raise an error.
    """
    r = subprocess.run([exe, "-hide_banner", "-nostats", "-v", "info", "-i", path, "-vf", vf, *extra, "-frames:v", str(n),
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True)
    m = _RAW_SIZE.search(r.stderr.decode("utf-8", "replace"))
    if m is None:
        raise RuntimeError(f"cannot read the frame size (no WxH in ffmpeg's stream information): {path}")
    w, h = int(m.group(1)), int(m.group(2))
    arr = np.frombuffer(r.stdout, np.uint8)
    if arr.size == 0:
        raise RuntimeError(f"no frames read: {path}")
    if arr.size % (h * w * 3):
        raise RuntimeError(f"decoded {arr.size} bytes are not a whole number of {w}x{h} frames: {path}")
    return arr.reshape(-1, h, w, 3)


def read_mp4(path: str, n: int, exe: str) -> list:
    """First n frames of an mp4 decoded at full range to RGB; returns PIL images (frame size from the stream)."""
    from PIL import Image
    arr = decode_raw(path, "scale=in_color_matrix=bt601:in_range=pc:out_range=pc", n, exe)
    return [Image.fromarray(a) for a in arr]
