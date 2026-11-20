"""Video decoding for the latent-cache builder.

Protocol (matches the diffusers pipelines):
* frame 0 is the lossless first-frame PNG of the dataset, later frames come from the mp4;
* the dataset mp4s are full-range YUV without a range tag, so they are decoded with
  ``in_range=pc`` (decoding as limited range makes them 4-7 grey levels darker);
* frames are resized with PIL Lanczos to W x H and mapped to [-1, 1] as /255*2-1.
"""
from __future__ import annotations

import re
import shutil
import subprocess

import numpy as np


def ffmpeg_exe() -> str:
    """System ffmpeg, else the static binary of ``imageio-ffmpeg``."""
    p = shutil.which("ffmpeg")
    if p:
        return p
    try:
        import imageio_ffmpeg
    except ImportError as error:
        raise RuntimeError("ffmpeg not found: install ffmpeg or the imageio-ffmpeg package") from error
    return imageio_ffmpeg.get_ffmpeg_exe()


_RAW_SIZE = re.compile(r"Video: rawvideo.*?[,\s](\d{2,5})x(\d{2,5})(?=[\s,\[])")


def decode_raw(path: str, vf: str, n: int, exe: str, extra: tuple = ()) -> np.ndarray:
    """Decode the first n frames of a video with ffmpeg filter ``vf`` into rgb24 -> (nf, h, w, 3) uint8.

    The frame size is read from ffmpeg's own output-stream report (never assumed); a missing size
    or a byte count that is not a whole number of frames raises.
    """
    r = subprocess.run([exe, "-hide_banner", "-nostats", "-v", "info", "-i", path, "-vf", vf, *extra, "-frames:v", str(n),
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True)
    m = _RAW_SIZE.search(r.stderr.decode("utf-8", "replace"))
    if m is None:
        raise RuntimeError(f"cannot read the frame size from the ffmpeg stream report: {path}")
    w, h = int(m.group(1)), int(m.group(2))
    arr = np.frombuffer(r.stdout, np.uint8)
    if arr.size == 0:
        raise RuntimeError(f"no frames decoded: {path}")
    if arr.size % (h * w * 3):
        raise RuntimeError(f"decoded {arr.size} bytes, not a whole number of {w}x{h} frames: {path}")
    return arr.reshape(-1, h, w, 3)


def read_mp4(path: str, n: int, exe: str) -> list:
    """First n frames of an mp4, full-range decoded to RGB, as a list of PIL images (native stream size)."""
    from PIL import Image
    arr = decode_raw(path, "scale=in_color_matrix=bt601:in_range=pc:out_range=pc", n, exe)
    return [Image.fromarray(a) for a in arr]
