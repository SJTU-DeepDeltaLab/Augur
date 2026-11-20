"""Locate an ffmpeg binary (used by the assembly checks to count decoded frames)."""
from __future__ import annotations

import shutil
import subprocess
import sys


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
