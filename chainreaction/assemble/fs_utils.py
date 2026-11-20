"""Small file helpers shared by the assembly code."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path


def write_json(p, value):
    with Path(p).open("x") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)


def link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(dst)
    try:
        os.link(src, dst)
    except OSError:
        with src.open("rb") as fi, dst.open("xb") as fo:
            shutil.copyfileobj(fi, fo, 8 << 20)
