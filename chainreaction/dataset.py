"""Reader for ChainReaction data roots.

Works on an assembled data root (output of `python -m chainreaction.assemble multiview|offcenter|merge`, then
`finalize`) and on the layout written by `python -m chainreaction.package`. Both have a metadata.jsonl with one row per
video whose `files` entry gives paths relative to the root, the split in splits/split.json and the benchmark list in
splits/benchmark.txt (the names read by the method package).

    from chainreaction.dataset import ChainReaction
    ds = ChainReaction("data/chainreaction52k")
    s = ds["L101_marble_topple_run_5k_d00__v1"]
    s.video_path, s.first_frame_path              # mp4 (H.264, 24 fps) and the lossless first frame (PNG)
    roll = s.rollout()                             # dict of numpy arrays: positions (T, N, 3), quaternions (T, N, 4, wxyz), ...
    K, T_wc = s.camera()                           # OpenCV intrinsics (3x3) and world-to-camera extrinsics (4x4)
    s.tracks()                                     # per-object per-frame [x0, y0, x1, y1, nearest_depth_m], normalised
    s.prompts()                                    # {"short": ..., "long": ..., "released_objects": [...], ...}
    s.split, s.in_benchmark, s.view                # "train"/"val"/"test", bool, "canonical"/"multiview"/"offcenter"
    s.row["v2"]                                    # off-center rows only: background, reskin, seed, ...
    s.render_meta()["v2"]["props"]                 # off-center rows only: static props placed in the scene
    ds.sids(split="test", benchmark=True)          # the 514 benchmark videos

Only numpy is required; Pillow is needed for `first_frame()`.
"""
from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np

FROZEN = Path(__file__).resolve().parent / "frozen"
SPLITS = ("train", "val", "test")


def prompt_clean(text: str) -> str:
    """Text normalisation applied before the text encoder (same as the Wan pipeline: unescape HTML, collapse spaces)."""
    text = html.unescape(html.unescape(text)).strip()
    return re.sub(r"\s+", " ", text).strip()


def short_prompt(row: dict, clean: bool = True) -> str:
    """The short prompt used for training and evaluation, computed from a metadata row (it is not stored there).

    Canonical and multiview rows use chainreaction.prompts.short_prompt, off-center rows (row["v2"] present) use
    chainreaction.prompts.short_prompt_offcenter; both with the frozen camera-word cut points.
    """
    if row.get("v2"):
        from chainreaction.prompts import short_prompt_offcenter as SP
    else:
        from chainreaction.prompts import short_prompt as SP
    text = SP.rich_prompt(row, SP.cuts_from_rows(None))
    return prompt_clean(text) if clean else text


def _read_list(p: Path) -> list:
    return [s for s in p.read_text().split() if s]


@dataclass
class Sample:
    root: Path
    row: dict
    split: str | None = None
    in_benchmark: bool = False
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def sid(self) -> str:
        return self.row["sid"]

    @property
    def scene(self) -> str:
        """Scene (configuration) id shared by all views of one simulated scene."""
        return self.sid.split("__")[0]

    @property
    def mechanism(self) -> str:
        return self.row.get("mechanism") or self.sid.split("_")[0]

    @property
    def view(self) -> str:
        if "__x" in self.sid:
            return "offcenter"
        return "multiview" if "__v" in self.sid else "canonical"

    def path(self, key: str) -> Path | None:
        rel = (self.row.get("files") or {}).get(key)
        return None if rel is None else self.root / rel

    @property
    def video_path(self) -> Path:
        return self.path("mp4")

    @property
    def first_frame_path(self) -> Path:
        return self.path("first_frame")

    def first_frame(self):
        from PIL import Image
        return Image.open(self.first_frame_path).convert("RGB")

    def rollout(self) -> dict:
        """Simulated trajectory (world frame, metres, z up, quaternions wxyz); `frame_contacts` is decoded from JSON."""
        if "rollout" not in self._cache:
            # `pendulums` is stored as an object array (list of names), hence allow_pickle; only load trusted files
            z = np.load(self.path("rollout_npz"), allow_pickle=True)
            out = {k: z[k] for k in z.files}
            if "frame_contacts" in out:
                try:
                    out["frame_contacts"] = json.loads(str(out["frame_contacts"]))
                except ValueError:
                    pass
            self._cache["rollout"] = out
        return self._cache["rollout"]

    def render_meta(self) -> dict:
        if "render_meta" not in self._cache:
            self._cache["render_meta"] = json.loads(self.path("render_meta").read_text())
        return self._cache["render_meta"]

    def spec(self) -> dict:
        return json.loads(self.path("scene_spec").read_text())

    def camera(self) -> tuple:
        """(K 3x3, world_to_camera 4x4) in the OpenCV convention (x right, y down, z forward)."""
        cam = self.render_meta()["camera"]
        return np.asarray(cam["intrinsics"]["K"], float), np.asarray(cam["extrinsics_world_to_camera"], float)

    def tracks(self) -> dict:
        """Per-object per-frame boxes [x0, y0, x1, y1, nearest_depth_m] (x, y normalised to 0-1, y down)."""
        return self.render_meta()["tracks_2d"]

    def depth(self) -> dict:
        """First-frame dense depth (off-center views only): camera-z depth, ray depth and static-prop instance mask."""
        out = {}
        for k in ("depth0", "depth0_ray", "props0"):
            p = self.path(k)
            if p is not None and p.exists():
                out[k] = np.load(p)
        return out

    def prompts(self) -> dict:
        r = self.row
        out = {"short": r.get("prompt_short") or short_prompt(r), "long": r.get("prompt_baseline"),
               "released_objects": r.get("released_objects"), "resting_objects": r.get("resting_objects")}
        return out


SPLIT_FILES = ("splits/split.json", "splits/split_v3_id.json")
BENCHMARK_FILES = ("splits/benchmark.txt",)


class ChainReaction:
    def __init__(self, root, benchmark: str | Path | None = None):
        self.root = Path(root)
        self.rows = {}
        with open(self.root / "metadata.jsonl", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    self.rows[r["sid"]] = r
        self.split_of = self._load_splits()
        cands = [self.root / b for b in BENCHMARK_FILES] + [FROZEN / "benchmark/benchmark.txt"]
        bpath = Path(benchmark) if benchmark else next((p for p in cands if p.exists()), None)
        self.benchmark = set(_read_list(bpath)) if bpath else set()

    def _load_splits(self) -> dict:
        for name in SPLIT_FILES:
            js = self.root / name
            if js.exists():
                d = json.loads(js.read_text())
                return {s: k for k, v in d["sids"].items() for s in v}
        out = {}
        for k in SPLITS:
            p = self.root / "splits" / f"{k}.txt"
            if p.exists():
                out.update({s: k for s in _read_list(p)})
        return out

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self):
        for sid in self.rows:
            yield self[sid]

    def __getitem__(self, key) -> Sample:
        sid = list(self.rows)[key] if isinstance(key, int) else key
        return Sample(self.root, self.rows[sid], self.split_of.get(sid), sid in self.benchmark)

    def sids(self, split: str | None = None, view: str | None = None, benchmark: bool | None = None) -> list:
        out = []
        for sid in self.rows:
            if split is not None and self.split_of.get(sid) != split:
                continue
            if benchmark is not None and (sid in self.benchmark) != benchmark:
                continue
            if view is not None and self[sid].view != view:
                continue
            out.append(sid)
        return out

    def scenes(self) -> dict:
        """scene id -> list of video sids (all views of the scene)."""
        out: dict = {}
        for sid in self.rows:
            out.setdefault(sid.split("__")[0], []).append(sid)
        return out
