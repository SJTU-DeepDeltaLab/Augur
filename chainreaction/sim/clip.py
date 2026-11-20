"""Clip cut: keep the simulated frames up to the last visible motion plus a short still tail.

A frame counts as moving when the largest per-frame displacement of a dynamic body exceeds one pixel at the most
conservative framing (660 px/m, i.e. 1.5 mm per frame). The clip keeps 0.3 s after the last moving frame and is at
least 1.2 s long; the start is never cut.
"""
from __future__ import annotations


PX_PER_M = 660.0     # world -> pixel scale at the most conservative framing (5th percentile over 486 measured object trajectories)


def _trim_still_tail(tr: dict, *, keep_after_s: float = 0.3, min_s: float = 1.2) -> dict:
    """Cut the still tail of a clip, keeping `keep_after_s` seconds to show the final state.

        Motion is measured in pixels: a frame moves when the largest per-frame displacement times 660 px/m exceeds 1 pixel
        (1.5 mm per frame in the world). Only the tail is cut; the first frame is never removed.
    """
    import numpy as _np
    P = _np.asarray(tr["positions"], float)
    names = [str(x) for x in tr["names"]]
    fps = int(tr["fps"])
    dyn = [i for i, x in enumerate(names)
           if not x.startswith(("prop", "table", "floor", "pendulum_frame", "_env"))]
    if not dyn or len(P) < 4:
        return tr
    step = _np.linalg.norm(_np.diff(P[:, dyn], axis=0), axis=-1).max(axis=1)
    moving = step * PX_PER_M > 1.0
    last = int(_np.nonzero(moving)[0].max()) + 1 if moving.any() else 0
    n = int(min(len(P), max(int(min_s * fps), last + 1 + int(round(keep_after_s * fps)))))
    if n >= len(P):
        return tr
    out = dict(tr)
    for k, v in tr.items():
        if isinstance(v, _np.ndarray) and v.ndim >= 1 and len(v) == len(P):
            out[k] = v[:n]
        elif isinstance(v, list) and len(v) == len(P):
            out[k] = v[:n]
    out["frames"] = n
    return out
