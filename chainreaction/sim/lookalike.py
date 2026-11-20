"""Look-alike criterion (frame-aligned) and greedy deduplication, shared by the side-view driver and the plan audit.

Two clips are compared frame by frame at the same time instant (the shorter one padded with its last frame; clips end
0.3 s after the last visible motion, so objects are at rest afterwards). For objects with the same name, the per-frame
maximum distance is taken; fewer than 4 frames with >= 30 mm (about 20 pixels at the most conservative framing; 4
frames = 1/6 s) means the clips look the same.
"""
from __future__ import annotations

import numpy as np

SAME_MM, SAME_FRAMES = 30.0, 4


def pad_stack(trajs, names_list, ref_names):
    """Align several trajectories of one mechanism by object name and pad them with their last frame to one length:
    (n, Tmax, N, 3) float32. Returns None if the names do not match.
    """
    idx = []
    for nm in names_list:
        d = {str(x): i for i, x in enumerate(nm)}
        if not all(r in d for r in ref_names):
            return None
        idx.append([d[r] for r in ref_names])
    Tm = max(len(t) for t in trajs)
    out = np.empty((len(trajs), Tm, len(ref_names), 3), np.float32)
    for k, (t, ix) in enumerate(zip(trajs, idx)):
        a = np.asarray(t, np.float32)[:, ix, :]
        out[k, :len(a)] = a
        out[k, len(a):] = a[-1]
    return out


def greedy_unique(trajs, names_list):
    """Greedy pass in the given order: drop a clip that looks like any clip already kept. Returns (kept indices,
        [(dropped index, kept index it matches, frames with >= 30 mm difference)]). Clips with different sets of object names
        cannot look the same and are compared only within groups of equal name sets.
    """
    groups: dict = {}
    for i, nm in enumerate(names_list):
        groups.setdefault(tuple(sorted(str(x) for x in nm)), []).append(i)
    kept_all, dropped = [], []
    for ref, idx in groups.items():
        A = pad_stack([trajs[i] for i in idx], [names_list[i] for i in idx], list(ref))
        kept = []
        for a_ in range(len(A)):
            if kept:
                dist = np.linalg.norm(A[kept] - A[a_][None], axis=-1).max(axis=-1)      # (kept count, T)
                nvis = (dist >= SAME_MM / 1000.0).sum(axis=1)
                j = int(np.argmin(nvis))
                if nvis[j] < SAME_FRAMES:
                    dropped.append((idx[a_], idx[kept[j]], int(nvis[j]))); continue
            kept.append(a_)
        kept_all += [idx[k] for k in kept]
    return sorted(kept_all), sorted(dropped)
