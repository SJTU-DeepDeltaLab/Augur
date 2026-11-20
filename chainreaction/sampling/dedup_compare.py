"""For one set of passing trajectories, how many items each look-alike criterion keeps: the expansion's visual gate
(expand.visual_distinct, 24 proportional points) vs the render driver's frame-aligned criterion
(lookalike.greedy_unique). Trajectories from scan_grid --traj-dir.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def main() -> int:
    from chainreaction.sampling import expand
    from chainreaction.sim import lookalike
    from chainreaction.sampling.expand_search import VISUAL_MIN_FRAMES, VISUAL_MIN_MM
    from chainreaction.sim.clip import _trim_still_tail
    scan, tdir = Path(sys.argv[1]), Path(sys.argv[2])
    recs = {r["idx"]: r for r in (json.loads(x) for x in scan.read_text().splitlines()) if "drop" not in r}
    old_items, new_P, new_N, order = [], [], [], []
    for idx in sorted(recs):
        f = tdir / f"{idx:05d}.npz"
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=True)
        P, nm, fps = np.asarray(z["positions"], float), [str(x) for x in z["names"]], int(z["fps"])
        dyn = [i for i, x in enumerate(nm) if not x.startswith(("prop", "table", "floor", "pendulum_frame", "_env"))]
        st = np.linalg.norm(np.diff(P[:, dyn], axis=0), axis=-1).max(axis=1) * 660.0 > 1.0
        cut = (int(np.nonzero(st)[0][-1]) + 1 + int(round(0.3 * fps))) if st.any() else len(P) - 1
        cut = int(min(max(cut, int(round(1.2 * fps))), len(P) - 1))
        old_items.append({"idx": idx, "traj": np.round(P[np.ix_(np.linspace(0, cut, 24).astype(int), dyn)], 4).tolist()})
        tr = _trim_still_tail({"positions": P, "names": nm, "fps": fps}, keep_after_s=0.3, min_s=1.2)
        new_P.append(np.asarray(tr["positions"], float)); new_N.append(nm); order.append(idx)
    kept_old, n_same_old = expand.visual_distinct(old_items, min_mm=VISUAL_MIN_MM, min_frames=VISUAL_MIN_FRAMES)
    kept_new, _ = lookalike.greedy_unique(new_P, new_N)
    ko = {it["idx"] for it in kept_old}; kn = {order[i] for i in kept_new}
    oc = lambda s: dict(Counter(recs[i]["outcome"] for i in s))          # noqa: E731
    lens = [len(p) / 24.0 for p in new_P]
    print(f"{recs[order[0]]['mid'] if order else '?'}: {len(order)} passing (median clip length {np.median(lens):.2f}s)")
    print(f"  expansion criterion (24 proportional points) keeps {len(ko)}  outcomes {oc(ko)}")
    print(f"  render criterion (frame-aligned)  keeps {len(kn)}  outcomes {oc(kn)}")
    print(f"  kept by the render criterion but dropped by the expansion criterion {len(kn - ko)}; the other way round {len(ko - kn)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
