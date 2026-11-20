"""Render plan of the multiview new views.

  1. Configurations: training scenes are capped per mechanism at --cap (stratified by outcome x level x table tier,
     proportional, equally spaced along the parameter scan, chainreaction.sim.rollout._cap_per_mech); validation and
     test scenes are all kept. Clips still moving after 7 s (censored, >= 168 frames) are removed. The canonical side
     views are kept and not re-rendered.
  2. Each configuration gets 1-3 new views (seed = crc32(sid)).
  3. Each new view gets --cands candidate cameras in the order of the per-mechanism camera pool (--pool), see below.

    python -m chainreaction.multiview.plan --data data/sideview --cap 30 --pool chainreaction/frozen/multiview/cam_pool.json \\
        --out data/plans/plan_multiview.json
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from chainreaction.sim.rollout import _cap_per_mech  # noqa: E402

CENSOR_T = 168


def rng_of(*keys) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(("mv-1104:" + ":".join(str(k) for k in keys)).encode()))


def view_cands(sid: str, k: int, motion_axis: float, n: int) -> list:
    out = []
    for c in range(n):
        g = rng_of(sid, k, c)
        side = 1.0 if g.random() < 0.5 else -1.0
        delta = side * float(g.uniform(30.0, 150.0))
        out.append({"azimuth_deg": round((motion_axis + delta) % 360.0, 3), "delta_deg": round(delta, 3),
                    "elevation_deg": round(float(g.uniform(12.0, 40.0)), 3), "lens_mm": round(float(g.uniform(35.0, 60.0)), 3),
                    "target_fill": round(float(g.uniform(0.60, 0.90)), 4)})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cap", type=int, default=30)
    ap.add_argument("--min-views", type=int, default=1)
    ap.add_argument("--max-views", type=int, default=3)
    ap.add_argument("--cands", type=int, default=10)
    ap.add_argument("--pool", default="", help="output of cam_pool.py: order the candidates of each new view by the per-mechanism camera pool (recommended, avoids outcome leakage)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pool = json.loads(Path(a.pool).read_text())["pool"] if a.pool else None
    D = Path(a.data)
    rows = [json.loads(l) for l in open(D / "metadata.jsonl", encoding="utf-8")]
    split = json.loads((D / "splits" / "split_v3_id.json").read_text())["sids"]
    which = {s: k for k, v in split.items() for s in v}
    rows = [r for r in rows if int(r["video"]["frames"]) < CENSOR_T and r["sid"] in which]
    rows.sort(key=lambda r: r["sid"])
    tr = [{"sid": r["sid"], "mid": r["mechanism"], "expect_outcome": r.get("outcome"), "level": r.get("planned_level"),
           "table_mu_r": r.get("table_mu_r")} for r in rows if which[r["sid"]] == "train"]
    keep_tr = {x["sid"] for x in _cap_per_mech(tr, a.cap)}
    keep = [r for r in rows if which[r["sid"]] != "train" or r["sid"] in keep_tr]
    items = []
    for r in keep:
        sp = json.loads((D / "specs" / f"{r['sid']}.json").read_text())
        ma = float(sp["camera"].get("motion_axis_deg", 0.0))
        nv = int(rng_of(r["sid"], "n").integers(a.min_views, a.max_views + 1))
        if pool is not None:
            # Camera-pool order (per-mechanism information + a hash of the configuration only, independent of the outcome):
            # A = passes on all reference clips; B = passes on average; C = the rest by mean excess. A and B are shuffled by
            # crc32(original sid). The k-th new view of a configuration prefers the k-th camera of the shuffled order (preferences
            # of different new views differ); the fallback is the rest (skipping the other views' preferences).
            pm = pool[r["mechanism"]]
            n = len(pm["cands"])
            A = list(pm["pass"])
            B = [c for c in range(n) if c not in A and pm["mean_excess"][c] <= 0.2 and pm["mean_abs"][c] <= 0.6]
            C = sorted((c for c in range(n) if c not in A and c not in B), key=lambda c: (pm["mean_excess"][c], c))
            g = rng_of(r["sid"], "order")
            A = [A[i] for i in g.permutation(len(A))]
            B = [B[i] for i in g.permutation(len(B))]
            base = A + B + C
            firsts = base[:nv]
        for k in range(1, nv + 1):
            it = {"sid": f"{r['sid']}__v{k}", "orig": r["sid"], "mid": r["mechanism"], "frames": int(r["video"]["frames"]),
                  "split": which[r["sid"]], "motion_axis_deg": ma}
            if pool is not None:
                it["order"] = [firsts[k - 1]] + [c for c in base if c not in firsts]
            else:
                it["cands"] = view_cands(r["sid"], k, ma, a.cands)
            items.append(it)
    by_split = Counter(which[r["sid"]] for r in keep)
    new_split = Counter(it["split"] for it in items)
    fr = np.array([it["frames"] for it in items])
    mech_n = Counter(r["mechanism"] for r in keep)
    summ = {"kept_orig": len(keep), "kept_orig_by_split": dict(by_split), "new_views": len(items), "new_by_split": dict(new_split),
            "total": len(keep) + len(items), "new_frames_total": int(fr.sum()), "new_frames_mean": round(float(fr.mean()), 1),
            "mechanisms": len(mech_n), "per_mech_configs_median": int(np.median(list(mech_n.values()))), "cap": a.cap,
            "views_per_config": [a.min_views, a.max_views], "cands": a.cands, "pool": a.pool or None}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"summary": summ, "keep_orig": [r["sid"] for r in keep], "items": items}, ensure_ascii=False))
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
