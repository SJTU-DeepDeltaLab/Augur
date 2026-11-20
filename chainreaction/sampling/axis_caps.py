"""Measure per mechanism how far each axis can really be used, as the axis ranges of the expansion: visible differences
between videos need room on the axes, so each axis is swept outwards until a gate fails (results in axis_caps.json).
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs/sampling/axis_caps.json"
EXTEND = 1.6


def one(args):
    mid, seconds = args
    import sys
    sys.path.insert(0, str(REPO))
    from chainreaction.sim import engine, observe
    from chainreaction.sim.spec import REGISTRY, load_all
    from chainreaction.sim.world import World
    load_all()
    m = REGISTRY[mid]
    picks = {r["mid"]: r for r in json.loads(
        (REPO / "chainreaction/frozen/sampling/base_pick.json").read_text())}
    base = picks.get(mid, {}).get("cfg") or {k: a.at(0.5) for k, a in m.axes.items()}
    t0 = time.time()

    def ok_at(k, val):
        cfg = dict(base); cfg[k] = val
        try:
            w = m.build(cfg, World())
            tr = engine.rollout(w, seconds=seconds)
            g = observe.run_gates(tr, w.props, waive=m.waive_gates,
                                  kwargs=getattr(m, "gate_kwargs", None))
            return all(v["pass"] for kk, v in g.items() if kk != "all_pass")
        except Exception:                                      # noqa: BLE001
            return False

    caps, n = {}, 0
    for k, a in m.axes.items():
        span = a.hi - a.lo
        v0 = float(base.get(k, a.at(0.5)))
        hi_ok, hi_bad = v0, v0 + span * EXTEND
        if ok_at(k, hi_bad):
            hi_ok = hi_bad
        else:
            for _ in range(6):
                mid_v = (hi_ok + hi_bad) / 2
                n += 1
                if ok_at(k, mid_v):
                    hi_ok = mid_v
                else:
                    hi_bad = mid_v
        lo_ok, lo_bad = v0, max(0.0, v0 - span * EXTEND)
        if ok_at(k, lo_bad):
            lo_ok = lo_bad
        else:
            for _ in range(6):
                mid_v = (lo_ok + lo_bad) / 2
                n += 1
                if ok_at(k, mid_v):
                    lo_ok = mid_v
                else:
                    lo_bad = mid_v
        caps[k] = [round(min(a.lo, lo_ok), 6), round(max(a.hi, hi_ok), 6)]
    return {"mid": mid, "caps": caps, "n_rollouts": n + 2 * len(m.axes),
            "secs": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--only", default="")
    ap.add_argument("--seconds", type=float, default=3.6)
    a = ap.parse_args()
    import sys
    sys.path.insert(0, str(REPO))
    from chainreaction.sim.spec import load_all
    load_all()
    mids = [x.strip() for x in
            (a.only or (REPO / "chainreaction/frozen/sampling/mids_216.txt").read_text()).split(",")
            if x.strip()]
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    todo = [m for m in mids if m not in res]
    print(f"measuring the axis ranges of {len(mids)} mechanisms (done {len(res)}, running {len(todo)}), {a.workers} processes", flush=True)
    mids = todo
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(one, (m, a.seconds)): m for m in mids}
        for i, f in enumerate(as_completed(futs), 1):
            mid = futs[f]
            try:
                r = f.result()
                res[mid] = r["caps"]
            except Exception as e:                             # noqa: BLE001
                print(f"❌ {mid} {e}"[:90], flush=True)
            if i % 20 == 0:
                print(f"  {i}/{len(mids)}  {(time.time()-t0)/60:.1f} min", flush=True)
                OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    from chainreaction.sim.spec import REGISTRY
    grow = []
    for mid, caps in res.items():
        m = REGISTRY[mid]
        for k, (lo, hi) in caps.items():
            old = m.axes[k].hi - m.axes[k].lo
            grow.append((hi - lo) / old if old > 0 else 1.0)
    import statistics as st
    print(f"""
{len(res)} mechanisms -> {OUT}""")
    if grow:
        print(f"axis range growth: median {st.median(grow):.2f}x  max {max(grow):.2f}x  unchanged {sum(1 for g in grow if g < 1.02)}/{len(grow)}")
    print(f"{(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    raise SystemExit(main())
