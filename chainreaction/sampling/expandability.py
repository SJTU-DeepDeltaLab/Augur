"""Measure how many distinct videos every mechanism can really yield: number of outcome classes on the decision axis
(>= 2), whether the other axes change the trajectory (dead axes), and how many configurations remain after
deduplication. A: 9-point coarse scan of the decision axis; B: one-axis sweeps; C: estimate after deduplication.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs" / "sampling"


def _load():
    """The list of mechanism modules is spec.MECH_MODULES (forwarded here)."""
    from chainreaction.sim.spec import load_all
    return load_all()


def one(args):
    mid, base_u, seconds = args
    import sys
    sys.path.insert(0, str(REPO))
    from chainreaction.sim import engine
    from chainreaction.sampling import expand
    from chainreaction.sim import observe
    from chainreaction.sim.spec import REGISTRY
    from chainreaction.sim.world import World
    _load()
    m = REGISTRY[mid]
    dec = m.decision_axis()
    base = base_u or {k: 0.5 for k in m.axes}
    rec = {"mid": mid, "description": m.description, "decision_axis": dec}
    t0 = time.time()

    def run(u):
        cfg = {k: m.axes[k].at(v) for k, v in u.items()}
        w = m.build(cfg, World())
        tr = engine.rollout(w, seconds=seconds)
        ev = observe.contact_events(tr)
        return tr, ev, m.classify(tr, ev)

    try:
        scan = []
        for u in np.linspace(0.0, 1.0, 9):
            d = dict(base); d[dec] = float(u)
            _, _, lab = run(d)
            scan.append((round(float(u), 3), lab))
        rec["scan"] = scan
        labs = [l for _, l in scan]
        rec["n_outcomes"] = len(set(labs))
        mono, msg = expand.check_monotone_labels(scan)
        rec["monotone"] = mono
        rec["class_order"] = msg

        alive = {}
        for k in m.axes:
            if k == dec:
                continue
            sigs = set()
            for u in (0.05, 0.5, 0.95):
                d = dict(base); d[k] = u
                tr, ev, lab = run(d)
                sigs.add(expand.traj_signature(tr, lab, ev))
            alive[k] = len(sigs)
        rec["axis_levels"] = alive
        rec["dead_axes"] = [k for k, v in alive.items() if v <= 1]

        n = rec["n_outcomes"]
        for k, v in alive.items():
            n *= max(1, v)
        rec["raw_capacity"] = int(n)
        rec["est_configs"] = int(n * 0.55)
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"
    rec["secs"] = round(time.time() - t0, 1)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--only", default="")
    ap.add_argument("--seconds", type=float, default=3.6)
    ap.add_argument("--fresh", action="store_true", help="ignore existing results and start over")
    a = ap.parse_args()
    import sys
    sys.path.insert(0, str(REPO))
    from chainreaction.sim.spec import REGISTRY
    _load()
    picks = {}
    p = OUT / "base_pick.json"
    if p.exists():
        for r in json.loads(p.read_text()):
            if r.get("u"):
                picks[r["mid"]] = r["u"]
    mids = sorted(REGISTRY)
    if a.only:
        want = {x.strip() for x in a.only.split(",")}
        mids = [m for m in mids if m in want]
    print(f"measuring the expandability of {len(mids)} mechanisms, {a.workers} processes (base points from {len(picks)})", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    done = {}
    fp = OUT / "expandability.json"
    if fp.exists() and not a.fresh:
        try:
            for r in json.loads(fp.read_text()):
                if not r.get("error"):
                    done[r["mid"]] = r
        except Exception:  # noqa: BLE001
            pass
    todo = [m for m in mids if m not in done]
    print(f"results exist for {len(done)}, running {len(todo)} now", flush=True)
    rows = list(done.values())
    from concurrent.futures import as_completed
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(one, (m, picks.get(m), a.seconds)): m for m in todo}
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001
                r = {"mid": futs[f], "error": f"worker crashed: {type(e).__name__}: {e}"}
            rows.append(r)
            if r.get("error"):
                print(f"❌ {r['mid']:<26} {r['error'][:60]}", flush=True)
            else:
                mark = "✅" if (r["n_outcomes"] >= 2 and r["monotone"]
                                and not r["dead_axes"]) else "⚠️"
                print(f"{mark} {r['mid']:<26} {r['n_outcomes']} outcome classes {'monotonic' if r['monotone'] else 'not monotonic'}  dead axes {len(r['dead_axes'])}  estimated {r['est_configs']:>4} configurations  {r['class_order'][:40]}", flush=True)
            fp.write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=float))
    good = [r for r in rows if not r.get("error") and r["n_outcomes"] >= 2
            and r["monotone"] and not r["dead_axes"]]
    tot = sum(r.get("est_configs", 0) for r in rows if not r.get("error"))
    print(f"""
{'='*72}
fully healthy {len(good)}/{len(rows)}   estimated total {tot} videos""")


if __name__ == "__main__":
    main()
