"""Run one rollout of one mechanism (for debugging crashes): one_rollout.py <mid> <u> <mur> <seconds> [uo]
Prints only the label, gates and time; a crash shows as exit code -11 (segmentation fault).
"""
from __future__ import annotations

import faulthandler
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
faulthandler.enable()


def main() -> int:
    from chainreaction.sim import engine, observe
    from chainreaction.sampling.expand_run import _load
    from chainreaction.sim.spec import REGISTRY
    from chainreaction.sim.world import World
    _load()
    mid = sys.argv[1]; m = REGISTRY[mid]
    if sys.argv[2].endswith(".json"):                          # run the exact configurations of a plan file: one_rollout.py <mid> <plan.json> <mur> <seconds> <i0> <i1>
        plan = json.load(open(sys.argv[2])); mur, sec = float(sys.argv[3]), float(sys.argv[4])
        i0, i1 = int(sys.argv[5]), int(sys.argv[6])
        jobs = [(i, {k: v for k, v in c.items() if not k.startswith("_")}, c.get("_level"), c.get("_expect")) for i, c in enumerate(plan["configs"][i0:i1], i0)]
    else:
        u, mur, sec = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
        uo = float(sys.argv[5]) if len(sys.argv) > 5 else 0.5
        jobs = [(0, {k: ax.at(u if ax.decision else uo) for k, ax in m.axes.items()}, "u", u)]
    for i, cfg, lvl, exp in jobs:
        w = m.build(dict(cfg), World()); w.table_mu_r = mur
        print(f"[one] #{i} {mid} {lvl} expect={exp} cfg={ {k: round(v, 4) for k, v in cfg.items()} } props={len(w.props)} bodies={len(w.bodies)}", flush=True)
        t0 = time.time()
        tr = engine.rollout(w, seconds=sec)
        ev = observe.contact_events(tr)
        g = observe.run_gates(tr, w.props, waive=m.waive_gates, kwargs=getattr(m, "gate_kwargs", None))
        print(json.dumps({"i": i, "mid": mid, "label": m.classify(tr, ev), "gates_failed": [k for k, v in g.items() if k != "all_pass" and not v["pass"]],
                          "frames": int(len(tr["positions"])), "s": round(time.time() - t0, 1)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
