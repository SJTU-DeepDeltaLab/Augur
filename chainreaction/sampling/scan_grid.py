"""Grid scan for calibrating parameter ranges: a grid over all axes of one mechanism x table tiers, one full simulation per
point, recording outcome, every gate, visible motion seconds and contact. Same gates as the expansion (order of
expand_search.one).

    python -m chainreaction.sampling.scan_grid --mid N101 --k 4 --tiers 0.004,0.024 --workers 22 --out <scan.jsonl>
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import os  # noqa: E402
for _k in ("QD_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"


def _one(args):
    mid, cfg, mur, seconds, idx, traj_dir = args
    from chainreaction.sim import engine, observe
    from chainreaction.sim.claims import gate_lives_up_to_name
    from chainreaction.sim.coplanar_faces import check_world
    from chainreaction.sim.gates import b1_no_blocking, b2_no_coplanar, b3_visible_cause, b4_initial_gap, b6_solid_hit, b7_no_embedded_start, b8_motion_fills, b9_rod_clearance, b10_props_on_table
    from chainreaction.sim.spec import REGISTRY, load_all
    from chainreaction.sim.world import World
    load_all()
    m = REGISTRY[mid]
    rec = {"mid": mid, "cfg": cfg, "mur": mur, "idx": idx}
    t0 = time.time()
    try:
        w = m.build(dict(cfg), World()); w.table_mu_r = float(mur)
    except Exception as exc:                                   # noqa: BLE001
        rec["drop"] = "build_failed"; rec["why"] = str(exc)[:160]; return rec
    if not b2_no_coplanar(w)[0]:
        rec["drop"] = "coplanar_with_table"; return rec
    if check_world(w):
        rec["drop"] = "coplanar_overlapping_faces"; return rec
    if not b10_props_on_table(w)[0]:
        rec["drop"] = "prop_off_table"; return rec
    if not b7_no_embedded_start(w)[0]:
        rec["drop"] = "start_embedded_in_prop"; return rec
    if not b4_initial_gap(w)["ok"]:
        rec["drop"] = "initial_gap_too_small"; return rec
    try:
        tr = engine.rollout(w, seconds=seconds)
    except Exception as exc:                                   # noqa: BLE001
        rec["drop"] = "solver_failed"; rec["why"] = str(exc)[:160]; return rec
    ev = observe.contact_events(tr)
    g = observe.run_gates(tr, w.props, waive=m.waive_gates, kwargs=getattr(m, "gate_kwargs", None))
    gf = [k for k, v in g.items() if k != "all_pass" and not v["pass"]]
    mf = b8_motion_fills(tr, min_share=0.30, max_still_s=99.0, trim_tail_s=0.3, min_visible_s=1.0)
    sh = b6_solid_hit(tr)
    rec.update(outcome=m.classify(tr, ev), visible_s=mf.get("visible_s"), n_contact_frames=sh["n_frames"],
               claims=gate_lives_up_to_name(tr, getattr(m, "claims", None)).get("ok"), s=round(time.time() - t0, 1))
    if gf:
        rec["drop"] = "physics_gate:" + gf[0]
    elif not b1_no_blocking(tr, w.props)[0]:
        rec["drop"] = "blocking"
    elif not b3_visible_cause(tr, w)[0]:
        rec["drop"] = "invisible_cause"
    elif not b9_rod_clearance(tr, w)[0]:
        rec["drop"] = "rod_penetrated"
    elif not mf["ok"]:
        rec["drop"] = "too_little_motion"
    elif traj_dir:
        np.savez_compressed(Path(traj_dir) / f"{idx:05d}.npz", positions=np.asarray(tr["positions"], np.float32),
                            names=np.array([str(x) for x in tr["names"]]), fps=int(tr["fps"]))
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mid", required=True)
    ap.add_argument("--k", type=int, default=4, help="points per axis (uniform, including both ends)")
    ap.add_argument("--tiers", default="0.004,0.024")
    ap.add_argument("--axis", action="append", default=[], help="temporary axis range override: name=lo:hi (repeatable)")
    ap.add_argument("--seconds", type=float, default=7.0)
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--out", required=True)
    ap.add_argument("--traj-dir", default="", help="if given, save the full trajectory of passing configurations as <idx>.npz")
    a = ap.parse_args()
    from chainreaction.sim.spec import REGISTRY, load_all
    load_all()
    m = REGISTRY[a.mid]
    rng = {k: (ax.lo, ax.hi) for k, ax in m.axes.items()}
    for s in a.axis:
        k, v = s.split("="); lo, hi = v.split(":"); rng[k] = (float(lo), float(hi))
    grid = {k: np.linspace(lo, hi, a.k).tolist() for k, (lo, hi) in rng.items()}
    tiers = [float(x) for x in a.tiers.split(",")]
    if a.traj_dir:
        Path(a.traj_dir).mkdir(parents=True, exist_ok=True)
    jobs = [(a.mid, dict(zip(grid, vals)), t, a.seconds) for vals in itertools.product(*grid.values()) for t in tiers]
    jobs = [j + (i, a.traj_dir) for i, j in enumerate(jobs)]
    print(f"[scan] {a.mid} ({getattr(m, 'description', '')}): axes {json.dumps({k: [round(x, 3) for x in v] for k, v in grid.items()}, ensure_ascii=False)}; table tiers {tiers}; {len(jobs)} points", flush=True)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    recs = []
    with ProcessPoolExecutor(a.workers) as ex, open(out, "w") as f:
        for r in ex.map(_one, jobs, chunksize=1):
            recs.append(r); f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ok = [r for r in recs if "drop" not in r]
    print(f"[scan] passed {len(ok)}/{len(recs)}; rejection reasons {dict(Counter(r['drop'] for r in recs if 'drop' in r).most_common())}")
    print(f"[scan] outcomes of passing points {dict(Counter(r['outcome'] for r in ok))}; without contact {sum(1 for r in ok if r['n_contact_frames'] == 0)}")
    vs = [r["visible_s"] for r in ok if r.get("visible_s") is not None]
    if vs:
        print(f"[scan] visible motion seconds: median {np.median(vs):.2f}  p90 {np.percentile(vs, 90):.2f}")
    for k in grid:
        print(f"[scan] per axis {k}:")
        for x in grid[k]:
            rr = [r for r in recs if abs(r["cfg"][k] - x) < 1e-12]
            oo = [r for r in rr if "drop" not in r]
            print(f"   {k}={x:.3f}  passed {len(oo)}/{len(rr)}  outcomes {dict(Counter(r['outcome'] for r in oo))}  dropped {dict(Counter(r['drop'] for r in rr if 'drop' in r).most_common(3))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
