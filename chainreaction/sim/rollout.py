"""Final-round simulation of one configuration, its render spec, and the per-mechanism cap.

roll((sid, mid, cfg, seconds, table_mu_r)):
    build the scene of mechanism `mid` with parameters `cfg`, simulate `seconds` with Genesis (engine.rollout),
    cut the clip (clip._trim_still_tail: last visible motion + 0.3 s, at least 1.2 s), keep the full trajectory as
    full_positions / full_quaternions, save <ROLL>/<sid>.npz, run the gates and the outcome classifier, and return
    a record with the trajectory bounding box (for the per-mechanism framing), frames, outcome, t_main, gate_fail.
spec_one((sid, mid, cfg, bbox, seconds, table_mu_r)):
    write <SPEC>/<sid>__spec.json using the framing box shared by all configurations of the mechanism.
_cap_per_mech(rows, cap):
    keep at most `cap` configurations per mechanism, stratified by (outcome, level, table friction tier).

Output directories come from CHAINREACTION_ROLL_DIR / CHAINREACTION_SPEC_DIR (set by the drivers before importing
this module), defaulting to outputs/rollouts and outputs/specs.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ROLL = Path(os.environ["CHAINREACTION_ROLL_DIR"]) if os.environ.get("CHAINREACTION_ROLL_DIR") else Path("outputs/rollouts")
SPEC = Path(os.environ["CHAINREACTION_SPEC_DIR"]) if os.environ.get("CHAINREACTION_SPEC_DIR") else Path("outputs/specs")


def _load():
    from chainreaction.sim.spec import load_all
    return load_all()


def roll(args):
    """First pass: build the scene, simulate, cut the clip, save the npz; returns the trajectory bounding box of this item."""
    sid, mid, cfg, seconds, table_mu_r = args
    import sys
    sys.path.insert(0, str(REPO))
    from chainreaction.sim import engine, observe
    from chainreaction.sim.clip import _trim_still_tail
    from chainreaction.sim.spec import REGISTRY
    from chainreaction.sim.world import World
    _load()
    m = REGISTRY[mid]
    rec = {"sid": sid, "mid": mid}
    t0 = time.time()
    try:
        w = m.build(dict(cfg), World())
        # set after building: builders call new_world() themselves, so the World passed in is discarded
        if table_mu_r is not None:
            w.table_mu_r = float(table_mu_r)
        tr = engine.rollout(w, seconds=seconds)
        full = tr
        tr = _trim_still_tail(tr, keep_after_s=0.3, min_s=1.2)
        # The clip is cut at the last visible motion + 0.3 s, so clip length varies with the outcome; the full simulation
        # (--seconds) is stored as full_positions / full_quaternions so that fixed-length evaluation reads ground truth from it.
        tr = dict(tr, full_positions=full["positions"], full_quaternions=full["quaternions"])
        ROLL.mkdir(parents=True, exist_ok=True)
        engine.save(tr, ROLL / f"{sid}.npz")
        P = np.asarray(tr["positions"], float)
        cs = np.asarray(tr["char_size"], float).reshape(-1, 1) / 2.0
        rec["bb_lo"] = (P - cs[None, :, :]).reshape(-1, 3).min(axis=0).tolist()
        rec["bb_hi"] = (P + cs[None, :, :]).reshape(-1, 3).max(axis=0).tolist()
        # The framing box of a mechanism is the union over all its rendered configurations of both the trajectory box and the
        # action box (initial positions + prop geometry). Using the action box of each configuration alone made the camera vary
        # with the parameters and leak the outcome (camera position alone predicted the outcome in 32 of 173 mechanisms).
        ab_lo, ab_hi = w.action_bbox(pad=0.03)
        rec["ab_lo"], rec["ab_hi"] = list(ab_lo), list(ab_hi)
        rec["frames"] = int(len(P))
        ev = observe.contact_events(tr)
        pe = observe.primary_events(tr)
        g = observe.run_gates(tr, w.props, waive=m.waive_gates,
                              kwargs=getattr(m, "gate_kwargs", None))
        rec["outcome"] = m.classify(tr, ev)
        rec["t_main"] = pe[0]["t0"] if pe else None
        rec["gate_fail"] = [k for k, v in g.items() if k != "all_pass" and not v["pass"]]
    except Exception as e:                                    # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"[:140]
    rec["secs"] = round(time.time() - t0, 1)
    return rec


def spec_one(args):
    """Second pass: write the spec with the framing box shared by the mechanism (rebuilds the world, no simulation)."""
    sid, mid, cfg, bb, seconds, table_mu_r = args
    import sys
    sys.path.insert(0, str(REPO))
    from chainreaction.render import render_spec
    from chainreaction.sim.spec import REGISTRY
    from chainreaction.sim.world import World
    _load()
    try:
        w = REGISTRY[mid].build(dict(cfg), World())
        if table_mu_r is not None:
            w.table_mu_r = float(table_mu_r)      # the table look is chosen from it, see render_spec
        SPEC.mkdir(parents=True, exist_ok=True)
        render_spec.write(w, sid, SPEC, seconds=seconds,
                          traj_bbox=(tuple(bb[0]), tuple(bb[1])))
        return sid, None
    except Exception as e:                                     # noqa: BLE001
        return sid, f"{type(e).__name__}: {e}"[:120]


def _cap_per_mech(batch, cap):
    """Keep at most `cap` configurations per mechanism, stratified so that no outcome is dropped entirely.

        Taking a subset does not leak the outcome: the framing is the union over the mechanism, and all kept configurations
        of a mechanism are rendered together with the same framing.

        Strata: (outcome, difficulty level, table friction tier). Quotas are proportional to stratum size (largest
        remainder), at least 1 per stratum; within a stratum items are taken at equal spacing in their original order
        (the scan order along the decision axis), so that they spread over the axis.
    """
    import collections
    by = collections.defaultdict(list)
    for r in batch:
        by[r["mid"]].append(r)
    out = []
    for mid, rs in by.items():
        if len(rs) <= cap:
            out.extend(rs); continue
        strata = collections.defaultdict(list)
        for r in rs:
            strata[(r.get("expect_outcome"), r.get("level"), r.get("table_mu_r"))].append(r)
        keys = sorted(strata, key=lambda k: (-len(strata[k]), str(k)))
        raw = {k: cap * len(strata[k]) / len(rs) for k in keys}
        q = {k: max(1, int(raw[k])) for k in keys}
        while sum(q.values()) > cap:
            c = [k for k in keys if q[k] > 1]
            if not c:
                break                       # more strata than cap: one per stratum, truncated below
            q[max(c, key=lambda k: q[k])] -= 1
        while sum(q.values()) < cap:
            c = [k for k in keys if q[k] < len(strata[k])]
            if not c:
                break
            q[max(c, key=lambda k: len(strata[k]) - q[k])] += 1
        keep = []
        for k in keys:
            pool = strata[k]; t = min(q[k], len(pool))
            if t <= 0:
                continue
            idx = [0] if t == 1 else [round(j * (len(pool) - 1) / (t - 1)) for j in range(t)]
            keep.extend(pool[j] for j in sorted(set(idx)))
        keep.sort(key=lambda r: r["sid"])
        out.extend(keep[:cap])
    return out
