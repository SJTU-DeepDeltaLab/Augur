"""Expansion pipeline: one mechanism template -> 50-150 configurations, balanced over outcomes and mutually distinct.

  step 1  bisect along the decision axis to find where the outcome flips
  step 2  sample Easy / Near / Boundary on both sides of every boundary (balanced outcomes)
  step 3  spread the other axes with a Latin hypercube
  step 4  deduplicate in parameter space (Poisson disk), then by event graph + trajectory fingerprint, then visually
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

import numpy as np

from chainreaction.sim.spec import Axis, Mechanism


def latin_hypercube(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """LHS: every dimension uniformly stratified (less clumping than plain random sampling)."""
    out = np.empty((n, d))
    for j in range(d):
        cut = (np.arange(n) + rng.random(n)) / n
        out[:, j] = rng.permutation(cut)
    return out


def poisson_prune(U: np.ndarray, min_dist: float) -> np.ndarray:
    """Parameter-space deduplication: of two points closer than min_dist (normalised coordinates) only the first is kept
        (removes pseudo-diversity such as v = 1.001 / 1.002 / 1.003).
    """
    keep = []
    for i in range(len(U)):
        if all(np.linalg.norm(U[i] - U[j]) >= min_dist for j in keep):
            keep.append(i)
    return np.array(keep, dtype=int)


@dataclass
class Boundary:
    axis: str
    u_lo: float
    u_hi: float
    outcome_lo: str
    outcome_hi: str
    n_evals: int


def scan_decision_axis(mech: Mechanism, base_u: dict[str, float], run, *,
                       n_scan: int = 9) -> list[tuple[float, str]]:
    """Equally spaced coarse scan along the decision axis; returns [(normalised coordinate, outcome)]."""
    ax = mech.decision_axis()
    out = []
    for u in np.linspace(0.0, 1.0, n_scan):
        d = dict(base_u)
        d[ax] = float(u)
        out.append((float(u), run(d)))
    return out


def check_monotone_labels(scan: list[tuple[float, str]]) -> tuple[bool, str]:
    """General safeguard: outcomes must be piecewise contiguous along the decision axis. A sandwich A-B-A almost always means
        a broken classifier, not physics flipping back and forth (e.g. classifying head-on collisions by the angle between
        final velocities reads a large-offset graze as head-on).
    """
    labs = [s[1] for s in scan]
    seen_runs = []
    for l in labs:
        if not seen_runs or seen_runs[-1] != l:
            seen_runs.append(l)
    if len(seen_runs) != len(set(seen_runs)):
        return False, (f"outcomes are not piecewise contiguous along the decision axis: {' -> '.join(seen_runs)}. The same outcome in non-adjacent segments usually means the classifier merges two different physical situations")
    return True, " -> ".join(seen_runs)


def find_boundary(mech: Mechanism, base_u: dict[str, float], run, *,
                  n_scan: int = 9, n_bisect: int = 5,
                  scan: list | None = None) -> Boundary | None:
    """Coarse scan for the flip interval along the decision axis, then bisection. run(u_dict) -> outcome string; the coarse
        scan is needed because multi-class mechanisms can flip several times along the axis.
    """
    ax = mech.decision_axis()
    sc = scan if scan is not None else scan_decision_axis(mech, base_u, run, n_scan=n_scan)
    us = [s[0] for s in sc]
    labs = [s[1] for s in sc]
    flips = [i for i in range(len(sc) - 1) if labs[i] != labs[i + 1]]
    if not flips:
        return None
    i = flips[len(flips) // 2]
    lo, hi = float(us[i]), float(us[i + 1])
    lab_lo, lab_hi = labs[i], labs[i + 1]
    n = len(sc)
    for _ in range(n_bisect):
        mid = (lo + hi) / 2
        d = dict(base_u)
        d[ax] = mid
        lab = run(d)
        n += 1
        if lab == lab_lo:
            lo = mid
        elif lab == lab_hi:
            hi = mid
        else:
            hi, lab_hi = mid, lab
    return Boundary(ax, lo, hi, lab_lo, lab_hi, n)


LEVELS = [("Easy", 0.55), ("Near", 0.20), ("Boundary", 0.04)]


def find_all_boundaries(mech: Mechanism, base_u: dict[str, float], run, *,
                        n_scan: int = 9, n_bisect: int = 4,
                        scan: list | None = None) -> tuple[list[Boundary], list]:
    """Find every outcome flip along the decision axis, not only the middle one (a single boundary would miss classes of
        multi-class mechanisms; the specification asks for balanced sampling of every class).
    """
    ax = mech.decision_axis()
    sc = scan if scan is not None else scan_decision_axis(mech, base_u, run, n_scan=n_scan)
    us = [s[0] for s in sc]
    labs = [s[1] for s in sc]
    out = []
    for i in range(len(sc) - 1):
        if labs[i] == labs[i + 1]:
            continue
        lo, hi = float(us[i]), float(us[i + 1])
        lab_lo, lab_hi = labs[i], labs[i + 1]
        n = 0
        for _ in range(n_bisect):
            mid = (lo + hi) / 2
            d = dict(base_u); d[ax] = mid
            lab = run(d); n += 1
            if lab == lab_lo:
                lo = mid
            elif lab == lab_hi:
                hi = mid
            else:
                hi, lab_hi = mid, lab
        out.append(Boundary(ax, lo, hi, lab_lo, lab_hi, n))
    return out, sc


def _class_runs(scan):
    """Compress the coarse scan into contiguous segments [(outcome, u_start, u_end)]."""
    runs, cur = [], None
    for u, l in scan:
        if cur is None or cur[0] != l:
            if cur:
                runs.append(tuple(cur))
            cur = [l, u, u]
        else:
            cur[2] = u
    if cur:
        runs.append(tuple(cur))
    return runs


def plan_configs(mech: Mechanism, run, *, n_target: int = 100, seed: int = 0,
                 min_dist: float = 0.0, scan: list | None = None) -> dict:
    """Lay out n_target configurations of one mechanism that cover every outcome class.

        Decision-axis values: Near / Boundary on both sides of every boundary (hard samples next to the flip) and Easy in
        the centre of every class segment; other axes by Latin hypercube; then Poisson-disk deduplication.
    """
    rng = np.random.default_rng(seed)
    keys = list(mech.axes)
    if min_dist <= 0.0:
        min_dist = min(0.10, 0.85 / max(1.0, n_target) ** (1.0 / max(1, len(keys))))
    dec = mech.decision_axis()
    other = [k for k in keys if k != dec]
    notes = []

    base = {k: 0.5 for k in keys}
    bs, sc = find_all_boundaries(mech, base, run, scan=scan)
    ok_mono, mono_msg = check_monotone_labels(sc)
    if not ok_mono:
        notes.append(f"classifier is not monotonic along the decision axis: {mono_msg}")
    if not bs:
        notes.append("no outcome flip found along the decision axis: wrong axis or too narrow a range, the mechanism would have a single outcome; fix the template.")

    dec_us = []
    for lab, u0, u1 in _class_runs(sc):
        dec_us.append(((u0 + u1) / 2, "Easy", lab))
    n_sweep = max(8, int(math.ceil(n_target / 2)))
    for _u in np.linspace(0.03, 0.97, n_sweep):
        dec_us.append((float(_u), "Sweep", "?"))
    for b in bs:
        ub = (b.u_lo + b.u_hi) / 2
        for off, lv in ((0.06, "Near"), (0.015, "Boundary")):
            for side, lab in ((-1, b.outcome_lo), (+1, b.outcome_hi)):
                u = ub + side * off
                if 0.0 <= u <= 1.0:
                    dec_us.append((u, lv, lab))
    if not dec_us:
        dec_us = [(u, "Sweep", "?") for u in np.linspace(0.05, 0.95, 6)]
    dec_us.sort(key=lambda z: z[0])
    _rank = {"Boundary": 3, "Near": 2, "Easy": 1, "Sweep": 0}
    _merged = []
    for _u, _lv, _lab in dec_us:
        if _merged and abs(_u - _merged[-1][0]) < 0.02:
            if _rank.get(_lv, 0) > _rank.get(_merged[-1][1], 0):
                _merged[-1] = (_u, _lv, _lab)
            continue
        _merged.append((_u, _lv, _lab))
    dec_us = _merged

    BAND = {"Easy": 1.00, "Near": 0.45, "Boundary": 0.22, "Sweep": 1.00, "Space": 1.00}
    per = max(1, math.ceil(n_target / len(dec_us)))
    rows = []
    for u_dec, lv, expect in dec_us:
        U = latin_hypercube(per, max(1, len(other)), rng) if other else np.zeros((per, 1))
        w_band = BAND.get(lv, 1.0)
        for r in range(per):
            cfg = {}
            for j, k in enumerate(other):
                u = 0.5 + (float(U[r, j]) - 0.5) * w_band
                cfg[k] = mech.axes[k].at(min(1.0, max(0.0, u)))
            cfg[dec] = mech.axes[dec].at(u_dec)
            cfg["_level"] = lv
            cfg["_expect"] = expect
            rows.append(cfg)

    if other:
        U2 = latin_hypercube(n_target, len(keys), rng)
        for r in range(U2.shape[0]):
            cfg = {k: mech.axes[k].at(float(U2[r, j])) for j, k in enumerate(keys)}
            cfg["_level"] = "Space"
            cfg["_expect"] = "?"
            rows.append(cfg)

    Un = np.array([[mech.axes[k].u_of(r[k]) for k in keys] for r in rows])
    keep = poisson_prune(Un, min_dist)
    rows = [rows[i] for i in keep]
    _rk = {"Boundary": 0, "Near": 1, "Easy": 2, "Sweep": 3, "Space": 4}
    rows.sort(key=lambda r: _rk.get(r.get("_level", "Space"), 9))
    if len(rows) < n_target * 0.6:
        notes.append(f"only {len(rows)}/{n_target} left after deduplication: the parameter space is small; widen the axis ranges or lower min_dist (currently {min_dist})")

    return {"mid": mech.mid, "configs": rows[:n_target],
            "boundaries": [b.__dict__ for b in bs],
            "scan": [(round(u, 4), l) for u, l in sc],
            "monotone": ok_mono, "class_order": mono_msg, "notes": notes}


def traj_signature(tr: dict, outcome: str, events: list) -> str:
    """Fingerprint of event graph + outcome + coarse trajectory (8 time points x 20 mm grid); configurations with the same
        event graph and outcome and a close trajectory are kept once.
    """
    P = np.asarray(tr["positions"], float)
    idx = np.linspace(0, len(P) - 1, 8).astype(int)
    grid = np.round(P[idx, :, :2] / 0.02).astype(int)
    eg = "|".join(f"{e['pair'][0]}-{e['pair'][1]}@{round(e['t0'], 1)}" for e in events)
    raw = json.dumps({"o": outcome, "e": eg, "g": grid.tolist()}, sort_keys=True)
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def dedupe_by_trajectory(items: list[dict]) -> list[dict]:
    seen, out = set(), []
    for it in items:
        s = it["signature"]
        if s in seen:
            continue
        seen.add(s)
        out.append(it)
    return out


def outcome_balance(items: list[dict]) -> dict:
    from collections import Counter
    c = Counter(i["outcome"] for i in items)
    n = sum(c.values()) or 1
    return {"counts": dict(c),
            "max_share": round(max(c.values()) / n, 3) if c else 1.0,
            "n_classes": len(c)}


def visual_distinct(items: list[dict], *, min_mm: float = 30.0,
                    min_frames: int = 8) -> tuple[list, int]:
    """Within one mechanism, any two videos must look visibly different: the earlier deduplication levels work in parameter
        and world space and cannot catch "slightly different but indistinguishable"; this compares trajectories converted
        to pixels at the most conservative framing.
    """
    kept, dropped = [], 0
    for it in items:
        a = np.asarray(it.get("traj") or [], float)
        if a.size == 0:
            kept.append(it)
            continue
        ok = True
        for k in kept:
            b = np.asarray(k.get("traj") or [], float)
            if b.shape != a.shape:
                continue
            d = np.linalg.norm(a - b, axis=-1)
            n_vis = int((d.max(axis=1) >= min_mm / 1000.0).sum())
            if n_vis < min_frames:
                ok = False
                break
        if ok:
            kept.append(it)
        else:
            dropped += 1
    return kept, dropped
