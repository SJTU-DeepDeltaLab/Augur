"""Second series, groups 15-18 (V141-V180): four pendulum families.

Pendulums are MJCF bodies with a hinge and a visible capsule rod; the bob hits its target at the lowest point of the
swing. Impact time T/4 and speed v = sqrt(2 g L (1 - cos(theta0))) follow from length and release angle.
"""
from __future__ import annotations

import math

import numpy as np

from .mech_series2_lib import PEND_R, new_world, pend_hit_speed, pend_period, pendulum_hits, ramp_hits_pendulum, two_pendulums
from .spec import Axis, classifier, mechanism

G15 = "v2-15 pendulum bob hits a resting target"
G16 = "v2-16 body on a ramp hits a hanging pendulum bob"
G17 = "v2-17 a moving pendulum bob and a body on a ramp collide"
G18 = "v2-18 collisions between two pendulum bobs"


def _mk_pend_hits(tk, sc=1.0, tm="wood", pm="steel"):
    def build(p, w):
        w = new_world()
        return pendulum_hits(w, p["L"], p["theta0"], tk, gap=p["gap"], mat=pm,
                             tgt_mat=tm, tgt_scale=sc)
    return build


def _mk_ramp_pend(ik, imat, pm="steel", th0=0.0):
    def build(p, w):
        w = new_world()
        return ramp_hits_pendulum(w, ik, p["L"], v_hit=p["v_A"], inc_mat=imat,
                                  pend_mat=pm, theta0_deg=th0)
    return build


def _mk_two_pend(ma, mb):
    def build(p, w):
        w = new_world()
        return two_pendulums(w, p["L"], p["theta0"], gap=p["gap"],
                             mat_a=ma, mat_b=mb)
    return build


def _ax_pend_hits():
    return {"L": Axis(0.26, 0.40, unit="m",
                      why="pendulum length (period T = 2 pi sqrt(L/g), impact at T/4 = 0.256-0.317 s; enters the impact speed)"),
            "theta0": Axis(4.0, 24.0, unit="deg", decision=True,
                           why="release angle, the real decision axis of this family: the impact at the lowest point has v = sqrt(2 g L (1 - cos(theta0))) (L=0.33: 4 deg -> 0.16 m/s, cannot push; 24 deg -> 0.83 m/s, pushes far)"),
            "gap": Axis(0.012, 0.030, unit="m",
                        why="gap from the bob's rest point to the target surface (shifts the impact phase slightly, the impact stays at the lowest point)")}


def _ax_ramp_pend():
    return {"v_A": Axis(0.18, 0.43, unit="m/s", why="arrival speed (upper bound 0.43 because the launch ramp must also make up the flat-run losses within the ramp calibration range)"),
            "L": Axis(0.20, 0.45, unit="m", decision=True,
                      why="pendulum length = effective inertia arm of the bob: short pendulums are pushed away and swing high, long ones barely move and the incoming body bounces back; the outcome flips here")}


def _ax_two_pend():
    return {"L": Axis(0.40, 0.58, unit="m",
                      why="length of both pendulums (lower bound 0.40 so that the impact at T/4 comes late enough)"),
            "theta0": Axis(12.0, 26.0, unit="deg",
                           why="release angle of A (impact speed; upper bound keeps the struck pendulum within its stand)"),
            "gap": Axis(0.000, 0.028, unit="m", decision=True,
                        why="gap between the two bobs at rest: 0 = touching like a Newton's cradle (instant transfer), larger gaps make A swing further first and both move after the collision; the outcome flips here")}


def _cls_push(tr, ev, who="B"):
    P = np.asarray(tr["positions"], float); n = list(tr["names"])
    if who not in n:
        return "no_target"
    k = n.index(who)
    d = float(np.linalg.norm(P[:, k, :2] - P[0, k, :2], axis=1).max())
    return "pushed_far" if d > 0.12 else ("pushed" if d > 0.02 else "barely")


def _cls_swing(tr, ev, who="P"):
    """How high the struck bob swings (maximum horizontal deviation from the lowest point)."""
    P = np.asarray(tr["positions"], float); n = list(tr["names"])
    k = n.index(who)
    dx = float(np.abs(P[:, k, 0] - P[0, k, 0]).max())
    if not ev:
        return "no_hit"
    return "swings_high" if dx > 0.10 else ("swings" if dx > 0.03 else "barely_moves")


def _cls_transfer(tr, ev):
    """Two pendulums: how much B swings after being hit."""
    P = np.asarray(tr["positions"], float); n = list(tr["names"])
    if "B" not in n:
        return "no_target"
    k = n.index("B")
    dx = float(np.abs(P[:, k, 0] - P[0, k, 0]).max())
    return "B_swings_high" if dx > 0.09 else ("B_swings" if dx > 0.025 else "B_barely")


#
#
#

_T15 = [("ball", "nylon", "steel", 1.00), ("low_block", "wood", "steel", 1.00),
        ("domino", "wood", "steel", 1.00), ("lying_cylinder", "nylon", "steel", 1.00),
        ("standing_cylinder", "wood", "glass", 1.00), ("disc", "nylon", "steel", 1.00),
        ("ring", "wood", "nylon", 1.00), ("rounded_block", "rubber", "steel", 1.00),
        ("ball", "glass", "wood", 1.25), ("low_block", "nylon", "glass", 1.25)]
#
_T16 = [("ball", "steel", "steel"), ("block", "nylon", "nylon"),
        ("cylinder", "wood", "nylon"), ("ring", "wood", "wood"),
        ("disc", "nylon", "wood"), ("ball", "glass", "glass"),
        ("ball", "wood", "wood"), ("block", "nylon", "glass"),
        ("cylinder", "nylon", "steel"), ("ball", "steel", "wood")]
_T17 = [("ball", "steel", "glass", 16.0), ("ring", "nylon", "wood", 16.0),
        ("cylinder", "wood", "wood", 16.0), ("ball", "glass", "nylon", 16.0),
        ("ring", "wood", "wood", 22.0), ("cylinder", "glass", "nylon", 22.0),
        ("ball", "wood", "wood", 22.0), ("ring", "steel", "nylon", 22.0),
        ("cylinder", "nylon", "glass", 28.0), ("ball", "steel", "steel", 28.0)]
_T18 = [("steel", "steel"), ("steel", "wood"), ("wood", "steel"),
        ("steel", "glass"), ("glass", "steel"), ("steel", "nylon"),
        ("nylon", "steel"), ("glass", "wood"), ("wood", "glass"),
        ("rubber", "wood")]

ROWS = []
for i, (tk, tm, pm, sc) in enumerate(_T15):
    ROWS.append((f"V{141+i:03d}", G15, f"the pendulum bob swings to its lowest point and hits the resting {tk} ({tm})",
                 "ph", tk, sc, pm, tm, 0.0))
for i, (ik, im, pm) in enumerate(_T16):
    ROWS.append((f"V{151+i:03d}", G16, f"the {ik} ({im}) on the ramp hits the hanging pendulum bob ({pm}) at rest",
                 "rp", ik, 1.0, pm, im, 0.0))
for i, (ik, im, pm, th) in enumerate(_T17):
    ROWS.append((f"V{161+i:03d}", G17, f"the swinging pendulum bob ({pm}, {th:.0f} deg) collides head-on with the {ik} ({im}) on the ramp",
                 "rp2", ik, 1.0, pm, im, th))
for i, (ma, mb) in enumerate(_T18):
    ROWS.append((f"V{171+i:03d}", G18, f"two pendulum bobs collide ({ma} hits {mb})", "tp", ma, 1.0, mb, "", 0.0))

_keys = [r[3:] for r in ROWS]
assert len(set(map(str, _keys))) == len(_keys), "duplicate rows in the pendulum table"


def _register():
    for (mid, grp, description, topo, a, sc, b, c, th) in ROWS:
        if topo == "ph":
            build = _mk_pend_hits(a, sc, tm=c, pm=b)
            axes, cls = _ax_pend_hits(), _cls_push
            outs, nb, claims = ["pushed_far", "pushed", "barely"], 2, ["touch P B"]
        elif topo in ("rp", "rp2"):
            build = _mk_ramp_pend(a, c, pm=b, th0=th)
            axes, cls = _ax_ramp_pend(), _cls_swing
            outs, nb, claims = ["swings_high", "swings", "barely_moves", "no_hit"], 2, \
                ["touch A P"]
        else:
            build, axes, cls = _mk_two_pend(a, b), _ax_two_pend(), _cls_transfer
            outs, nb, claims = ["B_swings_high", "B_swings", "B_barely"], 2, ["touch A B"]
        #
        #
        gk = {"G6_main_event_window": {"lo": 0.20}} if topo in ("ph", "tp") else {}
        mechanism(mid=mid, bodies=nb, group=grp, description=description, observables=["C", "T", "A", "P"],
                  outcomes=outs, axes=axes, claims=claims, gate_kwargs=gk,
                  notes=f"pendulum topology={topo}")(build)
        classifier(mid)(cls)


_register()
