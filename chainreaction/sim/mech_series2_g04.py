"""Second series, groups 7 and 11-14 (V081-V140): merges, three bodies with a change of direction, collision clusters,
reaching a third object after the collision.

These groups reuse the existing topologies (merge = shallow crossing, three bodies = straight transfer, cluster =
one hits two) with other object kinds, spacings and angles.
"""
from __future__ import annotations

import math

import numpy as np

from .mech_series2_lib import HIT_X, crossing, incident_radius, line_of_three, new_world, one_hits_two, safe_tgt_mat, target, target_half, target_radius
from .spec import Axis, classifier, mechanism

G7 = "v2-7 Y-shaped merges and narrowing tracks"
G11 = "v2-11 short three-body chains with a change of direction"
G12 = "v2-12 small collision clusters"
G13 = "v2-13 target enters a second leg of travel after the collision"
G14 = "v2-14 can the struck body reach a distant third object"
G19 = "v2-19 three bodies with low contact surfaces"


def _mk_merge(ak, bk, am, bm, deg):
    def build(p, w):
        w = new_world(wide=True)
        return crossing(w, ak, bk, v_a=p["v_A"], v_b=p["v_A"] * p["v_ratio"],
                        cross_deg=deg, a_mat=am, b_mat=bm, dt_lead=p["lead_B"])
    return build


def _mk_line(ik, tk, im, sc=1.0, tm="wood", bent=False):
    def build(p, w):
        w = new_world()
        return line_of_three(w, ik, tk, v=p["v_A"], pitch=p["pitch"],
                             inc_mat=im, tgt_mat=tm, tgt_scale=sc,
                             dy_c=(p["dy_C"] if bent else 0.0))
    return build


def _mk_two(ik, tk, im, sc=1.0, tm="wood"):
    def build(p, w):
        w = new_world()
        return one_hits_two(w, ik, tk, v=p["v_A"], sep=p["sep"], dy=p["dy"],
                            inc_mat=im, tgt_mat=tm, tgt_scale=sc)
    return build


def _mk_reach(ik, tk, im, sc=1.0, tm="wood", tk_c=None):
    """After being hit, B travels some distance before it reaches C; `far` is the surface gap between B and C, and `tk_c`
        lets the third object be of a different kind than B.
    """
    kc = tk_c or tk
    tm = safe_tgt_mat(ik, im, tk, tm, sc)
    tm = safe_tgt_mat(ik, im, kc, tm, sc)
    def build(p, w):
        w = new_world()
        gx = HIT_X + incident_radius(ik) + target_radius(tk, sc) + 0.004
        target(w, "B", tk, x=gx, tint=1, scale=sc, mat=tm)
        cx = gx + target_half(tk, "x", sc) + p["far"] + target_half(kc, "x", sc)
        target(w, "C", kc, x=cx, tint=2, scale=sc, mat=tm)
        from .mech_series2_lib import incident as _inc
        _inc(w, "A", ik, v=p["v_A"], mat=im, tint=0)
        w.motion_axis_deg = 0.0
        return w
    return build


def _ax_merge():
    return {"v_A": Axis(0.18, 0.43, unit="m/s", why="arrival speed (upper bound 0.43 because the launch ramp must also make up the flat-run losses within the ramp calibration range)"),
            "v_ratio": Axis(0.5, 1.4, why="arrival speed ratio B/A"),
            "lead_B": Axis(-0.45, 0.45, unit="s", decision=True,
                           why="how many seconds later B reaches the merge point than A: 0 = simultaneous, always collide; both ends pass one after the other")}


def _ax_line():
    return {"v_A": Axis(0.20, 0.43, unit="m/s", why="arrival speed (upper bound 0.43 because the launch ramp must also make up the flat-run losses within the ramp calibration range)"),
            "pitch": Axis(0.012, 0.140, unit="m", decision=True,
                          why="surface gap between B and C: close passes the impulse to C, far stops B halfway; the outcome flips here")}


def _ax_line_bent():
    a = _ax_line()
    a["dy_C"] = Axis(0.012, 0.075, unit="m", decision=True,
                     why="lateral offset of the third object: after a central hit B moves straight, so the more C is offset the harder it is to reach (beyond the sum of the half widths it always misses); the outcome flips here")
    a["pitch"] = Axis(0.004, 0.070, unit="m",
                      why="surface gap between B and C (the decision axis of this group is the lateral offset)")
    return a


def _ax_two():
    return {"v_A": Axis(0.18, 0.43, unit="m/s", why="arrival speed (upper bound 0.43 because the launch ramp must also make up the flat-run losses within the ramp calibration range)"),
            "sep": Axis(0.012, 0.105, unit="m", decision=True,
                        why="surface gap between the two targets: narrow = one hits two, wide = passes between them (flip at twice the incoming radius, enclosed by 0.004-0.105); the outcome flips here"),
            "dy": Axis(-0.030, 0.030, unit="m", why="lateral offset of A")}


def _ax_reach():
    return {"v_A": Axis(0.22, 0.43, unit="m/s", why="arrival speed (upper bound 0.43 because the launch ramp must also make up the flat-run losses within the ramp calibration range)"),
            "far": Axis(0.012, 0.40, unit="m", decision=True,
                        why="surface gap between C and B: close gaps are always reached, far ones are not (rolling range d = v^2 / (2 (mu_r + 0.010) g) spans the boundary)")}


def _cls_merge(tr, ev):
    if not ev:
        return "miss"
    V = np.asarray(tr["lin_vel"], float); k = list(tr["names"]).index("A")
    return "A_deflected" if abs(math.degrees(math.atan2(V[-1, k, 1], V[-1, k, 0]))) > 25 else "A_keeps"


def _cls_line(tr, ev):
    pr = {tuple(sorted(e["pair"])) for e in ev}
    return "no_start" if ("A", "B") not in pr else ("reach_C" if ("B", "C") in pr else "break_at_B")


def _cls_two(tr, ev):
    P = np.asarray(tr["positions"], float); n = list(tr["names"])
    hit = sum(1 for x in ("B", "C") if x in n and
              float(np.linalg.norm(P[:, n.index(x), :2] - P[0, n.index(x), :2], axis=1).max()) > 0.02)
    return {0: "none", 1: "one_only", 2: "both"}[hit]


_INC = ["ball", "block", "cylinder", "ring", "disc"]
_IMAT = {"ball": "steel", "block": "nylon", "cylinder": "wood",
         "ring": "wood", "disc": "nylon"}
_TGT = ["ball", "low_block", "domino", "lying_cylinder", "standing_cylinder",
        "disc", "ring", "rounded_block"]

#
#     V091=V071  V101=V061  V111=V121  V131=V072 ...
ROWS = []
for i, (ak, bk, deg) in enumerate([
        ("ball", "ball", 20), ("ball", "ball", 35), ("ball", "ring", 25),
        ("ball", "cylinder", 30), ("ring", "ring", 20), ("ring", "ball", 35),
        ("cylinder", "cylinder", 25), ("cylinder", "ball", 30), ("ring", "cylinder", 25),
        ("cylinder", "ring", 30)]):
    ROWS.append((f"V{81+i:03d}", G7, f"Y-shaped merge ({deg} deg): the {ak} and the {bk} collide at the merge point",
                 "merge", ak, bk, deg, 1.0, "wood", None))
for i, (tk, tm) in enumerate([
        ("ball", "nylon"), ("low_block", "wood"), ("domino", "wood"),
        ("lying_cylinder", "nylon"), ("standing_cylinder", "wood"),
        ("disc", "nylon"), ("ring", "wood"), ("rounded_block", "nylon"),
        ("ball", "glass"), ("low_block", "rubber")]):
    ROWS.append((f"V{91+i:03d}", G11, f"short chain with a change of direction: a ball hits the {tk}, the third {tk} is deflected sideways",
                 "bent", "ball", tk, 0, 1.0, tm, None))
for i, (ik, tk, tm) in enumerate([
        ("ball", "ball", "nylon"), ("ball", "low_block", "wood"),
        ("ball", "domino", "nylon"), ("block", "ball", "wood"),
        ("block", "low_block", "nylon"), ("cylinder", "ball", "wood"),
        ("cylinder", "domino", "nylon"), ("ring", "ball", "rubber"),
        ("disc", "ball", "wood"), ("ball", "rounded_block", "wood")]):
    ROWS.append((f"V{101+i:03d}", G12, f"small collision cluster: the {ik} hits two scaled-down {tk} side by side",
                 "two", ik, tk, 0, 0.70, tm, None))
for i, (tk, kc, tm) in enumerate([
        ("ball", "low_block", "wood"), ("low_block", "ball", "nylon"),
        ("lying_cylinder", "domino", "wood"), ("disc", "ball", "nylon"),
        ("ring", "low_block", "wood"), ("ball", "domino", "glass"),
        ("low_block", "disc", "nylon"), ("domino", "ball", "wood"),
        ("rounded_block", "ring", "nylon"), ("ball", "standing_cylinder", "wood")]):
    ROWS.append((f"V{111+i:03d}", G13, f"two-leg travel after the collision: a ball hits the {tk}, the {tk} travels on and hits the {kc}",
                 "reach", "ball", tk, 0, 1.0, tm, kc))
for i, (ik, tk, tm) in enumerate([
        ("ball", "ball", "steel"), ("ball", "low_block", "nylon"),
        ("ball", "lying_cylinder", "wood"), ("block", "ball", "nylon"),
        ("cylinder", "ball", "glass"), ("ball", "disc", "nylon"),
        ("ball", "ring", "rubber"), ("cylinder", "low_block", "wood"),
        ("block", "low_block", "rubber"), ("ball", "rounded_block", "glass")]):
    ROWS.append((f"V{121+i:03d}", G14, f"can it reach: the {ik} hits the {tk}; can the {tk} travel to a distant object of the same kind",
                 "reach", ik, tk, 0, 1.0, tm, None))
for i, (tk, sc, tm) in enumerate([
        ("disc", 0.75, "nylon"), ("ring", 0.75, "wood"), ("low_block", 0.75, "rubber"),
        ("rounded_block", 0.75, "wood"), ("lying_cylinder", 0.75, "nylon"),
        ("disc", 1.30, "wood"), ("ring", 1.30, "nylon"), ("low_block", 1.30, "wood"),
        ("rounded_block", 1.30, "rubber"), ("lying_cylinder", 1.30, "wood")]):
    ROWS.append((f"V{131+i:03d}", G19, f"three bodies with low contact surfaces: a ball hits the {tk} scaled by {sc}, which passes it on to a third one",
                 "line", "ball", tk, 0, sc, tm, None))

_keys = [r[3:] for r in ROWS]
assert len(set(map(str, _keys))) == len(_keys), "duplicate rows in the mechanism table (renaming a row does not make a new mechanism)"


def _register():
    for (mid, grp, description, topo, a, b, deg, sc, tm, kc) in ROWS:
        if topo == "merge":
            build = _mk_merge(a, b, _IMAT[a], _IMAT[b], deg)
            axes, cls = _ax_merge(), _cls_merge
            outs, nb, claims = ["A_deflected", "A_keeps", "miss"], 2, ["touch A B"]
        elif topo == "line":
            build = _mk_line(a, b, _IMAT[a], sc, tm); axes, cls = _ax_line(), _cls_line
            outs, nb, claims = ["reach_C", "break_at_B", "no_start"], 3, ["touch A B"]
        elif topo == "bent":
            build = _mk_line(a, b, _IMAT[a], sc, tm, bent=True)
            axes, cls = _ax_line_bent(), _cls_line
            outs, nb, claims = ["reach_C", "break_at_B", "no_start"], 3, ["touch A B"]
        elif topo == "two":
            build = _mk_two(a, b, _IMAT[a], sc, tm); axes, cls = _ax_two(), _cls_two
            outs, nb, claims = ["both", "one_only", "none"], 3, ["move A 150"]
        else:
            build = _mk_reach(a, b, _IMAT[a], sc, tm, kc)
            axes, cls = _ax_reach(), _cls_line
            outs, nb, claims = ["reach_C", "break_at_B", "no_start"], 3, ["touch A B"]
        waive = {"G4_unexplained_turn": "after an oblique or off-center collision the bodies turn about the vertical axis and their velocity directions turn with them; that is the collision result itself"} \
            if topo in ("merge", "two", "bent") else {}
        mechanism(mid=mid, bodies=nb, group=grp, description=description, observables=["C", "T", "O", "D"],
                  outcomes=outs, axes=axes, claims=claims, waive_gates=waive,
                  notes=f"topology={topo}")(build)
        classifier(mid)(cls)


_register()
