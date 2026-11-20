"""Second series, groups 6, 9, 10 (V051-V080): crossings, one hits two, straight three-body transfer.

The decision axes of each topology are defined in `_axes_*`; pushing each to its end flips the outcome.
"""
from __future__ import annotations

import math

import numpy as np

from .mech_series2_lib import crossing, line_of_three, new_world, one_hits_two
from .spec import Axis, classifier, mechanism

GRP6 = "v2-6 crossings and T-junctions"
GRP9 = "v2-9 one incoming body hits two targets"
GRP10 = "v2-10 three-body transfer along a line"


def _mk_cross(ak, bk, amat, bmat, deg):
    def build(p, w):
        w = new_world(wide=True)
        return crossing(w, ak, bk, v_a=p["v_A"], v_b=p["v_A"] * p["v_ratio"],
                        cross_deg=deg, a_mat=amat, b_mat=bmat, dt_lead=p["lead_B"])
    return build


def _mk_two(ik, tk, imat, sc=1.0, tm="wood"):
    def build(p, w):
        w = new_world()
        return one_hits_two(w, ik, tk, v=p["v_A"], sep=p["sep"], dy=p["dy"],
                            inc_mat=imat, tgt_mat=tm, tgt_scale=sc)
    return build


def _mk_line(ik, tk, imat, sc=1.0, tm="wood"):
    def build(p, w):
        w = new_world()
        return line_of_three(w, ik, tk, v=p["v_A"], pitch=p["pitch"],
                             inc_mat=imat, tgt_mat=tm, tgt_scale=sc)
    return build


def _ax_cross():
    return {"v_A": Axis(0.18, 0.43, unit="m/s", why="arrival speed (upper bound 0.43 because the launch ramp must also make up the flat-run losses within the ramp calibration range)"),
            "v_ratio": Axis(0.5, 1.4, why="arrival speed ratio of B to A"),
            "lead_B": Axis(-0.45, 0.45, unit="s", decision=True,
                           why="how many seconds later B reaches the crossing than A (runs solved from the arrival times): 0 = simultaneous, always collide; both ends pass one after the other; time instead of distance because delivery times differ between materials")}


def _ax_two():
    return {"v_A": Axis(0.18, 0.43, unit="m/s", why="arrival speed (upper bound 0.43 because the launch ramp must also make up the flat-run losses within the ramp calibration range)"),
            "sep": Axis(0.012, 0.105, unit="m", decision=True,
                        why="surface gap between the two targets (not centre distance, which made wide targets overlap): narrow gaps push both, wide gaps let A pass between them; the outcome flips here"),
            "dy": Axis(-0.030, 0.030, unit="m", why="lateral offset of A (which target is hit first)")}


def _ax_line():
    return {"v_A": Axis(0.20, 0.43, unit="m/s", why="arrival speed (upper bound 0.43 because the launch ramp must also make up the flat-run losses within the ramp calibration range)"),
            "pitch": Axis(0.012, 0.140, unit="m", decision=True,
                          why="spacing of B and C: close spacing passes the impulse on to C, wide spacing stops B halfway and the chain breaks at the first link; the outcome flips here"),}


def _cls_cross(tr, events):
    if not events:
        return "miss"
    t0 = min(e["t0"] for e in events)
    V = np.asarray(tr["lin_vel"], float); n = list(tr["names"])
    k = n.index("A"); ang = abs(math.degrees(math.atan2(V[-1, k, 1], V[-1, k, 0])))
    return "A_deflected" if ang > 25 else "A_keeps"


def _cls_two(tr, events):
    P = np.asarray(tr["positions"], float); n = list(tr["names"])
    d = {x: float(np.linalg.norm(P[:, n.index(x), :2] - P[0, n.index(x), :2], axis=1).max())
         for x in ("B", "C") if x in n}
    hit = [x for x, v in d.items() if v > 0.02]
    return {0: "none", 1: "one_only", 2: "both"}[len(hit)]


def _cls_line(tr, events):
    pairs = {tuple(sorted(e["pair"])) for e in events}
    if ("A", "B") not in pairs:
        return "no_start"
    return "reach_C" if ("B", "C") in pairs else "break_at_B"


ROWS = [
    ("V051", GRP6, "two balls collide on tracks crossing at 90 deg", "cross", "ball", "ball", "steel", "steel", 90.0),
    ("V052", GRP6, "a ball and a lying cylinder collide at a 90 deg junction", "cross", "ball", "cylinder", "steel", "nylon", 90.0),
    ("V053", GRP6, "a ball and a lying cylinder collide at a 90 deg junction", "cross", "ball", "cylinder", "steel", "wood", 90.0),
    ("V054", GRP6, "two rings collide at a crossroads", "cross", "ring", "ring", "wood", "nylon", 90.0),
    ("V055", GRP6, "two cylinders collide on crossing tracks", "cross", "cylinder", "cylinder", "wood", "wood", 90.0),
    ("V056", GRP6, "a steel ball and a glass ball collide at the crossing point", "cross", "ball", "ball", "steel", "glass", 90.0),
    ("V057", GRP6, "a ball and a ring collide on tracks crossing at 45 deg", "cross", "ball", "ring", "steel", "wood", 45.0),
    ("V058", GRP6, "a ring hits a ball from the side at a 45 deg junction", "cross", "ring", "ball", "wood", "steel", 45.0),
    ("V059", GRP6, "a cylinder hits a ring from the side at a 60 deg junction", "cross", "cylinder", "ring", "wood", "wood", 60.0),
    ("V060", GRP6, "two balls graze on tracks meeting at an obtuse 135 deg angle", "cross", "ball", "ball", "steel", "glass", 135.0),
    ("V061", GRP9, "a ball hits centrally between two balls side by side (one in, two out)", "two", "ball", "ball", "steel", 1.0, "nylon"),
    ("V062", GRP9, "a ball hits two low wooden blocks side by side", "two", "ball", "low_block", "steel", 1.0, "wood"),
    ("V063", GRP9, "a ball hits two dominoes side by side", "two", "ball", "domino", "steel", 1.0, "rubber"),
    ("V064", GRP9, "a ball hits two lying cylinders side by side", "two", "ball", "lying_cylinder", "steel", 1.0, "glass"),
    ("V065", GRP9, "a sliding block hits two balls side by side", "two", "block", "ball", "nylon", 1.0, "wood"),
    ("V066", GRP9, "a sliding block hits two dominoes side by side", "two", "block", "domino", "nylon", 1.0, "nylon"),
    ("V067", GRP9, "a cylinder hits two wooden blocks side by side at once", "two", "cylinder", "low_block", "wood", 1.0, "wood"),
    ("V068", GRP9, "a cylinder hits two standing cylindrical cans side by side", "two", "cylinder", "standing_cylinder", "wood", 1.0, "rubber"),
    ("V069", GRP9, "a ball hits two flat discs side by side", "two", "ball", "disc", "steel", 1.0, "nylon"),
    ("V070", GRP9, "a ball hits two balls one size larger side by side", "two", "ball", "ball", "steel", 1.35, "wood"),
    ("V071", GRP10, "a ball hits two balls in a line: the impulse reaches the last ball", "line", "ball", "ball", "steel", 1.0, "nylon"),
    ("V072", GRP10, "a ball hits two wooden blocks in a line: does the chain carry on", "line", "ball", "low_block", "steel", 1.0, "wood"),
    ("V073", GRP10, "a ball hits two dominoes in a line: does the toppling reach the second one", "line", "ball", "domino", "steel", 1.0, "rubber"),
    ("V074", GRP10, "a ball hits two lying cylinders in a line", "line", "ball", "lying_cylinder", "steel", 1.0, "glass"),
    ("V075", GRP10, "a sliding block hits two balls in a line", "line", "block", "ball", "nylon", 1.0, "wood"),
    ("V076", GRP10, "a sliding block hits two dominoes in a line", "line", "block", "domino", "nylon", 1.0, "nylon"),
    ("V077", GRP10, "a cylinder hits two wooden blocks in a line", "line", "cylinder", "low_block", "wood", 1.0, "wood"),
    ("V078", GRP10, "a cylinder hits two balls in a line", "line", "cylinder", "ball", "wood", 1.0, "rubber"),
    ("V079", GRP10, "a ball hits two standing cylindrical cans in a line", "line", "ball", "standing_cylinder", "steel", 1.0, "nylon"),
    ("V080", GRP10, "a ball hits two balls one size larger in a line", "line", "ball", "ball", "steel", 1.30, "wood"),
]


def _register():
    for row in ROWS:
        mid, grp, description, topo = row[0], row[1], row[2], row[3]
        if topo == "cross":
            _, _, _, _, ak, bk, am, bm, deg = row
            build, axes, cls = _mk_cross(ak, bk, am, bm, deg), _ax_cross(), _cls_cross
            outs = ["A_deflected", "A_keeps", "miss"]; nb = 2
            claims = ["touch A B"]
        elif topo == "two":
            _, _, _, _, ik, tk, im, sc, tm = row
            build, axes, cls = _mk_two(ik, tk, im, sc, tm), _ax_two(), _cls_two
            outs = ["both", "one_only", "none"]; nb = 3
            claims = ["move A 150"]
        else:
            _, _, _, _, ik, tk, im, sc, tm = row
            build, axes, cls = _mk_line(ik, tk, im, sc, tm), _ax_line(), _cls_line
            outs = ["reach_C", "break_at_B", "no_start"]; nb = 3
            claims = ["touch A B"]
        waive = {"G4_unexplained_turn": "after an off-center or oblique collision the bodies turn about the vertical axis and their horizontal velocity directions turn continuously; that is the collision result itself"} if topo in ("cross", "two") else {}
        mechanism(mid=mid, bodies=nb, group=grp, description=description, observables=["C", "T", "O", "D"],
                  outcomes=outs, axes=axes, claims=claims, waive_gates=waive,
                  notes=f"topology={topo}")(build)
        classifier(mid)(cls)


_register()
