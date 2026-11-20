"""Second series, groups 8 and 20 (V181-V200): back-and-forth in a V valley, short mixed-material collision chains.

A V valley made of two opposite straight ramps replaces curved tracks (which would need curved geometry).
"""
from __future__ import annotations

import numpy as np

from .mech_series2_lib import chain_of_three, new_world, v_valley
from .spec import Axis, classifier, mechanism

G8 = "v2-8 shuttling in V-valleys and U-channels"
G20 = "v2-20 short collision chains of mixed materials"
G21 = "v2-21 V-valley (supplement): targets of different materials"
G22 = "v2-22 transfer chains of mixed materials (supplement)"


def _mk_valley(ik, tk, imat, sc=1.0, tm="wood"):
    def build(p, w):
        w = new_world()
        return v_valley(w, ik, tk, drop=p["drop"], run=p["run"], tgt_at=p["tgt_at"],
                        inc_mat=imat, tgt_mat=tm, tgt_scale=sc)
    return build


def _mk_chain(ik, kinds, imat):
    def build(p, w):
        w = new_world()
        return chain_of_three(w, ik, kinds, v=p["v_A"], pitch=p["pitch"], inc_mat=imat)
    return build


def _ax_valley():
    return {"drop": Axis(0.018, 0.055, unit="m",
                         why="drop of both valley sides = release height (sets the floor speed v = sqrt(2 g drop / 1.4))"),
            "run": Axis(0.26, 0.42, unit="m",
                        why="horizontal span of each ramp (lower bound 0.26 keeps the main event after 0.8 s)"),
            "tgt_at": Axis(0.02, 0.16, unit="m", decision=True,
                           why="distance of the target from the valley floor: close targets are hit at full speed, far ones are reached while the ball is already climbing with little speed left; the outcome flips here")}


def _ax_chain():
    return {"v_A": Axis(0.22, 0.43, unit="m/s", why="arrival speed (upper bound 0.43 because the launch ramp must also make up the flat-run losses within the ramp calibration range)"),
            "pitch": Axis(0.012, 0.090, unit="m", decision=True,
                          why="gap between neighbouring links: close passes the impulse to the end, far breaks the chain at some link (which link is the outcome)")}


def _cls_valley(tr, ev):
    P = np.asarray(tr["positions"], float); n = list(tr["names"])
    if not ev:
        return "no_hit"
    k = n.index("B")
    d = float(np.linalg.norm(P[:, k, :2] - P[0, k, :2], axis=1).max())
    return "knocked_out" if d > 0.10 else ("nudged" if d > 0.02 else "barely")


def _cls_chain(tr, ev):
    pr = {tuple(sorted(e["pair"])) for e in ev}
    if ("A", "B") not in pr:
        return "no_start"
    if ("B", "C") not in pr:
        return "break_1"
    return "reach_D" if ("C", "D") in pr else "break_2"


_VAL = [("ball", "ball"), ("ball", "low_block"), ("ball", "domino"),
        ("ball", "lying_cylinder"), ("cylinder", "ball"), ("cylinder", "low_block"),
        ("ball", "standing_cylinder"), ("ball", "rounded_block"), ("cylinder", "domino"), ("cylinder", "standing_cylinder")]
_CHAIN = [["ball", "ball", "ball"], ["low_block", "ball", "low_block"],
          ["domino", "domino", "domino"], ["ball", "low_block", "ball"],
          ["lying_cylinder", "ball", "lying_cylinder"], ["ball", "domino", "ball"],
          ["low_block", "low_block", "low_block"], ["ball", "ring", "ball"],
          ["rounded_block", "ball", "rounded_block"], ["ball", "lying_cylinder", "domino"]]
_IMAT = {"ball": "steel", "block": "nylon", "cylinder": "wood",
         "ring": "wood", "disc": "nylon"}

#
#
_VAL_X = [("ball", "domino", "rubber"), ("cylinder", "low_block", "nylon"),
          ("ball", "low_block", "rubber"), ("cylinder", "rounded_block", "wood")]
_CHAIN_X = [["ball", "ball", "low_block"],
            ["domino", "ball", "domino"],
            ["low_block", "ball", "ring"],
            ["rounded_block", "ball", "disc"]]

ROWS = []
for i, (ik, tk) in enumerate(_VAL):
    ROWS.append((f"V{181+i:03d}", G8, f"V-valley: the {ik} is released, rolls down, shuttles in the valley and hits the {tk}",
                 "valley", ik, tk))
for i, ks in enumerate(_CHAIN):
    ROWS.append((f"V{191+i:03d}", G20, f"mixed short chain: a ball hits {'→'.join(ks)}", "chain", "ball", ks))
for i, (ik, tk, tm) in enumerate(_VAL_X):
    ROWS.append((f"V{201+i:03d}", G21, f"V-valley ({tm} target): the {ik} is released, rolls down, shuttles in the valley and hits the {tk}",
                 "valley", ik, tk, tm))
for i, ks in enumerate(_CHAIN_X):
    ROWS.append((f"V{205+i:03d}", G22, f"mixed chain (supplement): a ball hits {'→'.join(ks)}", "chain", "ball", ks, ""))

ROWS = [r if len(r) == 7 else (*r, "") for r in ROWS]
_k = [r[3:] for r in ROWS]
assert len(set(map(str, _k))) == len(_k), "duplicate rows in the g06 mechanism table"


def _register():
    for (mid, grp, description, topo, a, b, tm) in ROWS:
        if topo == "valley":
            build = _mk_valley(a, b, _IMAT[a], tm=(tm or "wood"))
            axes, cls = _ax_valley(), _cls_valley
            outs, nb, claims = ["knocked_out", "nudged", "barely", "no_hit"], 2, ["touch A B"]
            gk = {"G6_main_event_window": {"lo": 0.45}}
        else:
            build, axes, cls = _mk_chain(a, b, _IMAT[a]), _ax_chain(), _cls_chain
            outs, nb, claims = ["reach_D", "break_2", "break_1", "no_start"], 4, ["touch A B"]
            gk = {}
        mechanism(mid=mid, bodies=nb, group=grp, description=description, observables=["C", "T", "O", "P"],
                  outcomes=outs, axes=axes, claims=claims, gate_kwargs=gk,
                  notes=f"topology={topo}")(build)
        classifier(mid)(cls)


_register()
