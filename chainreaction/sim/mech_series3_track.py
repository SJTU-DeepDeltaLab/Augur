"""Third-series building block: curved rail (hairpin bend), with two families (balls on the return lane hitting a target,
rear-end collisions in the bend). The bend is an outer wall of short wooden pieces turning 180 deg.
"""
from __future__ import annotations

import math

import numpy as np

from .mech_series2_lib import HIT_X, _place, incident, new_world, same_lane, target
from .spec import Axis, classifier, mechanism
from .world import Prop, World

RAIL_H, RAIL_T = 0.042, 0.010


def u_turn(w: World, *, xc: float, r_lane: float, r_ball: float, n_seg: int = 14, entry_len: float = 0.12) -> None:
    """Outer wall: centre (xc, 0), radius r_lane + r_ball + 6 mm, from -90 deg (outgoing lane, y < 0) to +90 deg (return lane,
        y > 0) on the +x side.
    """
    top = w.table_top_z
    r_wall = r_lane + r_ball + 0.006
    seg = 2 * math.pi * r_wall / 2 / n_seg * 1.12
    for i in range(n_seg):
        th = -math.pi / 2 + (i + 0.5) * math.pi / n_seg
        cx, cy = xc + r_wall * math.cos(th), r_wall * math.sin(th)
        yaw = th + math.pi / 2
        w.props.append(Prop(f"rail:bend{i:02d}", "box", (cx, cy, top + RAIL_H / 2 - 0.001),
                            (seg, RAIL_T, RAIL_H), (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)), "rail", "wood", ""))
    w.props.append(Prop("rail:in", "box", (xc - entry_len / 2, -r_wall, top + RAIL_H / 2 - 0.001),
                        (entry_len, RAIL_T, RAIL_H), (1.0, 0.0, 0.0, 0.0), "rail", "wood", ""))
    w.props.append(Prop("rail:out", "box", (xc - entry_len / 2, +r_wall, top + RAIL_H / 2 - 0.001),
                        (entry_len, RAIL_T, RAIL_H), (1.0, 0.0, 0.0, 0.0), "rail", "wood", ""))


def _hit(tr, a, b) -> bool:
    for d in (tr.get("frame_contacts") or []):
        for key in d:
            ks = key.split("|")
            if a in ks and b in ks:
                return True
    return False


def _travel(tr, who) -> float:
    names = [str(x) for x in tr["names"]]
    P = np.asarray(tr["positions"], float); k = names.index(who)
    return float(np.linalg.norm(P[-1, k, :2] - P[0, k, :2]))


def _final(tr, who):
    names = [str(x) for x in tr["names"]]
    return np.asarray(tr["positions"], float)[-1, names.index(who)]



R_BALL = 0.030


def _mk_uturn(inc_mat, tgt_kind, tgt_mat):
    def build(p, w):
        w = new_world()
        rl = p["R"]
        incident(w, "A", "ball", v=p["v"], y=-rl, mat=inc_mat, tint=0)
        xc = HIT_X + 0.06
        u_turn(w, xc=xc, r_lane=rl, r_ball=R_BALL)
        target(w, "B", tgt_kind, x=xc - p["dx"], y=+rl, mat=tgt_mat, tint=1)
        w.ramp("catch_ramp", xc - p["dx"] - 0.20 - 0.125, +rl, run=0.25, drop=0.06, width=0.16, d=+1, mat="wood", kind="terrain")
        w.motion_axis_deg = 0.0
        return w
    return build


def _cls_uturn(tr, ev):
    if _hit(tr, "A", "B"):
        d = _travel(tr, "B")
        return "hits_B_far" if d >= 0.10 else "hits_B_short"
    x, y = float(_final(tr, "A")[0]), float(_final(tr, "A")[1])
    return "exits_misses" if y > 0.03 else "stalls_in_bend"


_T6 = [("N060", "steel", "ball", "wood", "a steel ball enters a U-turn, turns 180 deg and comes out on the return lane to hit the wooden ball waiting there"),
       ("N061", "wood", "ball", "wood", "a wooden ball goes through a U-turn and hits a wooden ball"),
       ("N062", "nylon", "low_block", "wood", "a nylon ball goes through a U-turn and hits a low wooden block"),
       ("N063", "steel", "domino", "wood", "a steel ball goes through a U-turn and knocks over a domino"),
       ("N064", "steel", "lying_cylinder", "wood", "a steel ball goes through a U-turn and hits a lying cylinder"),
       ("N065", "glass", "ball", "nylon", "a glass ball goes through a U-turn and hits a nylon ball"),
       ("N066", "wood", "domino", "wood", "a wooden ball goes through a U-turn and knocks over a domino"),
       ("N067", "nylon", "ball", "wood", "a nylon ball goes through a U-turn and hits a wooden ball"),
       ("N068", "steel", "standing_cylinder", "wood", "a steel ball goes through a U-turn and knocks over a standing cylinder"),
       ("N069", "wood", "low_block", "nylon", "a wooden ball goes through a U-turn and hits a nylon block")]


def _reg6():
    for mid, im, tk, tm, description in _T6:
        mechanism(mid=mid, bodies=2, group="v3-N6 U-turn", description=description, observables=["C", "T", "P", "D"],
                  outcomes=["hits_B_far", "hits_B_short", "exits_misses", "stalls_in_bend"],
                  axes={"v": Axis(0.40, 0.78, unit="m/s", decision=True, why="speed entering the bend: rolling along the wall loses speed, slow balls stop in the bend, fast ones leave it and push the target far; the outcome flips here"),
                        "R": Axis(0.10, 0.16, unit="m", why="lane radius of the bend (smaller turns sharper and loses more)"),
                        "dx": Axis(0.10, 0.22, unit="m", why="distance of the target from the bend exit on the return lane")},
                  claims=["move A"], gate_kwargs={"G6_main_event_window": {"hi": 5.0}, "G4_unexplained_turn": {"cum_deg": 30.0}},
                  notes=f"hairpin bend: A=ball({im}) B={tk}({tm})")(_mk_uturn(im, tk, tm))
        classifier(mid)(_cls_uturn)


#

def _mk_bend_chase(front_mat, rear_mat, front_kind="ball", rear_kind="ball"):
    def build(p, w):
        w = new_world()
        rl = p["R"]
        same_lane(w, front_kind, rear_kind, drop=p["drop"], f_front=p["f_front"], front_mat=front_mat, rear_mat=rear_mat)
        for pr in w.props:
            pr.pos = (pr.pos[0], pr.pos[1] - rl, pr.pos[2])
        for b in w.bodies:
            b.pos = (b.pos[0], b.pos[1] - rl, b.pos[2])
        xc = HIT_X + 0.10
        u_turn(w, xc=xc, r_lane=rl, r_ball=R_BALL, entry_len=0.10)
        w.ramp("catch_ramp", xc - 0.30 - 0.125, +rl, run=0.25, drop=0.06, width=0.16, d=+1, mat="wood", kind="terrain")
        w.motion_axis_deg = 0.0
        return w
    return build


def _cls_bend_chase(tr, ev):
    hits = [e for e in ev if set(e["pair"]) == {"A", "B"}]
    if not hits:
        return "no_catch"
    names = [str(x) for x in tr["names"]]; P = np.asarray(tr["positions"], float)
    f = int(hits[0]["t0"] * float(tr["fps"])); ib = names.index("B")
    y = float(P[f, ib, 1])
    return "catches_after_bend" if y > 0.02 else ("catches_in_bend" if P[f, ib, 0] > HIT_X + 0.04 else "catches_before_bend")


_T7 = [("N070", "steel", "steel", "two steel balls enter a U-turn one after the other; the rear ball catches up with the front ball inside the bend"),
       ("N071", "wood", "wood", "two wooden balls enter a U-turn one after the other; the rear ball chases the front ball"),
       ("N072", "wood", "steel", "a wooden ball in front and a steel ball behind enter a U-turn"),
       ("N073", "nylon", "nylon", "two nylon balls enter a U-turn one after the other"),
       ("N074", "nylon", "steel", "a nylon ball in front and a steel ball behind enter a U-turn"),
       ("N075", "wood", "nylon", "a wooden ball in front and a nylon ball behind enter a U-turn"),
       ("N076", "glass", "steel", "a glass ball in front and a steel ball behind enter a U-turn"),
       ("N077", "steel", "wood", "a steel ball in front and a wooden ball behind enter a U-turn"),
       ("N078", "nylon", "wood", "a nylon ball in front and a wooden ball behind enter a U-turn"),
       ("N079", "wood", "glass", "a wooden ball in front and a glass ball behind enter a U-turn")]


def _reg7():
    for mid, fm, rm, description in _T7:
        mechanism(mid=mid, bodies=2, group="v3-N7 chase in a bend", description=description, observables=["C", "T", "O", "D"],
                  outcomes=["catches_before_bend", "catches_in_bend", "catches_after_bend", "no_catch"],
                  axes={"f_front": Axis(0.30, 0.90, unit="x ramp length", decision=True, why="how far down the ramp the leading ball sits (lower = slower): low positions are caught before the bend, high ones in or after the bend; the outcome flips here"),
                        "drop": Axis(0.03, 0.06, unit="m", why="drop of the launch ramp"),
                        "R": Axis(0.11, 0.16, unit="m", why="lane radius of the bend")},
                  claims=["touch A B"], gate_kwargs={"G6_main_event_window": {"hi": 5.5}, "G4_unexplained_turn": {"cum_deg": 30.0}},
                  notes=f"rear-end in a bend: front=ball({fm}) rear=ball({rm})")(_mk_bend_chase(fm, rm))
        classifier(mid)(_cls_bend_chase)


_reg6(); _reg7()
