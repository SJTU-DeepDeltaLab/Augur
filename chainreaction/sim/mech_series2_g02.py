"""Second series, groups 4-5 (V031-V050): opposed ramps colliding, rear-end collisions on one lane.

Objects moving in the same direction share one longer ramp (a second ramp would block the first object's path);
opposed ramps sit at the two ends and do not block each other.
"""
from __future__ import annotations

import math

import numpy as np

from .mech_series2_lib import HIT_X, RUN_IN, new_world, opposing, same_lane
from .spec import Axis, classifier, mechanism

GRP4 = "v2-4 collisions on opposing ramps"
GRP5 = "v2-5 same-direction chases and rear-end collisions"

V_LO, V_HI = 0.16, 0.45


def _mk_opposing(ak, bk, amat, bmat, offset=False):
    def build(p, w):
        w = new_world(wide=offset)
        return opposing(w, ak, bk, v_a=p["v_A"], v_b=p["v_A"] * p["v_ratio"],
                        a_mat=amat, b_mat=bmat,
                        dy=(p.get("delta", 0.0) * 0.060 if offset else 0.0))
    return build


def _mk_chase(front, rear, fmat, rmat):
    def build(p, w):
        w = new_world()
        return same_lane(w, front, rear, drop=p["drop"], f_front=p["f_front"],
                         front_mat=fmat, rear_mat=rmat)
    return build




def _axes_opposing(offset):
    ax = {"v_A": Axis(V_LO, V_HI, unit="m/s",
                      why="arrival speed of A at the collision point (exit speed solved per material)"),
          "v_ratio": Axis(0.35, 1.00,
                          why="arrival speed ratio of B to A (1.0 = equal speeds, 0.35 = A drives into a slow B)")}
    if offset:
        ax["delta"] = Axis(0.0, 1.15, unit="R_sum", decision=True,
                           why="lateral offset: 0 = head-on, 0.3-0.9 = clear lateral scattering, > 1.0 = miss")
    else:
        ax["v_ratio"] = Axis(0.35, 1.00, decision=True,
                             why="speed ratio decides which way the net momentum points after the collision (small ratios: both continue towards +x; near 1 they separate in place); the outcome flips here")
    return ax




def _axes_chase():
    return {"f_front": Axis(0.18, 0.88, decision=True,
                            why="position of the leading body on the shared ramp (0 = top, 1 = foot): lower positions get less drop and leave slower, so the trailing body catches up; near the top the speeds are similar and it does not; the outcome flips here"),
            "drop": Axis(0.010, 0.030, unit="m",
                         why="drop of the shared ramp (absolute speeds and the time of the rear-end collision)")}


def _cls_net(tr, events, a="A", b="B"):
    """Outcome of opposed collisions: the direction of the net momentum after the collision (sign of the summed final velocities)."""
    V = np.asarray(tr["lin_vel"], float); n = list(tr["names"])
    if not events:
        return "no_meet"
    ia, ib = n.index(a), n.index(b)
    s = float(V[-1, ia, 0] + V[-1, ib, 0])
    return "net_plus" if s > 0.03 else ("net_minus" if s < -0.03 else "net_zero")


def _cls_scatter2(tr, events, who="B"):
    V = np.asarray(tr["lin_vel"], float); k = list(tr["names"]).index(who)
    sp = np.linalg.norm(V[:, k, :2], axis=1)
    if not events:
        return "miss"
    t = int(np.argmax(sp))
    ang = abs(math.degrees(math.atan2(V[t, k, 1], V[t, k, 0])))
    return "side" if ang > 35 else ("oblique" if ang > 12 else "forward")


def _cls_chase(tr, events, a="A", b="B"):
    if not events:
        return "never_caught"
    t0 = min(e["t0"] for e in events)
    return "caught_early" if t0 < 1.8 else "caught_late"


ROWS = [
    ("V031", GRP4, "opposing ramps: two balls collide head-on -> they separate according to the net momentum", "opp", "ball", "ball",
     "steel", "steel", False, ["net_plus", "net_minus", "net_zero", "no_meet"], _cls_net,
     ["touch A B", "move A 30", "move B 30"]),
    ("V032", GRP4, "opposing ramps: two balls collide off-center -> two-dimensional scattering", "opp", "ball", "ball",
     "steel", "steel", True, ["forward", "oblique", "side", "miss"], _cls_scatter2,
     ["touch A B"]),
    ("V033", GRP4, "opposing ramps: a ball and a lying cylinder collide head-on", "opp", "ball", "cylinder",
     "steel", "nylon", False, ["net_plus", "net_minus", "net_zero", "no_meet"], _cls_net,
     ["touch A B"]),
    ("V034", GRP4, "opposing ramps: a glass ball and a nylon ring collide off-center", "opp", "ball", "ring",
     "glass", "nylon", True, ["forward", "oblique", "side", "miss"], _cls_scatter2,
     ["touch A B"]),
    ("V035", GRP4, "opposing ramps: a ball and a lying cylinder collide", "opp", "ball", "cylinder",
     "steel", "wood", False, ["net_plus", "net_minus", "net_zero", "no_meet"], _cls_net,
     ["touch A B"]),
    ("V036", GRP4, "opposing ramps: two rings collide head-on", "opp", "ring", "ring",
     "wood", "nylon", False, ["net_plus", "net_minus", "net_zero", "no_meet"], _cls_net,
     ["touch A B"]),
    ("V037", GRP4, "opposing ramps: a ring and a cylinder collide off-center -> both turn", "opp", "ring", "cylinder",
     "wood", "wood", True, ["forward", "oblique", "side", "miss"], _cls_scatter2,
     ["touch A B"]),
    ("V038", GRP4, "opposing ramps: a glass ball and a wooden cylinder collide", "opp", "ball", "cylinder",
     "glass", "wood", False, ["net_plus", "net_minus", "net_zero", "no_meet"], _cls_net,
     ["touch A B"]),
    ("V039", GRP4, "opposing ramps: two cylinders collide along a line contact", "opp", "cylinder", "cylinder",
     "wood", "wood", False, ["net_plus", "net_minus", "net_zero", "no_meet"], _cls_net,
     ["touch A B"]),
    ("V040", GRP4, "opposing ramps: a ball and a ring collide", "opp", "ball", "ring",
     "steel", "wood", True, ["forward", "oblique", "side", "miss"], _cls_scatter2,
     ["touch A B"]),
    ("V041", GRP5, "same-ramp chase: the ball behind catches up with the ball in front", "chase", "ball", "ball",
     "steel", "steel", False, ["caught_early", "caught_late", "never_caught"], _cls_chase,
     ["touch A B"]),
    ("V042", GRP5, "same-ramp chase: a cylinder catches up with the ring in front", "chase", "ring", "cylinder",
     "wood", "steel", False, ["caught_early", "caught_late", "never_caught"], _cls_chase,
     ["touch A B"]),
    ("V043", GRP5, "same-ramp chase: a ball catches up with a lying cylinder", "chase", "cylinder", "ball",
     "wood", "steel", False, ["caught_early", "caught_late", "never_caught"], _cls_chase,
     ["touch A B"]),
    ("V044", GRP5, "same-ramp chase: a ball catches up with a ring", "chase", "ring", "ball",
     "wood", "steel", False, ["caught_early", "caught_late", "never_caught"], _cls_chase,
     ["touch A B"]),
    ("V045", GRP5, "same-ramp chase: a cylinder catches up with the ball in front", "chase", "ball", "cylinder",
     "steel", "wood", False, ["caught_early", "caught_late", "never_caught"], _cls_chase,
     ["touch A B"]),
    ("V046", GRP5, "same-ramp chase: a ring catches up with the cylinder in front", "chase", "cylinder", "ring",
     "nylon", "wood", False, ["caught_early", "caught_late", "never_caught"], _cls_chase,
     ["touch A B"]),
    ("V047", GRP5, "same-ramp chase: a ring catches up with the ball in front", "chase", "ball", "ring",
     "glass", "wood", False, ["caught_early", "caught_late", "never_caught"], _cls_chase,
     ["touch A B"]),
    ("V048", GRP5, "same-ramp chase: a glass ball catches up with a steel ball (different rolling resistance)", "chase", "ball", "ball",
     "steel", "glass", False, ["caught_early", "caught_late", "never_caught"], _cls_chase,
     ["touch A B"]),
    ("V049", GRP5, "same-ramp chase: a nylon cylinder catches up with a wooden cylinder", "chase", "cylinder", "cylinder",
     "wood", "nylon", False, ["caught_early", "caught_late", "never_caught"], _cls_chase,
     ["touch A B"]),
    ("V050", GRP5, "same-ramp chase: a glass ring catches up with a wooden ring", "chase", "ring", "ring",
     "wood", "glass", False, ["caught_early", "caught_late", "never_caught"], _cls_chase,
     ["touch A B"]),
]


def _register():
    for (mid, grp, description, topo, k1, k2, m1, m2, off, outs, cls, claims) in ROWS:
        if topo == "opp":
            build = _mk_opposing(k1, k2, m1, m2, offset=off); axes = _axes_opposing(off)
        else:
            build = _mk_chase(k1, k2, m1, m2); axes = _axes_chase()
        waive = ({"G4_unexplained_turn": "after an off-center collision the two sliding blocks turn about the vertical axis and their horizontal velocity directions turn continuously; that is the result of the off-center collision itself, not an unexplained turn"}
                 if (off and "block" in (k1, k2)) else {})
        mechanism(mid=mid, bodies=2, group=grp, description=description, observables=["C", "T", "D", "P"],
                  outcomes=list(outs), axes=axes, claims=list(claims), waive_gates=waive,
                  notes=f"topology={topo}")(build)
        classifier(mid)(cls)


_register()
