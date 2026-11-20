"""Second series, groups 1-3 (V001-V030): an incoming body from a straight ramp hits resting targets.

The simplest topology: one ramp, one incoming body, one or two resting targets, no walls, no felt pads.
"""
from __future__ import annotations

import math

import numpy as np

from .mech_series2_lib import HIT_X, R_BALL, RUN_IN, incident, incident_radius, new_world, target, target_radius, safe_tgt_mat
from .spec import Axis, classifier, mechanism

GRP1 = "v2-1 ball rolling down a straight ramp hits a resting target"
GRP2 = "v2-2 plastic block sliding down a straight ramp hits a resting target"
GRP3 = "v2-3 cylinder / ring / disc as the incoming body"

V_LO, V_HI = 0.16, 0.43


def _gap(inc_kind, tgt_kind, scale=1.0):
    """Where to place the target: collision point = sum of the two half extents (no initial contact, impact near HIT_X)."""
    return HIT_X + incident_radius(inc_kind) + target_radius(tgt_kind, scale) + 0.004


def _make(inc, tgt, *, geom="center", tgt_scale=1.0, inc_mat="steel",
          tgt_mat="wood"):
    """Returns a build(p, w); geom: center / offset / corner."""
    def build(p, w):
        w = new_world()
        gx = _gap(inc, tgt, tgt_scale)
        yaw = 0.0
        ty = 0.0
        if geom == "offset":
            ty = p["delta"] * (incident_radius(inc) + target_radius(tgt, tgt_scale))
        elif geom == "corner":
            yaw = 35.0
        _tm = safe_tgt_mat(inc, inc_mat, tgt, tgt_mat, tgt_scale)
        target(w, "B", tgt, x=gx, y=ty, mat=_tm, tint=1, scale=tgt_scale)
        if yaw and w.bodies[-1].shape == "box":
            b = w.bodies[-1]
            h = math.radians(yaw) / 2
            w.bodies[-1] = b.__class__(*[
                b.name, b.shape, b.pos, b.size, b.mat, b.e, b.vel, b.omega,
                (math.cos(h), 0.0, 0.0, math.sin(h)), b.scored, b.tint,
                b.rho_override, b.mu_override])
        incident(w, "A", inc, v=p["v0"], mat=inc_mat, tint=0)
        w.motion_axis_deg = 0.0
        return w
    return build


def _axes(geom):
    ax = {"v0": Axis(V_LO, V_HI, unit="m/s",
                     why="speed on arrival at the collision point (the exit speed is solved per material, so the same value means the same arrival speed for every incoming body)")}
    if geom == "offset":
        ax["delta"] = Axis(0.0, 1.15, unit="R_sum", decision=True,
                           why="offset in units of the sum of half extents: 0 = central, 0.3-0.9 = glancing with clear lateral scattering, > 1.0 = miss; the only axis that flips the outcome")
    else:
        ax["v0"] = Axis(V_LO, V_HI, unit="m/s", decision=True,
                        why="arrival speed: low speeds barely push or do not topple the target, high speeds send it away or tip it over; the outcome flips on this axis")
    return ax


def _cls_move(tr, events, who="B", thr=0.03):
    P = np.asarray(tr["positions"], float); k = list(tr["names"]).index(who)
    d = float(np.linalg.norm(P[:, k, :2] - P[0, k, :2], axis=1).max())
    return "moved" if d > thr else ("nudged" if d > 0.008 else "unmoved")


def _cls_topple(tr, events, who="B"):
    Q = np.asarray(tr["quaternions"], float); k = list(tr["names"]).index(who)

    def zax(q):
        wq, x, y, z = q
        return np.array([2 * (x * z + wq * y), 2 * (y * z - wq * x), 1 - 2 * (x * x + y * y)])
    a = max(math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(zax(Q[0, k]) /
            (np.linalg.norm(zax(Q[0, k])) or 1), zax(Q[t, k]) /
            (np.linalg.norm(zax(Q[t, k])) or 1))))))) for t in range(Q.shape[0]))
    return "topple" if a > 60 else ("lean" if a > 15 else "stay")


def _cls_scatter(tr, events, who="B"):
    V = np.asarray(tr["lin_vel"], float); k = list(tr["names"]).index(who)
    sp = np.linalg.norm(V[:, k, :2], axis=1)
    if sp.max() < 0.05:
        return "miss"
    t = int(np.argmax(sp))
    ang = abs(math.degrees(math.atan2(V[t, k, 1], V[t, k, 0])))
    return "side" if ang > 35 else ("oblique" if ang > 12 else "forward")


ROWS = [
    ("V001", GRP1, "rolling ball hits a resting ball centrally -> B is pushed and rolls away", "ball", "ball", "center",
     ["moved", "nudged", "unmoved"], _cls_move, ["touch A B", "move B 30", "roll A 8"], 1.0, "steel", "nylon"),
    ("V002", GRP1, "rolling ball grazes a resting ball off-center -> two-dimensional scattering", "ball", "ball", "offset",
     ["forward", "oblique", "side", "miss"], _cls_scatter, ["touch A B"], 1.0, "steel", "wood"),
    ("V003", GRP1, "rolling ball hits a low wide-based wooden block centrally -> the block slides without tipping", "ball", "low_block", "center",
     ["moved", "nudged", "unmoved"], _cls_move, ["touch A B", "move B 10"], 1.0, "steel", "wood"),
    ("V004", GRP1, "rolling ball hits a wide glass block off-center -> it slides and turns about the vertical axis", "ball", "low_block", "offset",
     ["forward", "oblique", "side", "miss"], _cls_scatter, ["touch A B"], 1.0, "steel", "glass"),
    ("V005", GRP1, "rolling ball hits a tall narrow domino -> it topples or just wobbles", "ball", "domino", "center",
     ["topple", "lean", "stay"], _cls_topple, ["touch A B"], 1.0, "steel", "wood"),
    ("V006", GRP1, "rolling ball hits a lying cylinder -> the cylinder is pushed and rolls away", "ball", "lying_cylinder", "center",
     ["moved", "nudged", "unmoved"], _cls_move, ["touch A B", "move B 20"], 1.0, "steel", "nylon"),
    ("V007", GRP1, "rolling ball hits a standing cylindrical can off-center -> the can slides away and turns", "ball", "standing_cylinder", "offset",
     ["topple", "lean", "stay"], _cls_topple, ["touch A B"], 1.0, "steel", "wood"),
    ("V008", GRP1, "rolling ball hits a flat disc -> the disc slides away spinning", "ball", "disc", "center",
     ["moved", "nudged", "unmoved"], _cls_move, ["touch A B"], 1.0, "steel", "wood"),
    ("V009", GRP1, "rolling ball hits an upright ring -> the ring is knocked and rolls away", "ball", "ring", "center",
     ["topple", "lean", "stay"], _cls_topple, ["touch A B"], 1.0, "steel", "nylon"),
    ("V010", GRP1, "rolling ball hits a rounded toy brick obliquely -> mostly sliding, slight turn", "ball", "rounded_block", "offset",
     ["forward", "oblique", "side", "miss"], _cls_scatter, ["touch A B"], 1.0, "steel", "wood"),
    ("V011", GRP2, "sliding plastic block hits a resting ball centrally -> the ball is pushed out", "block", "ball", "center",
     ["moved", "nudged", "unmoved"], _cls_move, ["touch A B", "move B 20"], 1.0, "nylon", "nylon"),
    ("V012", GRP2, "corner of a sliding plastic block hits a resting ball -> the ball scatters obliquely", "block", "ball", "offset",
     ["forward", "oblique", "side", "miss"], _cls_scatter, ["touch A B"], 1.0, "nylon", "wood"),
    ("V013", GRP2, "sliding plastic block hits a resting plastic block centrally -> the front block is pushed and slides", "block", "low_block", "center",
     ["moved", "nudged", "unmoved"], _cls_move, ["touch A B"], 1.0, "nylon", "rubber"),
    ("V014", GRP2, "sliding plastic block hits a rotated plastic block -> corner-edge collision, the target turns", "block", "low_block", "corner",
     ["forward", "oblique", "side", "miss"], _cls_scatter, ["touch A B"], 1.0, "nylon", "glass"),
    ("V015", GRP2, "sliding plastic block hits an upright domino -> it topples", "block", "domino", "center",
     ["topple", "lean", "stay"], _cls_topple, ["touch A B"], 1.0, "nylon", "wood"),
    ("V016", GRP2, "sliding plastic block hits a lying cylinder -> the cylinder rolls away", "block", "lying_cylinder", "center",
     ["moved", "nudged", "unmoved"], _cls_move, ["touch A B"], 1.0, "nylon", "nylon"),
    ("V017", GRP2, "sliding plastic block hits a standing cylinder off-center -> the cylinder is pushed away without falling", "block", "standing_cylinder", "offset",
     ["topple", "lean", "stay"], _cls_topple, ["touch A B"], 1.0, "nylon", "wood"),
    ("V018", GRP2, "sliding plastic block hits a flat disc -> the disc slides away", "block", "disc", "center",
     ["moved", "nudged", "unmoved"], _cls_move, ["touch A B"], 1.0, "nylon", "wood"),
    ("V019", GRP2, "sliding plastic block hits an upright ring -> the ring is pushed and rolls away", "block", "ring", "center",
     ["topple", "lean", "stay"], _cls_topple, ["touch A B"], 1.0, "nylon", "nylon"),
    ("V020", GRP2, "sliding plastic block hits a rounded toy brick obliquely -> the target is pushed away at an angle", "block", "rounded_block", "offset",
     ["forward", "oblique", "side", "miss"], _cls_scatter, ["touch A B"], 1.0, "nylon", "wood"),
    ("V021", GRP3, "rolling cylinder hits a resting ball centrally -> impulse transfer through a line contact", "cylinder", "ball", "center",
     ["moved", "nudged", "unmoved"], _cls_move, ["touch A B", "move B 20"], 1.0, "wood", "nylon"),
    ("V022", GRP3, "rolling cylinder hits a resting ball off-center -> the ball scatters obliquely", "cylinder", "ball", "offset",
     ["forward", "oblique", "side", "miss"], _cls_scatter, ["touch A B"], 1.0, "wood", "wood"),
    ("V023", GRP3, "rolling cylinder hits a low plastic block centrally -> the block slides", "cylinder", "low_block", "center",
     ["moved", "nudged", "unmoved"], _cls_move, ["touch A B"], 1.0, "wood", "rubber"),
    ("V024", GRP3, "rolling cylinder hits a rotated plastic block -> its end hits a corner", "cylinder", "low_block", "corner",
     ["forward", "oblique", "side", "miss"], _cls_scatter, ["touch A B"], 1.0, "wood", "glass"),
    ("V025", GRP3, "rolling cylinder hits an upright domino -> it topples", "cylinder", "domino", "center",
     ["topple", "lean", "stay"], _cls_topple, ["touch A B"], 1.0, "wood", "wood"),
    ("V026", GRP3, "rolling ring hits a resting ball -> impulse transfer through a narrow contact", "ring", "ball", "center",
     ["moved", "nudged", "unmoved"], _cls_move, ["touch A B"], 1.0, "wood", "nylon"),
    ("V027", GRP3, "rolling ring grazes the edge of a wooden block -> deflection", "ring", "low_block", "offset",
     ["forward", "oblique", "side", "miss"], _cls_scatter, ["touch A B"], 1.0, "wood", "wood"),
    ("V028", GRP3, "sliding disc hits a resting ball -> low-friction impact like an ice-hockey puck", "disc", "ball", "center",
     ["moved", "nudged", "unmoved"], _cls_move, ["touch A B"], 1.0, "nylon", "rubber"),
    ("V029", GRP3, "sliding disc hits the corner of a wooden block -> the target turns", "disc", "low_block", "corner",
     ["forward", "oblique", "side", "miss"], _cls_scatter, ["touch A B"], 1.0, "nylon", "nylon"),
    ("V030", GRP3, "rolling cylinder hits a resting ball one size larger -> hardly moves it", "cylinder", "ball", "center",
     ["moved", "nudged", "unmoved"], _cls_move, ["touch A B"], 1.45, "wood", "wood"),
]


def _register():
    for (mid, grp, description, inc, tgt, geom, outs, cls, claims, sc, imat, tmat) in ROWS:
        waive = ({"G4_unexplained_turn": "when a standing cylinder is knocked over off-center, the contact point moves while it falls, so its horizontal velocity direction turns continuously; this is part of the toppling, not an unexplained turn"}
                 if tgt == "standing_cylinder" and geom == "offset" else {})
        mechanism(mid=mid, bodies=2, group=grp, description=description, observables=["C", "T", "D", "P"],
                  outcomes=list(outs), axes=_axes(geom), claims=list(claims),
                  waive_gates=waive,
                  notes=f"template: incoming={inc} target={tgt} geometry={geom}")(
            _make(inc, tgt, geom=geom, tgt_scale=sc, inc_mat=imat, tgt_mat=tmat))
        classifier(mid)(cls)


_register()
