"""Third series, groups I/II: falling objects hit targets resting on the table (F201-F214).

  F201 ball onto the top of a ball         -> B rolls away sideways, A is deflected to the other side
  F204 ball onto the top corner of a thin upright block -> B rocks and stays / topples
  F205 ball onto a lying cylinder off-centre -> the cylinder rolls away
  F206 ball onto the top rim of a standing cylinder -> stays / falls over
  F211 block falling face-down onto a ball -> the ball is squeezed out and rolls away
  F214 cylinder with horizontal axis onto a ball -> the ball rolls away, the cylinder lands spinning

Decision axis: the horizontal offset delta (units of R_sum), from 0.5 upwards: rolls far -> rolls short -> misses.
"""
from __future__ import annotations

import numpy as np

from .mech_series2_lib import new_world
from .mech_series3_lib import drop_on_ground
from .spec import Axis, classifier, mechanism

G01 = "v3-01 falling body hits a target on the table"


def _mk(kind, target, drop_mat, tgt_mat, x0):
    def build(p, w):
        w = new_world()
        return drop_on_ground(w, kind, target, H=p["H"], delta=p["delta"], k=p["k"], x0=x0, drop_mat=drop_mat, tgt_mat=tgt_mat)
    return build


def _axes(d_lo=0.50):
    return {"delta": Axis(d_lo, 1.08, unit="R_sum", decision=True,
                          why="horizontal offset of the drop line from the target centre: below 0.5 almost onto the top (target pressed into the table), larger offsets pass less horizontal impulse, > 1.0 misses; the outcome flips here"),
            "H": Axis(0.02, 0.12, unit="m",
                      why="drop from the object's lower edge to the target's top, impact speed sqrt(2 g H) = 0.63-1.53 m/s (range chosen so that the target stays on the table for all table tiers)"),
            "k": Axis(0.85, 1.20, unit="x",
                      why="overall scale of the target: changes the mass ratio (~k^3) and the contact geometry; larger targets are harder to push away")}


def _hit(tr, a="A", b="B") -> bool:
    for d in (tr.get("frame_contacts") or []):
        for key in d:
            ks = key.split("|")
            if a in ks and b in ks:
                return True
    return False


def _travel(tr, who="B") -> float:
    names = [str(x) for x in tr["names"]]
    P = np.asarray(tr["positions"], float); i = names.index(who)
    return float(np.linalg.norm(P[-1, i, :2] - P[0, i, :2]))


def _tilt_end_deg(tr, who="B") -> float:
    """Angle between the body z axis and the world z axis in the last frame: standing = 0, lying = 90."""
    names = [str(x) for x in tr["names"]]
    q = np.asarray(tr["quaternions"], float)[-1, names.index(who)]
    return float(np.degrees(np.arccos(np.clip(1 - 2 * (q[1] * q[1] + q[2] * q[2]), -1.0, 1.0))))


def _cls_roll(tr, ev):
    """How far the target rolled after being hit: above 0.20 m it clearly rolled away, below 0.04 m it visibly did not move
        (thresholds from the measured distribution: 0.03-0.6 m, median about 0.2 m).
    """
    if not _hit(tr):
        return "miss"
    d = _travel(tr, "B")
    return "B_rolls_far" if d >= 0.20 else ("B_rolls_short" if d >= 0.04 else "B_stays")


def _cls_topple(tr, ev):
    if not _hit(tr):
        return "miss"
    return "B_topples" if _tilt_end_deg(tr, "B") >= 45.0 else "B_stays_up"


_T01 = [("F201", "ball", "ball", "nylon", "wood", -0.25, _cls_roll, ["B_rolls_far", "B_rolls_short", "B_stays", "miss"], 0.50,
         "a falling ball hits the top side of a ball -> the struck ball rolls away sideways, the falling ball is deflected to the other side"),
        ("F204", "ball", "upright", "steel", "wood", -0.25, _cls_topple, ["B_topples", "B_stays_up", "miss"], 0.52,
         "a falling ball hits the top corner of an upright thin wooden block -> the block rocks and stays up, or topples"),
        ("F205", "ball", "cyl_lying", "nylon", "wood", -0.25, _cls_roll, ["B_rolls_far", "B_rolls_short", "B_stays", "miss"], 0.50,
         "a falling ball hits the top of a lying cylinder off-center -> the cylinder rolls away to one side, the falling ball drops to the other side"),
        ("F206", "ball", "cyl_stand", "steel", "wood", -0.25, _cls_topple, ["B_topples", "B_stays_up", "miss"], 0.50,
         "a falling ball hits the upper rim of a standing cylinder -> the cylinder stays up, or is knocked over and rolls away"),
        ("F211", "block", "ball", "nylon", "wood", 0.10, _cls_roll, ["B_rolls_far", "B_rolls_short", "B_stays", "miss"], 0.30,
         "a cube lands face down on the top side of a ball -> the ball is squeezed to one side and rolls away"),
        ("F214", "cylinder", "ball", "nylon", "wood", 0.10, _cls_roll, ["B_rolls_far", "B_rolls_short", "B_stays", "miss"], 0.30,
         "a cylinder with a horizontal axis falls onto a ball -> the ball rolls to one side, the spinning cylinder falls to the other")]


def _register():
    for mid, kind, target, dm, tm, x0, cls, outs, d_lo, description in _T01:
        mechanism(mid=mid, bodies=2, group=G01, description=description, observables=["C", "T", "D", "P"], outcomes=outs, axes=_axes(d_lo),
                  claims=["touch A B"], gate_kwargs={"G6_main_event_window": {"lo": 0.04}},
                  notes=f"falling={kind}({dm}) target={target}({tm}); mechanism M{mid[1:]} of the design catalogue")(_mk(kind, target, dm, tm, x0))
        classifier(mid)(cls)


_register()
