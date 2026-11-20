"""Third-series building block: hinged plates, with two families: hanging gates (a plate hangs from a beam over the lane
and swings up when hit; fast balls pass) and flap doors (rotating about a vertical axis).
"""
from __future__ import annotations

import math

import numpy as np

from .mech_series2_lib import HIT_X, incident, new_world, target
from .spec import Axis, classifier, mechanism
from .world import World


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


#

def _mk_flap(inc_kind, inc_mat, flap_mat, flap_len, flap_w, tgt_kind, tgt_mat):
    def build(p, w):
        w = new_world()
        incident(w, "A", inc_kind, v=p["v"], mat=inc_mat, tint=0)
        w.hanging_flap("F", HIT_X + 0.02, 0.0, length=flap_len, width=flap_w, thick=p["t"], clearance=0.006, mat=flap_mat, tint=3)
        target(w, "B", tgt_kind, x=HIT_X + p["dx"], y=0.0, mat=tgt_mat, tint=1)
        w.ramp("catch_ramp", HIT_X + p["dx"] + 0.16 + 0.125, 0.0, run=0.25, drop=0.06, width=0.24, d=-1, mat="wood", kind="terrain")
        w.motion_axis_deg = 0.0
        return w
    return build


def _cls_flap(tr, ev):
    if not _hit(tr, "A", "F"):
        return "misses_flap"
    if _hit(tr, "A", "B"):
        return "passes_hits_B"
    x = float(_final(tr, "A")[0])
    return "passes_misses" if x > HIT_X + 0.08 else "blocked"


_T19 = [("N190", "ball", "steel", "wood", 0.09, 0.12, "ball", "wood", "a steel ball pushes open a hanging wooden plate, passes through and hits a wooden ball; the plate swings back"),
        ("N191", "ball", "wood", "wood", 0.09, 0.12, "ball", "wood", "a wooden ball pushes a hinged plate: does it push it open or is it stopped"),
        ("N192", "ball", "nylon", "wood", 0.09, 0.12, "low_block", "wood", "a nylon ball pushes a hinged plate, passes and hits a low wooden block"),
        ("N193", "ball", "steel", "nylon", 0.09, 0.12, "domino", "wood", "a steel ball pushes a plastic hinged plate, passes and knocks over a domino"),
        ("N194", "ball", "wood", "nylon", 0.09, 0.12, "ball", "wood", "a wooden ball pushes a plastic hinged plate"),
        ("N195", "ball", "glass", "wood", 0.09, 0.12, "ball", "nylon", "a glass ball pushes a wooden hinged plate"),
        ("N196", "ball", "steel", "wood", 0.11, 0.14, "lying_cylinder", "wood", "a steel ball pushes a larger wooden hinged plate, passes and hits a lying cylinder"),
        ("N197", "ball", "nylon", "nylon", 0.08, 0.10, "ball", "wood", "a nylon ball pushes a small plastic hinged plate"),
        ("N198", "cylinder", "wood", "wood", 0.09, 0.12, "ball", "wood", "a wooden cylinder pushes a wooden hinged plate"),
        ("N199", "ball", "steel", "wood", 0.08, 0.10, "standing_cylinder", "wood", "a steel ball pushes a small wooden hinged plate, passes and knocks over a standing cylinder")]


def _reg19():
    for mid, ik, im, fm, fl, fw, tk, tm, description in _T19:
        mechanism(mid=mid, bodies=2, group="v3-N19 hinged plate as a gate", description=description, observables=["C", "X", "T"],
                  outcomes=["passes_hits_B", "passes_misses", "blocked", "misses_flap"],
                  axes={"v": Axis(0.35, 0.85, unit="m/s", decision=True, why="speed of the ball at the plate: fast balls push it open and pass, slow ones are sent back; the outcome flips here"),
                        "t": Axis(0.006, 0.014, unit="m", why="plate thickness (thicker = heavier, harder to push open)"),
                        "dx": Axis(0.22, 0.34, unit="m", why="distance of the target behind the plate")},
                  claims=["move A"], gate_kwargs={"G6_main_event_window": {"hi": 4.5}},
                  notes=f"hanging gate: A={ik}({im}) plate={fm} {fl}x{fw} B={tk}({tm})")(_mk_flap(ik, im, fm, fl, fw, tk, tm))
        classifier(mid)(_cls_flap)


#

def _mk_door(inc_kind, inc_mat, door_mat, door_len, door_h, tgt_kind, tgt_mat):
    def build(p, w):
        w = new_world()
        incident(w, "A", inc_kind, v=p["v"], mat=inc_mat, tint=0)
        w.swing_door("D", HIT_X + 0.03, door_len - 0.04, length=door_len, height=door_h, thick=p["t"], mat=door_mat, tint=3)
        target(w, "B", tgt_kind, x=HIT_X + p["dx"], y=0.0, mat=tgt_mat, tint=1)
        w.ramp("catch_ramp", HIT_X + p["dx"] + 0.16 + 0.125, 0.0, run=0.25, drop=0.06, width=0.24, d=-1, mat="wood", kind="terrain")
        w.motion_axis_deg = 0.0
        return w
    return build


def _cls_door(tr, ev):
    if not _hit(tr, "A", "D"):
        return "misses_door"
    if _hit(tr, "A", "B"):
        return "passes_hits_B"
    x = float(_final(tr, "A")[0])
    return "passes_misses" if x > HIT_X + 0.08 else "blocked"


_T20 = [("N200", "ball", "steel", "wood", 0.14, 0.07, "ball", "wood", "a steel ball pushes open a wooden gate, passes through and hits a wooden ball; the gate swings back"),
        ("N201", "ball", "wood", "wood", 0.14, 0.07, "ball", "wood", "a wooden ball pushes a wooden gate: does it push it open or is it stopped"),
        ("N202", "ball", "nylon", "wood", 0.14, 0.07, "low_block", "wood", "a nylon ball pushes a wooden gate, passes and hits a low wooden block"),
        ("N203", "ball", "steel", "nylon", 0.14, 0.07, "domino", "wood", "a steel ball pushes a plastic gate, passes and knocks over a domino"),
        ("N204", "ball", "wood", "nylon", 0.14, 0.07, "ball", "wood", "a wooden ball pushes a plastic gate"),
        ("N205", "ball", "glass", "wood", 0.14, 0.07, "ball", "nylon", "a glass ball pushes a wooden gate"),
        ("N206", "ball", "steel", "wood", 0.18, 0.08, "lying_cylinder", "wood", "a steel ball pushes a wider and taller wooden gate, passes and hits a lying cylinder"),
        ("N207", "ball", "nylon", "nylon", 0.12, 0.06, "ball", "wood", "a nylon ball pushes a small plastic gate"),
        ("N208", "cylinder", "wood", "wood", 0.14, 0.07, "ball", "wood", "a wooden cylinder pushes a wooden gate"),
        ("N209", "ball", "steel", "wood", 0.12, 0.06, "standing_cylinder", "wood", "a steel ball pushes a small wooden gate, passes and knocks over a standing cylinder")]


def _reg20():
    for mid, ik, im, dm, dl, dh, tk, tm, description in _T20:
        mechanism(mid=mid, bodies=2, group="v3-N20 swing gate", description=description, observables=["C", "X", "T"],
                  outcomes=["passes_hits_B", "passes_misses", "blocked", "misses_door"],
                  axes={"v": Axis(0.35, 0.85, unit="m/s", decision=True, why="speed of the ball at the door: fast balls push it open and pass, slow ones are sent back; the outcome flips here"),
                        "t": Axis(0.008, 0.016, unit="m", why="door thickness (thicker = heavier, harder to push open)"),
                        "dx": Axis(0.22, 0.34, unit="m", why="distance of the target behind the door")},
                  claims=["move A"], gate_kwargs={"G6_main_event_window": {"hi": 4.5}},
                  notes=f"flap door: A={ik}({im}) door={dm} {dl}x{dh} B={tk}({tm})")(_mk_door(ik, im, dm, dl, dh, tk, tm))
        classifier(mid)(_cls_door)


#

def _mk_two_flaps(inc_kind, inc_mat, flap_mat, tgt_kind, tgt_mat):
    def build(p, w):
        w = new_world()
        incident(w, "A", inc_kind, v=p["v"], mat=inc_mat, tint=0)
        w.hanging_flap("F1", HIT_X + 0.02, 0.0, length=0.09, width=0.12, thick=p["t"], clearance=0.006, mat=flap_mat, tint=3)
        w.hanging_flap("F2", HIT_X + 0.02 + p["gap"], 0.0, length=0.09, width=0.12, thick=p["t"], clearance=0.006, mat=flap_mat, tint=3)
        target(w, "B", tgt_kind, x=HIT_X + 0.02 + p["gap"] + 0.20, y=0.0, mat=tgt_mat, tint=1)
        w.ramp("catch_ramp", HIT_X + 0.02 + p["gap"] + 0.20 + 0.16 + 0.125, 0.0, run=0.25, drop=0.06, width=0.24, d=-1, mat="wood", kind="terrain")
        w.motion_axis_deg = 0.0
        return w
    return build


def _cls_two_flaps(tr, ev):
    if not _hit(tr, "A", "F1"):
        return "misses_flap"
    if _hit(tr, "A", "B"):
        return "passes_both_hits_B"
    x = float(_final(tr, "A")[0])
    if _hit(tr, "A", "F2"):
        return "passes_second" if x > HIT_X + 0.02 + 0.10 + 0.06 else "stopped_by_second"
    return "stopped_by_first"


_T17 = [("N170", "ball", "steel", "wood", "ball", "wood", "a steel ball pushes two wooden hinged plates in a row, passes through and hits a wooden ball"),
        ("N171", "ball", "wood", "wood", "ball", "wood", "a wooden ball pushes two wooden hinged plates in a row"),
        ("N172", "ball", "nylon", "wood", "low_block", "wood", "a nylon ball pushes two wooden hinged plates in a row, passes and hits a low wooden block"),
        ("N173", "ball", "steel", "nylon", "domino", "wood", "a steel ball pushes two plastic hinged plates in a row, passes and knocks over a domino"),
        ("N174", "ball", "wood", "nylon", "ball", "wood", "a wooden ball pushes two plastic hinged plates in a row"),
        ("N175", "ball", "glass", "wood", "ball", "nylon", "a glass ball pushes two wooden hinged plates in a row"),
        ("N176", "ball", "steel", "wood", "lying_cylinder", "wood", "a steel ball pushes two wooden hinged plates in a row, passes and hits a lying cylinder"),
        ("N177", "ball", "nylon", "nylon", "ball", "wood", "a nylon ball pushes two plastic hinged plates in a row"),
        ("N178", "cylinder", "wood", "wood", "ball", "wood", "a wooden cylinder pushes two wooden hinged plates in a row"),
        ("N179", "ball", "steel", "wood", "standing_cylinder", "wood", "a steel ball pushes two wooden hinged plates in a row, passes and knocks over a standing cylinder")]


def _reg17():
    for mid, ik, im, fm, tk, tm, description in _T17:
        mechanism(mid=mid, bodies=2, group="v3-N17 two hinged plates", description=description, observables=["C", "X", "O", "T"],
                  outcomes=["passes_both_hits_B", "passes_second", "stopped_by_second", "stopped_by_first", "misses_flap"],
                  axes={"v": Axis(0.45, 0.88, unit="m/s", decision=True, why="speed at the first plate: every plate pushed open costs momentum; the outcome flips here"),
                        "t": Axis(0.006, 0.012, unit="m", why="plate thickness"),
                        "gap": Axis(0.10, 0.18, unit="m", why="spacing of the two plates")},
                  claims=["move A"], gate_kwargs={"G6_main_event_window": {"hi": 4.5}},
                  notes=f"two hanging plates: A={ik}({im}) plate={fm} B={tk}({tm})")(_mk_two_flaps(ik, im, fm, tk, tm))
        classifier(mid)(_cls_two_flaps)


_reg17(); _reg19(); _reg20()
