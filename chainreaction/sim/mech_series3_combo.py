"""Third-series combined families: the hairpin bend followed by a second existing block (hanging gate, flap door, ridge)."""
from __future__ import annotations

import numpy as np

from .mech_series2_lib import HIT_X, incident, new_world, safe_tgt_mat, target
from .mech_series3_basin import ridge
from .mech_series3_track import R_BALL, u_turn
from .spec import Axis, classifier, mechanism

XC = HIT_X + 0.06
GAP_B, GAP_R, RAMP_OFF = 0.16, 0.12, 0.14
_GK = {"G6_main_event_window": {"hi": 5.0}, "G4_unexplained_turn": {"cum_deg": 30.0}}


def _hit(tr, a, b) -> bool:
    for d in (tr.get("frame_contacts") or []):
        for key in d:
            ks = key.split("|")
            if a in ks and b in ks:
                return True
    return False


def _pos(tr, who, frame):
    names = [str(x) for x in tr["names"]]
    return np.asarray(tr["positions"], float)[frame, names.index(who)]


def _course(w, p, inc_mat):
    """Outgoing lane + hairpin bend; returns the y of the return lane."""
    rl = p["R"]
    incident(w, "A", "ball", v=p["v"], y=-rl, mat=inc_mat, tint=0)
    u_turn(w, xc=XC, r_lane=rl, r_ball=R_BALL)
    return rl


def _tail(w, x_elem, rl, tgt_kind, tgt_mat, inc_mat, gap):
    """Target behind the second block + back-stop ramp (a target pushed far climbs it and comes back, staying on the table)."""
    xb = x_elem - gap
    target(w, "B", tgt_kind, x=xb, y=rl, mat=safe_tgt_mat("ball", inc_mat, tgt_kind, tgt_mat), tint=1)
    w.ramp("catch_ramp", xb - RAMP_OFF - 0.125, rl, run=0.25, drop=0.06, width=0.16, d=+1, mat="wood", kind="terrain")


def _left_bend(tr) -> bool:
    """Whether the ball really left the bend: reached the return lane (y > 0.03) beyond the end of the straight exit rail
        (x < bend centre - 0.12); stopping in the second half of the bend does not count.
    """
    names = [str(x) for x in tr["names"]]
    P = np.asarray(tr["positions"], float); ia = names.index("A")
    return bool(((P[:, ia, 1] > 0.03) & (P[:, ia, 0] < XC - 0.12)).any())


def _not_out(tr):
    """Without touching the second block: left the bend without touching it, or never left the bend."""
    return "exits_misses" if _left_bend(tr) else "stalls_in_bend"



def _mk_uflap(inc_mat, flap_mat, fl, fw, tgt_kind, tgt_mat):
    def build(p, w):
        w = new_world()
        rl = _course(w, p, inc_mat)
        xf = XC - p["dx"]
        w.hanging_flap("F", xf, rl, length=fl, width=fw, thick=p["t"], clearance=0.006, mat=flap_mat, tint=3)
        _tail(w, xf, rl, tgt_kind, tgt_mat, inc_mat, GAP_B)
        w.motion_axis_deg = 0.0
        return w
    return build


def _cls_uflap(tr, ev):
    if not _hit(tr, "A", "F"):
        return _not_out(tr)
    if _hit(tr, "A", "B"):
        return "passes_hits_B"
    xf = float(_pos(tr, "F", 0)[0])
    return "passes_misses" if float(_pos(tr, "A", -1)[0]) < xf - 0.08 else "blocked"


_T22 = [("N220", "steel", "wood", 0.09, 0.12, "ball", "wood", False, "a steel ball goes through a U-turn, pushes open a hanging wooden plate after the bend, passes through and hits a wooden ball"),
        ("N221", "glass", "wood", 0.09, 0.12, "ball", "nylon", False, "a glass ball goes through a U-turn, pushes a wooden hinged plate, passes and hits a nylon ball"),
        ("N222", "glass", "nylon", 0.09, 0.12, "domino", "wood", False, "a glass ball goes through a U-turn, pushes a plastic hinged plate, passes and knocks over a domino"),
        ("N223", "nylon", "wood", 0.09, 0.12, "ball", "wood", True, "a nylon ball goes through a U-turn and pushes a thin wooden hinged plate"),
        ("N224", "steel", "wood", 0.11, 0.14, "lying_cylinder", "wood", False, "a steel ball goes through a U-turn, pushes a larger wooden hinged plate, passes and hits a lying cylinder"),
        ("N225", "glass", "wood", 0.08, 0.10, "low_block", "wood", False, "a glass ball goes through a U-turn, pushes a small wooden hinged plate, passes and hits a low wooden block"),
        ("N226", "nylon", "nylon", 0.08, 0.10, "ball", "wood", True, "a nylon ball goes through a U-turn and pushes a small thin plastic hinged plate"),
        ("N227", "steel", "nylon", 0.09, 0.12, "standing_cylinder", "wood", False, "a steel ball goes through a U-turn, pushes a plastic hinged plate, passes and knocks over a standing cylinder"),
        ("N228", "glass", "wood", 0.11, 0.14, "domino", "wood", False, "a glass ball goes through a U-turn, pushes a large wooden hinged plate, passes and knocks over a domino"),
        ("N229", "steel", "wood", 0.08, 0.10, "low_block", "nylon", False, "a steel ball goes through a U-turn, pushes a small wooden hinged plate, passes and hits a nylon block")]


def _reg22():
    for mid, im, fm, fl, fw, tk, tm, thin, description in _T22:
        mechanism(mid=mid, bodies=2, group="v3-N22 U-turn + hinged plate", description=description, observables=["C", "X", "T", "P"],
                  outcomes=["passes_hits_B", "passes_misses", "blocked", "exits_misses", "stalls_in_bend"],
                  axes={"v": Axis(0.45, 0.80, unit="m/s", decision=True, why="speed entering the bend: after the bend, fast balls push the plate open and pass, slow ones are sent back; the outcome flips here"),
                        "t": Axis(0.003 if thin else 0.006, 0.006 if thin else 0.012, unit="m", why="plate thickness (thicker = heavier; light balls get thin plates)"),
                        "dx": Axis(0.18, 0.26, unit="m", why="distance of the hanging plate from the bend centre on the return lane"),
                        "R": Axis(0.10, 0.14, unit="m", why="lane radius of the bend (smaller turns sharper and loses more)")},
                  claims=["move A"], gate_kwargs=_GK,
                  notes=f"hairpin + hanging gate: A=ball({im}) plate={fm} {fl}x{fw} B={tk}({tm})")(_mk_uflap(im, fm, fl, fw, tk, tm))
        classifier(mid)(_cls_uflap)



def _mk_udoor(inc_mat, door_mat, dl, dh, tgt_kind, tgt_mat):
    def build(p, w):
        w = new_world()
        rl = _course(w, p, inc_mat)
        xd = XC - p["dx"]
        w.swing_door("D", xd, rl + dl - 0.04, length=dl, height=dh, thick=p["t"], mat=door_mat, tint=3)
        _tail(w, xd, rl, tgt_kind, tgt_mat, inc_mat, GAP_B)
        w.motion_axis_deg = 0.0
        return w
    return build


def _cls_udoor(tr, ev):
    if not _hit(tr, "A", "D"):
        return _not_out(tr)
    if _hit(tr, "A", "B"):
        return "passes_hits_B"
    xd = float(_pos(tr, "D", 0)[0])
    return "passes_misses" if float(_pos(tr, "A", -1)[0]) < xd - 0.08 else "blocked"


_T23 = [("N230", "steel", "wood", 0.14, 0.07, "ball", "wood", False, "a steel ball goes through a U-turn, pushes open a wooden gate after the bend, passes through and hits a wooden ball"),
        ("N231", "glass", "wood", 0.14, 0.07, "ball", "nylon", False, "a glass ball goes through a U-turn, pushes a wooden gate, passes and hits a nylon ball"),
        ("N232", "nylon", "wood", 0.14, 0.07, "ball", "wood", True, "a nylon ball goes through a U-turn and pushes a thin wooden gate"),
        ("N233", "steel", "nylon", 0.14, 0.07, "domino", "wood", False, "a steel ball goes through a U-turn, pushes a plastic gate, passes and knocks over a domino"),
        ("N234", "glass", "nylon", 0.14, 0.07, "low_block", "wood", False, "a glass ball goes through a U-turn, pushes a plastic gate, passes and hits a low wooden block"),
        ("N235", "steel", "wood", 0.18, 0.08, "lying_cylinder", "wood", False, "a steel ball goes through a U-turn, pushes a wider and taller wooden gate, passes and hits a lying cylinder"),
        ("N236", "nylon", "nylon", 0.12, 0.06, "ball", "wood", True, "a nylon ball goes through a U-turn and pushes a small thin plastic gate"),
        ("N237", "glass", "wood", 0.12, 0.06, "standing_cylinder", "wood", False, "a glass ball goes through a U-turn, pushes a small wooden gate, passes and knocks over a standing cylinder"),
        ("N238", "steel", "wood", 0.12, 0.06, "ball", "nylon", False, "a steel ball goes through a U-turn, pushes a small wooden gate, passes and hits a nylon ball"),
        ("N239", "glass", "wood", 0.18, 0.08, "domino", "wood", False, "a glass ball goes through a U-turn, pushes a large wooden gate, passes and knocks over a domino")]


def _reg23():
    for mid, im, dm, dl, dh, tk, tm, thin, description in _T23:
        mechanism(mid=mid, bodies=2, group="v3-N23 U-turn + swing gate", description=description, observables=["C", "X", "T", "P"],
                  outcomes=["passes_hits_B", "passes_misses", "blocked", "exits_misses", "stalls_in_bend"],
                  axes={"v": Axis(0.45, 0.80, unit="m/s", decision=True, why="speed entering the bend: after the bend, fast balls push the door open and pass, slow ones are sent back; the outcome flips here"),
                        "t": Axis(0.004 if thin else 0.008, 0.008 if thin else 0.016, unit="m", why="door thickness (thicker = heavier; light balls get thin doors)"),
                        "dx": Axis(0.18, 0.26, unit="m", why="distance of the door from the bend centre on the return lane"),
                        "R": Axis(0.10, 0.14, unit="m", why="lane radius of the bend")},
                  claims=["move A"], gate_kwargs=_GK,
                  notes=f"hairpin + flap door: A=ball({im}) door={dm} {dl}x{dh} B={tk}({tm})")(_mk_udoor(im, dm, dl, dh, tk, tm))
        classifier(mid)(_cls_udoor)



def _mk_uridge(inc_mat, tgt_kind, tgt_mat):
    def build(p, w):
        w = new_world()
        rl = _course(w, p, inc_mat)
        xr = XC - p["dx"]
        ridge(w, xr, p["rise"], y=rl)
        _tail(w, xr, rl, tgt_kind, tgt_mat, inc_mat, GAP_R)
        w.motion_axis_deg = 0.0
        return w
    return build


def _cls_uridge(tr, ev):
    xb = float(_pos(tr, "B", 0)[0])
    names = [str(x) for x in tr["names"]]
    P = np.asarray(tr["positions"], float); ia = names.index("A")
    back = P[:, ia, 1] > 0.03
    crossed = bool((back & (P[:, ia, 0] < xb + GAP_R - 0.05)).any())
    if crossed:
        return "crosses_hits_B" if _hit(tr, "A", "B") else "crosses_misses"
    return "rolls_back" if _left_bend(tr) else "stalls_in_bend"


_T24 = [("N240", "steel", "ball", "wood", "a steel ball goes through a U-turn: can it cross the ridge on the return lane and hit the wooden ball, or does it roll back into the bend"),
        ("N241", "glass", "ball", "nylon", "a glass ball goes through a U-turn, crosses a ridge and hits a nylon ball"),
        ("N242", "nylon", "ball", "wood", "a nylon ball goes through a U-turn, crosses a ridge and hits a wooden ball"),
        ("N243", "wood", "ball", "wood", "a wooden ball goes through a U-turn, crosses a ridge and hits a wooden ball"),
        ("N244", "steel", "domino", "wood", "a steel ball goes through a U-turn, crosses a ridge and knocks over a domino"),
        ("N245", "glass", "low_block", "wood", "a glass ball goes through a U-turn, crosses a ridge and hits a low wooden block"),
        ("N246", "nylon", "domino", "wood", "a nylon ball goes through a U-turn, crosses a ridge and knocks over a domino"),
        ("N247", "steel", "lying_cylinder", "wood", "a steel ball goes through a U-turn, crosses a ridge and hits a lying cylinder"),
        ("N248", "wood", "domino", "wood", "a wooden ball goes through a U-turn, crosses a ridge and knocks over a domino"),
        ("N249", "glass", "standing_cylinder", "wood", "a glass ball goes through a U-turn, crosses a ridge and knocks over a standing cylinder")]


def _reg24():
    for mid, im, tk, tm, description in _T24:
        mechanism(mid=mid, bodies=2, group="v3-N24 U-turn + ridge", description=description, observables=["C", "X", "T", "P"],
                  outcomes=["crosses_hits_B", "crosses_misses", "rolls_back", "stalls_in_bend"],
                  axes={"v": Axis(0.45, 0.80, unit="m/s", decision=True, why="speed entering the bend: with enough energy after the bend the ball passes the ridge, otherwise it rolls back into the bend; the outcome flips here"),
                        "rise": Axis(0.003, 0.012, unit="m", why="ridge height (ridge slopes 8 cm horizontal span; a rolling ball needs about sqrt(10 g h / 7) to pass height h; 3-12 mm because the bend loses more speed than estimated)"),
                        "dx": Axis(0.22, 0.30, unit="m", why="distance of the ridge from the bend centre on the return lane (>= 0.22 so that the ridge does not overlap the straight exit rail)"),
                        "R": Axis(0.10, 0.14, unit="m", why="lane radius of the bend")},
                  claims=["move A"], gate_kwargs=_GK,
                  notes=f"hairpin + ridge: A=ball({im}) B={tk}({tm})")(_mk_uridge(im, tk, tm))
        classifier(mid)(_cls_uridge)


_reg22()
_reg23()
_reg24()
