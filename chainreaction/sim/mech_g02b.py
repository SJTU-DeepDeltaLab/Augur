"""Mechanism group G02b: M031-M040, gravity tracks and arrival timing.

All energy comes from ramp drops; the main measurement is arrival timing (who arrives first, where they meet, whether
one catches up). Geometry is derived from downhill acceleration and rolling resistance on the flat.

Facts used:
1. The table friction is 0.02 (World.table_mu), so balls roll far on the flat (steel a = mu_r g = 0.059 m/s^2: 2.1 m
   from 0.5 m/s, more than the table). Materials are chosen by the range v^2 / (2 mu_r g):
   steel 0.059 / glass 0.078 / nylon 0.108 / wood 0.137 / rubber 0.196 m/s^2.
2. Net acceleration on a ramp = g sin(theta) / 1.4 - mu_r g (rolling plus engine rolling resistance); uphill the two
   terms add. Rubber does not roll down slopes with sin(theta) < 0.028; shallow ramps use steel.
3. Ball heights on ramps always come from `w.ramp_z()`; `d=+1` descends along +x.
4. Ramps only pitch about y, so ramps descending along y and circular tracks cannot be built; M036/M037/M038 use
   approximations described in their notes.

No walls, no drop-and-bounce (the short drop of M039 is <= 1 D), restitution in [0.21, 0.52], one decision axis,
action area <= 0.75 m, main event within 0.8-3.2 s.
"""

from __future__ import annotations

import math

import numpy as np

from .spec import Axis, classifier, mechanism
from .world import World

G = 9.81
E_LO, E_HI = 0.21, 0.52
MU_R = {"steel": 0.006, "glass": 0.008, "nylon": 0.011, "wood": 0.014, "rubber": 0.020}
GRP = "IV gravity tracks and arrival order"


def _sin_slope(run: float, drop: float) -> float:
    return drop / math.hypot(run, drop)


def _a_down(mat: str, run: float, drop: float) -> float:
    """Net acceleration of a ball rolling down a ramp = g sin(theta) / 1.4 - mu_r g; <= 0 means it does not roll down."""
    return G * _sin_slope(run, drop) / 1.4 - MU_R[mat] * G


def _a_flat(mat: str) -> float:
    """Rolling deceleration on the flat a = mu_r g; the range v^2 / (2a) decides whether a ball leaves the table."""
    return MU_R[mat] * G


def _roll_w(vx: float, vy: float, r: float) -> tuple[float, float, float]:
    """Pure rolling angular velocity w = (z x v_hat) |v| / r, same rolling-axis convention as engine._apply_damping."""
    return (-vy / r, vx / r, 0.0)


def _ball_on_ramp(w: World, name, x, y, *, cx, run, drop, d, r, **kw):
    """Place a ball on a ramp surface (never compute z by hand).

        The ball centre is r from the ramp along the normal, i.e. r / cos(theta) vertically; using r makes the ball sink
        into the ramp by r(1 - cos(theta)) and the solver kicks it back.
    """
    import math as _m
    ang = _m.atan2(drop, run)
    z = w.ramp_z(cx=cx, run=run, drop=drop, d=d, at_x=x)
    return w.ball(name, x, y, r=r, z=z + r / _m.cos(ang), **kw)


def _idx(tr, name: str) -> int:
    return list(tr["names"]).index(name)


def _pair(events, a: str, b: str):
    s = {a, b}
    return [e for e in events or [] if set(e["pair"]) == s]


def _contact_mid_x(tr, events, a: str, b: str):
    """x midpoint of a and b at their first contact (the "where do they meet" reading)."""
    ev = _pair(events, a, b)
    if not ev:
        return None
    P = np.asarray(tr["positions"], float)
    i = ev[0]["frames"][0]
    return float((P[i, _idx(tr, a), 0] + P[i, _idx(tr, b), 0]) / 2)


def _speed_jump(tr, name: str, frames, back=1, fwd=3) -> float:
    """Speed increment that one contact gives to an object (the most direct reading of what the contact changed)."""
    V = np.asarray(tr["lin_vel"], float)
    k = _idx(tr, name)
    i0, i1 = frames
    a = float(np.linalg.norm(V[max(0, i0 - back), k, :2]))
    b = float(np.linalg.norm(V[min(len(V) - 1, i1 + fwd), k, :2]))
    return b - a


def _dir_deg(tr, name: str, i1: int, lag: int = 2):
    """Velocity direction after the contact (relative to +x, degrees); only for objects at rest before the contact."""
    V = np.asarray(tr["lin_vel"], float)
    k = _idx(tr, name)
    v = V[min(len(V) - 1, i1 + lag), k, :2]
    if float(np.linalg.norm(v)) < 1e-3:
        return None
    return abs(math.degrees(math.atan2(v[1], v[0])))


def _deflect_deg(tr, name: str, frames, lead=1, lag=3):
    """Rotation of an object's own velocity direction across one contact, in degrees (None if it did not move before)."""
    V = np.asarray(tr["lin_vel"], float)
    k = _idx(tr, name)
    i0, i1 = frames
    a0 = V[max(0, i0 - lead), k, :2]
    a1 = V[min(len(V) - 1, i1 + lag), k, :2]
    n0, n1 = float(np.linalg.norm(a0)), float(np.linalg.norm(a1))
    if n0 < 1e-3:
        return None
    if n1 < 0.02:
        return 180.0
    c = float(a0 @ a1 / (n0 * n1))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


_M031_CX = 0.205


@mechanism(
    mid="M031", bodies=2, group=GRP,
    description="A and B are released at rest from opposite slopes -> both roll down -> head-on collision at the bottom of the valley",
    observables=["C", "T", "D"],
    outcomes=["meet_A_side", "meet_center", "meet_B_side", "no_meet"],
    axes={
        "drop_B": Axis(0.010, 0.034, unit="m", decision=True,
                       why="drop of B's ramp (A's fixed at 0.020): it alone sets B's downhill acceleration and therefore whether B arrives early or late, moving the meeting point along the valley floor (flip near 0.020, mid-axis)"),
        "m_ratio": Axis(0.50, 2.00, scale="log",
                        why="m_B/m_A through density (radius fixed); decides who recoils, does not move the meeting point"),
        "e_pair": Axis(E_LO, E_HI, why="restitution (in-situ range, world.E_CURVE)"),
        "r_ball": Axis(0.026, 0.034, unit="m",
                       why="ball radius (the meeting reading uses the x midpoint, so it is unaffected)"),
        "run_pair": Axis(0.20, 0.24, unit="m",
                         why="horizontal span of both ramps: longer = gentler = later arrival (main event 0.9-1.3 s); upper bound from the action area"),
    },
)
def m031(p, w: World):
    """Two ramps face each other with a 170 mm flat valley floor; both balls are released from rest and meet head-on.

        In a valley the balls are pushed back onto their own ramps after the collision and roll back, staying within the
        0.7 m action area without walls and without leaving the table.
    """
    run = p["run_pair"]
    r = p["r_ball"]
    drop_a = 0.020
    xa, xb = -_M031_CX, +_M031_CX
    w.ramp("trackA", xa, 0.0, run=run, drop=drop_a, d=+1, width=0.16)
    w.ramp("trackB", xb, 0.0, run=run, drop=p["drop_B"], d=-1, width=0.16)
    ax = xa - run / 2 + 0.02
    bx = xb + run / 2 - 0.02
    _ball_on_ramp(w, "A", ax, 0.0, cx=xa, run=run, drop=drop_a, d=+1, r=r,
                  mat="steel", e=p["e_pair"], tint=0)
    _ball_on_ramp(w, "B", bx, 0.0, cx=xb, run=run, drop=p["drop_B"], d=-1, r=r,
                  mat="steel", e=p["e_pair"], rho=7850.0 * p["m_ratio"], tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M031")
def _m031_classify(tr, events):
    """Reads on which side of the valley floor the balls meet (determined only by the arrival timing; monotonic), not the
        final positions, which have no stable relation to the arrival order.
    """
    x = _contact_mid_x(tr, events, "A", "B")
    if x is None:
        return "no_meet"
    if x < -0.03:
        return "meet_A_side"
    if x > 0.03:
        return "meet_B_side"
    return "meet_center"


_M032_CX, _M032_RUN = -0.14, 0.44


@mechanism(
    mid="M032", bodies=2, group=GRP,
    description="A and B are released at rest one behind the other on the same ramp; A has lower rolling resistance and accelerates faster -> it catches up with B in front",
    observables=["C", "T", "O"],
    outcomes=["soft_catch", "firm_catch", "hard_catch", "no_catch"],
    notes="\"larger acceleration\" comes from different rolling resistance (steel mu_r = 0.006 vs rubber 0.020, difference 0.137 m/s^2), not from external forces",
    axes={
        "gap": Axis(0.05, 0.26, unit="m", decision=True,
                    why="initial lead of B over A: with a constant acceleration difference A catches up at t = sqrt(2 gap / da): gap 0.05 -> 0.85 s on the ramp (a light push), gap 0.26 -> B has stopped on the flat and A hits it at 0.5 m/s; monotonic in impact strength"),
        "drop_track": Axis(0.020, 0.032, unit="m",
                           why="ramp drop, sets the absolute speed level (exit speed 0.50-0.63 m/s)"),
        "m_ratio": Axis(0.60, 1.80, scale="log",
                        why="m_B/m_A: a heavier B is pushed less, but the speed increment still follows the closing speed monotonically"),
        "e_pair": Axis(E_LO, E_HI, why="restitution (in-situ range)"),
    },
)
def m032(p, w: World):
    """A (steel) behind B (rubber) on the same 440 mm ramp, both released from rest. Rubber lets A catch up and stops B
        within 0.3 m after the ramp (a steel B would roll off the table).
    """
    r = 0.030
    x0 = _M032_CX - _M032_RUN / 2 + 0.02          # -0.34
    w.ramp("track", _M032_CX, 0.0, run=_M032_RUN, drop=p["drop_track"], d=+1, width=0.16)
    kw = dict(cx=_M032_CX, run=_M032_RUN, drop=p["drop_track"], d=+1, r=r)
    _ball_on_ramp(w, "A", x0, 0.0, **kw, mat="steel", e=p["e_pair"], tint=0)
    _ball_on_ramp(w, "B", x0 + p["gap"], 0.0, **kw, mat="rubber", e=p["e_pair"],
                  rho=1500.0 * p["m_ratio"], tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M032")
def _m032_classify(tr, events):
    """Reads B's speed increment in the rear-end collision (monotonic in gap), not who ends up in front (both move on along
        +x in the same order).
    """
    ev = _pair(events, "A", "B")
    if not ev:
        return "no_catch"
    dv = _speed_jump(tr, "B", ev[0]["frames"])
    if dv < 0.10:
        return "soft_catch"
    if dv < 0.22:
        return "firm_catch"
    return "hard_catch"


_M033_RUN, _M033_TOP = 0.52, -0.26


@mechanism(
    mid="M033", bodies=2, group=GRP,
    description="A is released at rest and rolls down the ramp while B is pushed up the ramp from its foot -> they collide somewhere on the slope",
    observables=["C", "T", "D"],
    outcomes=["meet_high", "meet_mid", "meet_low", "no_meet"],
    axes={
        "vB_up": Axis(0.28, 0.46, unit="m/s", decision=True,
                      why="initial uphill speed of B: uphill deceleration 0.30 m/s^2, climb v^2 / 0.60: 0.46 -> 0.35 m (meeting in the upper third), 0.28 -> 0.13 m (lower third); bounds keep B below the top and the meeting before 3.2 s"),
        "drop_track": Axis(0.015, 0.022, unit="m",
                           why="ramp drop (A's downhill acceleration; larger drops would make the collision earlier than 0.8 s)"),
        "m_ratio": Axis(0.60, 1.80, scale="log", why="m_B/m_A, decides who is pushed back"),
        "e_pair": Axis(E_LO, E_HI, why="restitution (in-situ range)"),
    },
)
def m033(p, w: World):
    """One 520 mm gentle ramp: A is released at the top, B starts at the bottom with an uphill velocity.

        Steel and a very gentle slope (sin(theta) ~ 0.035): B climbs far (meeting points spread out), A descends slowly
        (meeting at 1.1-2.2 s), and rubber or wood would not move on such a slope. B's initial velocity is an initial
        state, not an applied force.
    """
    w.table_mu_r = 0.030
    r = 0.030
    drop = p["drop_track"]
    w.ramp("track", 0.0, 0.0, run=_M033_RUN, drop=drop, d=+1, width=0.16)
    kw = dict(cx=0.0, run=_M033_RUN, drop=drop, d=+1, r=r)
    _ball_on_ramp(w, "A", -0.24, 0.0, **kw, mat="steel", e=p["e_pair"], tint=0)
    _ball_on_ramp(w, "B", +0.24, 0.0, **kw, mat="steel", e=p["e_pair"],
                  rho=7850.0 * p["m_ratio"], v=(-p["vB_up"], 0.0, 0.0),
                  omega=_roll_w(-p["vB_up"], 0.0, r), tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M033")
def _m033_classify(tr, events):
    """Reads the height along the ramp at which the collision happens: s = (meeting x - top x) / run, 0 = top, 1 = bottom;
        decreases monotonically with B's speed.
    """
    x = _contact_mid_x(tr, events, "A", "B")
    if x is None:
        return "no_meet"
    s = (x - _M033_TOP) / _M033_RUN
    if s < 0.45:
        return "meet_high"
    if s < 0.62:
        return "meet_mid"
    return "meet_low"


_M034_CX, _M034_RUN = 0.21, 0.26
_M034_OUT_DROP = 0.012


@mechanism(
    mid="M034", bodies=2, group=GRP,
    description="A is released at rest from the left slope -> hits the resting B at the bottom of the valley -> B climbs the right slope to some height and rolls back to the bottom",
    observables=["C", "T", "H"],
    outcomes=["climb_low", "climb_mid", "climb_high", "no_launch"],
    axes={
        "h_rel": Axis(0.35, 1.00, unit="fraction of the ramp height", decision=True,
                      why="release height of A as a fraction of the left ramp height, sets the impact speed v = sqrt(2 a L): 1.00 -> B climbs 48% of the right ramp, 0.35 -> 16%; the climb grows with v^2, strictly monotonic"),
        "m_ratio": Axis(0.60, 1.60, scale="log",
                        why="m_B/m_A: a heavier B gets less speed and climbs less"),
        "e_pair": Axis(E_LO, E_HI, why="restitution, sets how much speed is passed on"),
        "x_B": Axis(0.00, 0.06, unit="m",
                    why="position of B on the flat valley floor (shifts the main event from 1.0 to 1.3 s without changing the impact speed)"),
    },
)
def m034(p, w: World):
    """Left ramp (drop 0.018) delivers, right ramp (drop 0.012) receives, with a 160 mm flat valley between them.

        The right ramp is gentler so that B climbs a wide range (16-48% of its length); B never passes the top and always
        rolls back into the valley.
    """
    r = 0.030
    run, in_drop = _M034_RUN, 0.018
    w.ramp("trackIn", -_M034_CX, 0.0, run=run, drop=in_drop, d=+1, width=0.16)
    w.ramp("trackOut", +_M034_CX, 0.0, run=run, drop=_M034_OUT_DROP, d=-1, width=0.16)
    x_top = -_M034_CX - run / 2 + 0.02
    ax = x_top + (1.0 - p["h_rel"]) * (run - 0.04)
    _ball_on_ramp(w, "A", ax, 0.0, cx=-_M034_CX, run=run, drop=in_drop, d=+1, r=r,
                  mat="steel", e=p["e_pair"], tint=0)
    w.ball("B", p["x_B"], 0.0, r=r, mat="steel", e=p["e_pair"],
           rho=7850.0 * p["m_ratio"], tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M034")
def _m034_classify(tr, events):
    """Reads the highest point B reaches on the right ramp: B is at rest before the contact, so every millimetre of climb
        comes from the contact (climb ~ v_B^2, monotonic in h_rel).
    """
    if not _pair(events, "A", "B"):
        return "no_launch"
    P = np.asarray(tr["positions"], float)
    x_max = float(P[:, _idx(tr, "B"), 0].max())
    foot = _M034_CX - _M034_RUN / 2
    f = (x_max - foot) / _M034_RUN
    if f < 0.14:
        return "climb_low"
    if f < 0.34:
        return "climb_mid"
    return "climb_high"


_M035_MERGE = -0.06
_M035_DY = 0.026


@mechanism(
    mid="M035", bodies=2, group=GRP,
    description="A takes a long gentle track, B a short steep one; both exits point the same way and merge into one lane -> the arrival order at the merge decides who is in front",
    observables=["T", "O", "C"],
    outcomes=["A_leads", "tie_contact", "B_leads"],
    notes="the two lanes are 52 mm apart (< 2r = 60 mm), so simultaneous arrivals touch sideways (a real merge contact); with a large lead on either side there is no contact (pure timing outcome)",
    axes={
        "drop_B": Axis(0.008, 0.020, unit="m", decision=True,
                       why="drop of the short track (B, span 0.16 m; A's long track 0.30 m has 0.020): 0.020 -> B reaches the merge line at 0.69 s, long before A (1.44 s); 0.008 -> B needs 2.0 s and arrives after A; flip near 0.013"),
        "drop_A": Axis(0.018, 0.024, unit="m",
                       why="drop of the long track, shifts A's arrival (the flip stays within the drop_B axis)"),
        "e_pair": Axis(E_LO, E_HI, why="restitution (only matters for the glancing contact of simultaneous arrivals)"),
        "m_ratio": Axis(0.60, 1.60, scale="log", why="m_B/m_A, decides who is deflected in the glancing contact"),
    },
)
def m035(p, w: World):
    """Two parallel narrow tracks (48 mm wide) ending at the merge line x=-0.06, both exiting along +x.

        Rubber balls stop within 0.42 m after the ramps (steel would leave the table). The lanes are only 52 mm apart, less
        than the 60 mm centre distance, so simultaneous arrivals must touch.
    """
    r = 0.030
    run_a, run_b = 0.30, 0.16
    cx_a = _M035_MERGE - run_a / 2
    cx_b = _M035_MERGE - run_b / 2
    w.ramp("trackA", cx_a, +_M035_DY, run=run_a, drop=p["drop_A"], d=+1, width=0.048)
    w.ramp("trackB", cx_b, -_M035_DY, run=run_b, drop=p["drop_B"], d=+1, width=0.048)
    _ball_on_ramp(w, "A", cx_a - run_a / 2 + 0.02, +_M035_DY,
                  cx=cx_a, run=run_a, drop=p["drop_A"], d=+1, r=r,
                  mat="rubber", e=p["e_pair"], tint=0)
    _ball_on_ramp(w, "B", cx_b - run_b / 2 + 0.02, -_M035_DY,
                  cx=cx_b, run=run_b, drop=p["drop_B"], d=+1, r=r,
                  mat="rubber", e=p["e_pair"], rho=1500.0 * p["m_ratio"], tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M035")
def _m035_classify(tr, events):
    """Reads the signed time difference of the two balls crossing the merge line (arrival order); monotonic in drop_B
        (contact or not would give the same label at both ends of the axis).
    """
    P = np.asarray(tr["positions"], float)
    fps = float(tr["fps"])

    def cross_t(nm):
        xs = P[:, _idx(tr, nm), 0]
        hit = np.nonzero(xs > _M035_MERGE)[0]
        return float(hit[0]) / fps if hit.size else float("inf")

    ta, tb = cross_t("A"), cross_t("B")
    if not (math.isfinite(ta) or math.isfinite(tb)):
        return "tie_contact"
    dt = ta - tb
    if dt < -0.12:
        return "A_leads"
    if dt > 0.12:
        return "B_leads"
    return "tie_contact"


_M036_CX, _M036_RUN = -0.24, 0.28
_M036_XCROSS = 0.10


@mechanism(
    mid="M036", bodies=2, group=GRP,
    description="A comes down a ramp and goes straight, B comes along a sideways path; the two routes cross at one point -> the timing decides between a collision and a miss",
    observables=["C", "T", "X", "D"],
    outcomes=["cross_hit", "clip", "graze", "miss"],
    notes="B's \"track\" is a straight flat approach: ramps can only pitch about y, so the lateral lane is flat (initial velocity)",
    axes={
        "lag": Axis(0.0, 1.35, unit="R_sum", decision=True,
                    why="how far A has passed the crossing point when B arrives (in units of the sum of radii, 0.06 m): 0 = B hits A's side, 1.0 = grazes the tail, > 1.0 = A has passed; one-sided values avoid a miss-hit-miss sandwich"),
        "drop_track": Axis(0.015, 0.022, unit="m",
                           why="ramp drop, sets A's exit speed (0.36-0.44 m/s) and arrival at the crossing (1.7-2.0 s); wood stops within 0.4 m afterwards"),
        "run_B": Axis(0.16, 0.26, unit="m",
                      why="run-up of B; B's speed is solved from it and the arrival time, keeping B's start on the table"),
        "m_ratio": Axis(0.80, 2.40, scale="log",
                        why="m_B/m_A: a heavier B deflects A more (needed for cross_hit)"),
        "e_pair": Axis(E_LO, E_HI, why="restitution (in-situ range)"),
    },
)
def m036(p, w: World):
    """A rolls down a ramp from rest and then straight along y=0; B crosses from the -y side; the lines meet at (0.10, 0).

        B's speed is solved so that B finishes run_B exactly when A reaches crossing + lag 2r (as in M003), which makes lag
        a clean decision axis.
    """
    r = 0.030
    drop = p["drop_track"]
    mat = "wood"
    w.ramp("track", _M036_CX, 0.0, run=_M036_RUN, drop=drop, d=+1, width=0.16)
    x0 = _M036_CX - _M036_RUN / 2 + 0.02
    _ball_on_ramp(w, "A", x0, 0.0, cx=_M036_CX, run=_M036_RUN, drop=drop, d=+1, r=r,
                  mat=mat, e=p["e_pair"], tint=0)

    a_up = max(0.02, _a_down(mat, _M036_RUN, drop))
    l_ramp = _M036_RUN - 0.02 - 0.02
    t1 = math.sqrt(2 * l_ramp / a_up)
    v1 = a_up * t1
    a_f = _a_flat(mat)
    d_flat = (_M036_XCROSS + p["lag"] * 2 * r) - (_M036_CX + _M036_RUN / 2)
    disc = v1 * v1 - 2 * a_f * d_flat
    t2 = (v1 - math.sqrt(disc)) / a_f if disc > 1e-9 else 3.0
    T = t1 + t2
    vB = (p["run_B"] + 0.5 * a_f * T * T) / T
    w.ball("B", _M036_XCROSS, -p["run_B"], r=r, mat=mat, e=p["e_pair"],
           rho=700.0 * p["m_ratio"], v=(0.0, vB, 0.0), omega=_roll_w(0.0, vB, r), tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M036")
def _m036_classify(tr, events):
    """Reads how many degrees A itself is deflected (A moves straight along +x before the crossing; decreases with lag)."""
    ev = _pair(events, "A", "B")
    if not ev:
        return "miss"
    deg = _deflect_deg(tr, "A", ev[0]["frames"])
    if deg is None:
        return "miss"
    if deg > 18.0:
        return "cross_hit"
    if deg > 5.0:
        return "clip"
    return "graze"


_M037_CX, _M037_RUN, _M037_W = -0.02, 0.26, 0.50


@mechanism(
    mid="M037", bodies=2, group=GRP,
    description="A and B cross the same gentle incline in opposite directions -> their gravity-bent paths meet at some point",
    observables=["C", "T", "D"],
    outcomes=["meet_minus_y", "meet_center", "meet_plus_y"],
    notes="circular tracks cannot be built (ramps only pitch about y, no curved props); approximated by crossing a gentle slope: the balls enter with lateral velocity and gravity bends their paths into parabolas, so they come around in opposite directions and meet somewhere (opposite motion and meeting azimuth kept, parabolic instead of circular paths)",
    axes={
        "v_split": Axis(0.28, 0.72, decision=True,
                        why="A's share of the summed speeds (vA = v_sum s, vB = v_sum (1-s)): with a fixed sum the meeting time hardly changes while the meeting position moves monotonically with s (y ~ -0.075 at 0.28, +0.075 at 0.72)"),
        "v_sum": Axis(0.32, 0.44, unit="m/s",
                      why="sum of the two speeds, sets the meeting time alone (1.25 s at 0.32, 0.85 s at 0.44)"),
        "drop_track": Axis(0.003, 0.005, unit="m",
                           why="slope drop (span 0.26 m): g sin(theta) / 1.4 < mu_r g (sin(theta) < 0.020 for wood) so that the balls do not keep accelerating; 0.004 bends the paths by a visible 78 mm in 1.2 s"),
        "m_ratio": Axis(0.60, 1.60, scale="log", why="m_B/m_A, decides who is pushed back"),
        "e_pair": Axis(E_LO, E_HI, why="restitution (in-situ range)"),
    },
)
def m037(p, w: World):
    """A 260 x 500 mm gentle slope crossed by A from the -y side and B from the +y side at the same time; both fall
        downslope identically, so their x always match and the collision is head-on in y.
    """
    r = 0.030
    drop = p["drop_track"]
    vA = p["v_sum"] * p["v_split"]
    vB = p["v_sum"] * (1.0 - p["v_split"])
    w.ramp("dish", _M037_CX, 0.0, run=_M037_RUN, drop=drop, d=+1, width=_M037_W)
    kw = dict(cx=_M037_CX, run=_M037_RUN, drop=drop, d=+1, r=r)
    _ball_on_ramp(w, "A", -0.10, -0.20, **kw, mat="wood", e=p["e_pair"],
                  v=(0.0, vA, 0.0), omega=_roll_w(0.0, vA, r), tint=0)
    _ball_on_ramp(w, "B", -0.10, +0.20, **kw, mat="wood", e=p["e_pair"],
                  rho=700.0 * p["m_ratio"],
                  v=(0.0, -vB, 0.0), omega=_roll_w(0.0, -vB, r), tint=1)
    w.motion_axis_deg = 90.0
    return w


@classifier("M037")
def _m037_classify(tr, events):
    """Reads the y position of the meeting (set only by how the speed is shared between the two balls)."""
    ev = _pair(events, "A", "B")
    if not ev:
        return "meet_center"
    P = np.asarray(tr["positions"], float)
    i = ev[0]["frames"][0]
    y = float((P[i, _idx(tr, "A"), 1] + P[i, _idx(tr, "B"), 1]) / 2)
    if y < -0.025:
        return "meet_minus_y"
    if y > 0.025:
        return "meet_plus_y"
    return "meet_center"


_M038_CX, _M038_RUN, _M038_W, _M038_Y = 0.0, 0.30, 0.44, -0.13


@mechanism(
    mid="M038", bodies=2, group=GRP,
    description="A and B cross the same gentle incline in the same direction, A behind and faster -> it catches up with B in front",
    observables=["C", "T", "O"],
    outcomes=["catch", "catch_late", "no_catch"],
    notes="as in M037, the curved track is approximated by a curved path on a gentle slope; both balls have the same material and downslope acceleration, so the relative motion is a one-dimensional pursuit",
    axes={
        "dv": Axis(0.015, 0.075, unit="m/s", decision=True,
                   why="how much faster A is than B: same material -> same deceleration -> constant speed difference, catch-up at t = 0.06 / dv (0.075 -> 0.8 s, 0.03 -> 2.0 s); below about 0.033 A's extra range is too short and it never catches up (flip within the axis)"),
        "vB": Axis(0.20, 0.30, unit="m/s",
                   why="initial speed of the leading ball (sets the total travel, shifts the flip slightly)"),
        "gap": Axis(0.11, 0.14, unit="m",
                    why="initial centre distance (0.12 m: 0.06 m to close; narrow because it scales the catch-up time)"),
        "drop_track": Axis(0.003, 0.005, unit="m",
                           why="slope drop (span 0.30 m): sin(theta) < mu_r so that the balls stop eventually, while the paths bend visibly (0.20 m in 2 s)"),
        "e_pair": Axis(E_LO, E_HI, why="restitution, decides whether the balls stick or separate after the rear-end collision"),
    },
)
def m038(p, w: World):
    """A behind B, both crossing the gentle slope along +y and bent towards +x by gravity. The speed difference is kept at
        0.015-0.075 m/s: only 60 mm must be closed, so larger differences would catch up before 0.8 s.
    """
    r = 0.030
    drop = p["drop_track"]
    w.ramp("dish", _M038_CX, _M038_Y, run=_M038_RUN, drop=drop, d=+1, width=_M038_W)
    kw = dict(cx=_M038_CX, run=_M038_RUN, drop=drop, d=+1, r=r)
    vb = p["vB"]
    va = vb + p["dv"]
    _ball_on_ramp(w, "A", -0.12, -0.30, **kw, mat="wood", e=p["e_pair"],
                  v=(0.0, va, 0.0), omega=_roll_w(0.0, va, r), tint=0)
    _ball_on_ramp(w, "B", -0.12, -0.30 + p["gap"], **kw, mat="wood", e=p["e_pair"],
                  v=(0.0, vb, 0.0), omega=_roll_w(0.0, vb, r), tint=1)
    w.motion_axis_deg = 90.0
    return w


@classifier("M038")
def _m038_classify(tr, events):
    """Reads whether and when A catches up (the catch time), monotonic in dv."""
    ev = _pair(events, "A", "B")
    if not ev:
        return "no_catch"
    return "catch" if ev[0]["t0"] < 1.6 else "catch_late"


_M039_X0, _M039_X1 = -0.40, -0.06


@mechanism(
    mid="M039", bodies=2, group=GRP,
    description="A rolls along an upper platform to its edge -> drops a short distance onto the table -> enters the path of the resting B below and hits it",
    observables=["C", "D", "X"],
    outcomes=["forward", "wide", "sideways", "miss"],
    notes="the drop is allowed (height <= 1 D); with the dissipative table and only 12-34 mm this is not a drop-and-bounce mechanism",
    axes={
        "b_impact": Axis(0.20, 1.30, unit="R_sum", decision=True,
                         why="lateral offset of A's landing path from B's centre (in units of the sum of radii): B leaves at asin(b) (0.5 -> 30 deg, 0.87 -> 60 deg, > 1 -> miss), strictly monotonic"),
        "h_step": Axis(0.012, 0.034, unit="m",
                       why="height of the upper level (at most 0.57 D; smaller drops avoid take-off); also changes the flight time and landing point"),
        "v0": Axis(0.34, 0.46, unit="m/s",
                   why="initial speed of A on the upper platform (impact at 1.0-1.4 s)"),
        "m_ratio": Axis(0.60, 2.00, scale="log", why="m_B/m_A, sets the speed sharing after scattering"),
        "e_pair": Axis(E_LO, E_HI, why="restitution (in-situ range)"),
    },
)
def m039(p, w: World):
    """The upper level is a 340 x 160 mm static platform; A rolls off it, drops h_step to the table and hits B. A ramp cannot
        be used as the upper level (its foot always rests on the table); B is placed 80 mm behind A's landing point
        (exit edge + v0 sqrt(2h/g)).
    """
    r = 0.030
    h = p["h_step"]
    cx = (_M039_X0 + _M039_X1) / 2
    w.step("deck", cx, 0.0, size=(_M039_X1 - _M039_X0, 0.16, h))
    w.ball("A", _M039_X0 + 0.04, 0.0, r=r, mat="wood", e=p["e_pair"],
           v=(p["v0"], 0.0, 0.0), omega=_roll_w(p["v0"], 0.0, r),
           z=w.table_top_z + h + r, tint=0)
    x_land = _M039_X1 + p["v0"] * math.sqrt(2 * h / G)
    w.ball("B", x_land + 0.08, p["b_impact"] * 2 * r, r=r, mat="wood", e=p["e_pair"],
           rho=700.0 * p["m_ratio"], tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M039")
def _m039_classify(tr, events):
    """Reads B's exit direction (B at rest before; asin(b) analytically)."""
    ev = _pair(events, "A", "B")
    if not ev:
        return "miss"
    deg = _dir_deg(tr, "B", ev[0]["frames"][1])
    if deg is None:
        return "miss"
    if deg < 30.0:
        return "forward"
    if deg < 65.0:
        return "wide"
    return "sideways"


_M040_JX = 0.06
_M040_D = 0.27
_M040_ANG = math.radians(35.0)


def _v_for_arrival(d: float, t: float, a: float) -> float:
    """Initial speed needed to cover d in t seconds under rolling deceleration a (layouts are derived from arrival times)."""
    return (d + 0.5 * a * t * t) / t


@mechanism(
    mid="M040", bodies=3, group=GRP,
    description="A takes a ramp, B and C each take an inclined flat track, the three paths meet at one point -> the arrival order decides who hits whom first",
    observables=["O", "T", "C"],
    outcomes=["C_early", "C_late", "no_contact"],
    notes="all three balls are rubber: the first to arrive stops within a few centimetres of the meeting point, so the arrival order really decides the contact order",
    axes={
        "t_C": Axis(0.51667, 0.95, unit="s", decision=True,
                    why="arrival time of C (speed solved from v = (d + a t^2 / 2) / t): A arrives at about 1.3 s, B at 1.05-1.30 s; t_C < t_A makes the first contact involve C, t_C > t_A makes it A-B; the flip is A's arrival time, mid-axis (upper bound from the range of rubber)"),
        "t_B": Axis(1.05, 1.30, unit="s",
                    why="arrival time of B (speed solved the same way); shifts the flip"),
        "drop_track": Axis(0.020, 0.028, unit="m",
                           why="drop of A's ramp (rubber needs sin(theta) > 0.020; A arrives at 1.3 s)"),
        "ang_deg": Axis(28.0, 42.0, unit="deg",
                        why="angle of B's and C's approaches to A's approach (small: nearly collinear, more sensitive order; large: Y-shaped merge); does not change arrival times"),
        "e_pair": Axis(E_LO, E_HI, why="restitution (in-situ range)"),
    },
)
def m040(p, w: World):
    """A rolls in from the -x ramp, B from the lower right and C from the upper right, all aimed at (0.06, 0).

        B and C move straight (initial velocity), so G4 passes naturally; their speeds are solved from covering 0.27 m in t
        seconds, so geometry and timing are decoupled and t_C changes only the timing.
    """
    r = 0.030
    run, cx = 0.24, -0.22
    drop = p["drop_track"]
    a_flat = _a_flat("rubber")
    ang = math.radians(p["ang_deg"])
    w.ramp("trackA", cx, 0.0, run=run, drop=drop, d=+1, width=0.16)
    _ball_on_ramp(w, "A", cx - run / 2 + 0.02, 0.0, cx=cx, run=run, drop=drop, d=+1,
                  r=r, mat="rubber", e=p["e_pair"], tint=0)
    for nm, sgn, t_arr, tint in (("B", -1.0, p["t_B"], 1), ("C", +1.0, p["t_C"], 2)):
        x0 = _M040_JX + _M040_D * math.cos(ang)
        y0 = sgn * _M040_D * math.sin(ang)
        v = _v_for_arrival(_M040_D, t_arr, a_flat)
        vx, vy = -v * math.cos(ang), -sgn * v * math.sin(ang)
        w.ball(nm, x0, y0, r=r, mat="rubber", e=p["e_pair"],
               v=(vx, vy, 0.0), omega=_roll_w(vx, vy, r), tint=tint)
    w.motion_axis_deg = 0.0
    return w


@classifier("M040")
def _m040_classify(tr, events):
    """Reads which pair makes the first contact: the first ball to arrive stops at the meeting point and a later one hits it,
        so the first pair encodes the arrival order (final positions are indistinguishable).
    """
    if not events:
        return "no_contact"
    return "C_early" if "C" in events[0]["pair"] else "C_late"
