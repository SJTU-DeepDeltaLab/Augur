"""Mechanism group G04: M061-M080.

  VII  platform edges and short losses of support  M061-M070
  VIII moving stops, removed supports and passive release  M071-M080

Drops are at most 1.0 D and objects must not take off again after landing (G2): platforms are thin (0.27-0.6 D; the
bounce limit e_eff^2 h <= 0.03 D requires h <= 0.6 D). Arrival times are solved from the travel distance and the
rolling resistance so that the first contact is >= 0.8 s within the 750 mm action area. Classifiers read changes of
support state (drop below the initial height), contact times and exit edges, not final positions.
"""

from __future__ import annotations

import math

import numpy as np

from .spec import Axis, classifier, mechanism
from .world import World

G = 9.81

A_ROLL = {"steel": 0.0589, "glass": 0.0785, "wood": 0.1374, "nylon": 0.1079, "rubber": 0.1962}


def _v_start(run: float, t_app: float, a: float) -> float:
    """Solve the initial speed so that an object covers `run` in t_app seconds (uniform rolling deceleration). Speed and
        arrival time are the same degree of freedom inside the action area, so only the time is an axis.
    """
    return run / t_app + 0.5 * a * t_app


def _v_hit(run: float, t_app: float, a: float) -> float:
    """Speed left on reaching the target."""
    return max(0.02, _v_start(run, t_app, a) - a * t_app)


def _v_target(v_in: float, m_ratio: float, e: float) -> float:
    """One-dimensional collision: post-collision speed of the struck body (m_ratio = m_target / m_striker)."""
    return v_in * (1.0 + e) / (1.0 + m_ratio)


def _stop_dist(v: float, a: float) -> float:
    """Sliding distance under uniform rolling deceleration (normalises the edge distance)."""
    return v * v / (2.0 * max(a, 1e-6))


def _plat(w: World, name: str, x_lo: float, x_hi: float, h: float,
          y_half: float = 0.10, mat: str = "wood") -> float:
    """Build a thin upper platform on the table and return its +x edge coordinate (y_half <= 0.12 keeps the action area small)."""
    w.step(name, 0.5 * (x_lo + x_hi), 0.0, size=(x_hi - x_lo, 2 * y_half, h), mat=mat)
    return x_hi


def _P(tr):
    return np.asarray(tr["positions"], float)


def _k(tr, nm):
    return list(tr["names"]).index(nm)


def _drop(tr, nm) -> float:
    """Largest drop below the object's own initial height (m); tells whether it fell off a platform."""
    P, k = _P(tr), _k(tr, nm)
    return float(P[0, k, 2] - P[:, k, 2].min())


def _drop_t(tr, nm, thr: float = 0.008):
    """Time at which the object starts dropping noticeably (s); None if it does not."""
    P, k = _P(tr), _k(tr, nm)
    fps = float(tr["fps"])
    idx = np.nonzero((P[0, k, 2] - P[:, k, 2]) > thr)[0]
    return float(idx[0]) / fps if idx.size else None


def _ev(events, a, b):
    for e in events:
        if set(e["pair"]) == {a, b}:
            return e
    return None


def _disp(tr, nm) -> float:
    """Total horizontal displacement (m)."""
    P, k = _P(tr), _k(tr, nm)
    return float(np.linalg.norm(P[:, k, :2] - P[0, k, :2], axis=1).max())


def _exit_edge(tr, nm) -> str:
    """Whether an object leaves the platform over the X edge, the Y edge or the corner, read from the direction of its
        horizontal velocity at the moment it starts to fall (components of similar size = corner).
    """
    t = _drop_t(tr, nm)
    if t is None:
        return "none"
    V = np.asarray(tr["lin_vel"], float)
    k, f = _k(tr, nm), int(round(t * float(tr["fps"])))
    f = max(0, min(len(V) - 1, f))
    vx, vy = abs(float(V[f, k, 0])), abs(float(V[f, k, 1]))
    if vx + vy < 1e-4:
        return "none"
    if vx > 2.0 * vy:
        return "x"
    if vy > 2.0 * vx:
        return "y"
    return "corner"


def _yaw_change(tr, nm) -> float:
    """Accumulated rotation about the vertical axis (deg), used by M070 (rotate first, then cross the edge)."""
    Q = np.asarray(tr["quaternions"], float)
    k = _k(tr, nm)
    w_, x_, y_, z_ = Q[:, k, 0], Q[:, k, 1], Q[:, k, 2], Q[:, k, 3]
    yaw = np.arctan2(2 * (w_ * z_ + x_ * y_), 1 - 2 * (y_ ** 2 + z_ ** 2))
    d = np.abs((np.diff(yaw) + math.pi) % (2 * math.pi) - math.pi)
    return float(math.degrees(d.sum()))



@mechanism(
    mid="M061", bodies=2, group="VII platform edges and short losses of support",
    description="A hits B, which rests near the edge of a thin platform, horizontally -> B goes over the edge onto the lower table / stays on the platform",
    observables=["C", "S", "T"],
    outcomes=["fall", "stay", "no_hit"],
    axes={
        "edge_frac": Axis(0.30, 1.70, unit="d_stop", decision=True,
                          why="distance of B to the platform edge divided by B's predicted post-collision sliding distance: < 1 leaves over the edge, > 1 stays (a ratio because post-collision speeds vary by 3x)"),
        "t_app": Axis(0.85, 1.50, unit="s",
                      why="time at which A reaches B (>= 0.8 s for G6; leaves time for B's fall within 4.5 s)"),
        "run": Axis(0.24, 0.34, unit="m",
                    why="net travel of A to B (surface gap)"),
        "m_ratio": Axis(0.50, 2.00, scale="log",
                        why="mass ratio B/A via density (radius fixed), sets how much momentum B receives"),
        "e_pair": Axis(0.21, 0.52,
                       why="ball-ball restitution (in-situ range)"),
        "h_plat": Axis(0.016, 0.032, unit="m",
                       why="thickness of the thin platform = drop height (0.27-0.53 D)"),
    },
)
def m061(p, w: World):
    r = 0.030
    aA, aB = A_ROLL["steel"], A_ROLL["rubber"]
    vA = _v_start(p["run"], p["t_app"], aA)
    vB = _v_target(_v_hit(p["run"], p["t_app"], aA), p["m_ratio"], p["e_pair"])
    edge_gap = min(0.22, max(0.032, p["edge_frac"] * _stop_dist(vB, aB)))
    x_e = 0.22
    xB = x_e - edge_gap
    xA = xB - 2 * r - p["run"]
    _plat(w, "plat", xA - 0.05, x_e, p["h_plat"])
    z_top = w.table_top_z + p["h_plat"]
    w.ball("A", xA, 0.0, r=r, mat="steel", e=p["e_pair"], v=(vA, 0, 0),
           z=z_top + r, tint=0)
    w.ball("B", xB, 0.0, r=r, mat="rubber", e=p["e_pair"],
           rho=1500.0 * p["m_ratio"], z=z_top + r, tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M061")
def _m061(tr, events):
    """Reads whether the collision changed B's support state: B fell off the platform iff it ends more than 10 mm below its
        initial height (the thinnest platform is 16 mm).
    """
    if _ev(events, "A", "B") is None:
        return "no_hit"
    return "fall" if _drop(tr, "B") > 0.010 else "stay"


@mechanism(
    mid="M062", bodies=2, group="VII platform edges and short losses of support",
    description="A rolls off the edge of an upper thin platform and lands from a very low height on the back of a lying cylinder B on a lower platform -> B is pushed over the lower edge / stays on the platform",
    observables=["C", "S", "T"],
    outcomes=["fall", "stay", "no_hit"],
    axes={
        "m_ratio": Axis(0.40, 5.00, scale="log", decision=True,
                        why="mass ratio B/A via density: the impulse of the landing A gives B a speed ~1/(1 + m_ratio): light B rolls over the edge gap and falls, heavy B moves a few centimetres and stays; monotonic and decoupled from the timing axis"),
        "land_x": Axis(0.038, 0.060, unit="m",
                       why="horizontal distance from B's axis to the riser of the upper level (contact on B's upper rear shoulder, normal 30-55 deg from vertical: forward push, not pure downward press)"),
        "drop": Axis(0.008, 0.016, unit="m",
                     why="free drop of A from the upper edge to B's top (0.17-0.33 D; bounded by the branch where A misses B and falls to the lower level)"),
        "t_app": Axis(0.85, 1.40, unit="s",
                      why="time for A to reach the edge of the upper platform (plus 40-60 ms of fall = main event; A|B is the only possible contact pair)"),
        "run": Axis(0.22, 0.30, unit="m",
                    why="travel of A on the upper platform (with t_app gives the initial speed)"),
        "edge_gap": Axis(0.040, 0.110, unit="m",
                         why="distance from B to the +x edge of the lower platform (B is a lying cylinder, a = 0.137 m/s^2)"),
        "e_pair": Axis(0.21, 0.52, why="restitution, how much A bounces up and how much B receives"),
    },
)
def m062(p, w: World):
    rA, rB, h_lo, hcyl = 0.024, 0.016, 0.014, 0.080
    aA = A_ROLL["nylon"]
    vA = _v_start(p["run"], p["t_app"], aA)
    h_hi = h_lo + 2 * rB + p["drop"]
    x_ledge = -0.02
    xB = x_ledge + p["land_x"]
    x_e_lo = xB + p["edge_gap"]
    _plat(w, "plat_lo", x_ledge, x_e_lo, h_lo)
    _plat(w, "plat_hi", x_ledge - 0.36, x_ledge, h_hi)
    w.ball("A", x_ledge - p["run"] - rA, 0.0, r=rA, mat="nylon", e=p["e_pair"],
           v=(vA, 0, 0), z=w.table_top_z + h_hi + rA, tint=0)
    mA = 1150.0 * (4 / 3) * math.pi * rA ** 3
    w.cylinder("B", xB, 0.0, r=rB, h=hcyl, mat="wood", e=p["e_pair"], lying=True,
               rho=p["m_ratio"] * mA / (math.pi * rB ** 2 * hcyl),
               z=w.table_top_z + h_lo + rB, tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M062")
def _m062(tr, events):
    if _ev(events, "A", "B") is None:
        return "no_hit"
    return "fall" if _drop(tr, "B") > 0.008 else "stay"


@mechanism(
    mid="M063", bodies=2, group="VII platform edges and short losses of support",
    description="A and B collide head-on on a narrow strip platform -> the sideways kick decides whether none / A / B / both fall off",
    observables=["C", "S", "D"],
    outcomes=["none", "A_only", "B_only", "both"],
    axes={
        "delta": Axis(0.0, 0.070, unit="m", decision=True,
                      why="lateral offset of the two balls (delta/2 each): 0 = head-on, they separate only along x; larger offsets tilt the collision normal and push first the lighter ball, then both, over the side edges"),
        "beam_w": Axis(0.09, 0.16, unit="m",
                       why="width of the strip platform (lateral margin; ball centres beyond the half width lose support)"),
        "t_app": Axis(0.90, 1.60, unit="s", why="collision time (main event; >= 0.9 s)"),
        "run": Axis(0.20, 0.30, unit="m", why="net travel of each ball (head-on, half each)"),
        "m_ratio": Axis(0.55, 1.80, scale="log", why="mass ratio B/A, decides whose lateral speed is larger and who leaves first"),
        "e_pair": Axis(0.21, 0.52, why="restitution, sets the separation speed and lateral escape"),
        "h_plat": Axis(0.016, 0.030, unit="m", why="strip thickness = drop height (0.27-0.5 D)"),
    },
)
def m063(p, w: World):
    r = 0.030
    a = A_ROLL["rubber"]
    v = _v_start(p["run"] * 0.5, p["t_app"], a)
    w.step("beam", 0.0, 0.0, size=(0.62, p["beam_w"], p["h_plat"]))
    z = w.table_top_z + p["h_plat"] + r
    xh = r + p["run"] * 0.5
    w.ball("A", -xh, -p["delta"] * 0.5, r=r, mat="rubber", e=p["e_pair"],
           v=(v, 0, 0), z=z, tint=0)
    w.ball("B", +xh, +p["delta"] * 0.5, r=r, mat="rubber", e=p["e_pair"],
           v=(-v, 0, 0), rho=1500.0 * p["m_ratio"], z=z, tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M063")
def _m063(tr, events):
    if _ev(events, "A", "B") is None:
        return "none"
    fa = _drop(tr, "A") > 0.010
    fb = _drop(tr, "B") > 0.010
    return {(False, False): "none", (True, False): "A_only",
            (False, True): "B_only", (True, True): "both"}[(fa, fb)]


@mechanism(
    mid="M064", bodies=2, group="VII platform edges and short losses of support",
    description="B rolls towards the edge of a thin platform while A comes from behind -> is B caught first, or does it go over the edge first",
    observables=["T", "O", "S"],
    outcomes=["collide_first", "edge_first", "no_event"],
    axes={
        "dv": Axis(-0.06, 0.40, unit="m/s", decision=True,
                   why="how much faster A is than B: a race between catching B and B reaching the edge first; the flip depends on spacing, edge distance and rolling resistance"),
        "vB": Axis(0.16, 0.30, unit="m/s", why="initial speed of B (reaches the edge within the clip, not before 0.8 s)"),
        "gap": Axis(0.10, 0.20, unit="m", why="initial surface gap between A and B"),
        "edge_dist": Axis(0.24, 0.34, unit="m",
                          why="distance from B to the edge (edge crossing at 0.8-2.1 s)"),
        "e_pair": Axis(0.21, 0.52, why="restitution (how far B is pushed after being caught)"),
        "h_plat": Axis(0.016, 0.030, unit="m", why="thickness of the thin platform = drop height (0.27-0.5 D)"),
    },
)
def m064(p, w: World):
    w.table_mu_r = 0.030
    r = 0.030
    x_e = 0.26
    xB = x_e - p["edge_dist"]
    xA = xB - 2 * r - p["gap"]
    _plat(w, "plat", xA - 0.05, x_e, p["h_plat"])
    z = w.table_top_z + p["h_plat"] + r
    w.ball("A", xA, 0.0, r=r, mat="steel", e=p["e_pair"],
           v=(p["vB"] + p["dv"], 0, 0), z=z, tint=0)
    w.ball("B", xB, 0.0, r=r, mat="steel", e=p["e_pair"], v=(p["vB"], 0, 0), z=z, tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M064")
def _m064(tr, events):
    """Compares the order of two times (contact vs edge crossing), not final positions; after B falls, A often follows and
        hits it again below, so "any contact" would misclassify edge_first.
    """
    ev = _ev(events, "A", "B")
    t_edge = _drop_t(tr, "B")
    if ev is None:
        return "edge_first" if t_edge is not None else "no_event"
    if t_edge is None:
        return "collide_first"
    return "collide_first" if ev["t0"] < t_edge else "edge_first"


@mechanism(
    mid="M065", bodies=2, group="VII platform edges and short losses of support",
    description="A rolls off the edge of an upper thin platform onto the main table -> does its landing point intercept the moving B crossing sideways",
    observables=["T", "C", "D"],
    outcomes=["hit", "miss"],
    axes={
        "lead": Axis(-0.15, 0.15, unit="s", decision=True,
                     why="how many seconds earlier than A's landing B passes the landing point: 0 = exactly intercepted, larger leads let B pass before A lands (hit vs miss)"),
        "t_app": Axis(0.85, 1.20, unit="s", why="time for A to reach the edge of the upper level (plus the free fall = main event)"),
        "run": Axis(0.22, 0.30, unit="m", why="travel of A on the upper level"),
        "vB": Axis(0.16, 0.24, unit="m/s",
                   why="crossing speed of B (upper bound keeps B's start on the table)"),
        "m_ratio": Axis(0.50, 2.00, scale="log", why="mass ratio B/A via density, how much the landing changes B's velocity"),
        "h_step": Axis(0.018, 0.034, unit="m",
                       why="upper level thickness = A's drop (0.3-0.57 D)"),
    },
)
def m065(p, w: World):
    r = 0.030
    aA = A_ROLL["steel"]
    vA = _v_start(p["run"], p["t_app"], aA)
    v_e = _v_hit(p["run"], p["t_app"], aA)
    x_ledge = -0.06
    tau = math.sqrt(2 * p["h_step"] / G)
    t_land = p["t_app"] + tau
    x_land = x_ledge + v_e * tau + r
    _plat(w, "plat_hi", x_ledge - 0.34, x_ledge, p["h_step"])
    w.ball("A", x_ledge - p["run"] - r, 0.0, r=r, mat="steel", e=0.36,
           v=(vA, 0, 0), z=w.table_top_z + p["h_step"] + r, tint=0)
    y0 = max(0.08, p["vB"] * max(0.15, t_land - p["lead"]))
    w.ball("B", x_land, y0, r=r, mat="steel", e=0.36,
           v=(0, -p["vB"], 0), rho=7850.0 * p["m_ratio"], tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M065")
def _m065(tr, events):
    return "hit" if _ev(events, "A", "B") is not None else "miss"


@mechanism(
    mid="M066", bodies=2, group="VII platform edges and short losses of support",
    description="A leaves the edge of a thin platform and hits the upright block B on the table while still falling -> hit while falling / only after landing",
    observables=["C", "T", "S"],
    outcomes=["midair", "after_landing", "miss"],
    axes={
        "x_off": Axis(0.010, 0.140, unit="m", decision=True,
                      why="horizontal distance from B to the platform edge: near -> A reaches B's top edge while still falling; farther -> A lands first and rolls into B; farther still -> A stops before B; the axis changes in which motion phase the contact happens"),
        "t_app": Axis(0.85, 1.40, unit="s", why="time for A to reach the platform edge"),
        "run": Axis(0.22, 0.30, unit="m", why="travel of A on the platform"),
        "hb": Axis(0.026, 0.038, unit="m",
                   why="height of the standing block B (<= platform thickness so that A does not hit it while still on the platform)"),
        "m_ratio": Axis(0.35, 1.60, scale="log", why="mass ratio B/A, decides whether B is pushed away or toppled"),
        "e_pair": Axis(0.21, 0.52, why="ball-ball restitution (in-situ range)"),
    },
)
def m066(p, w: World):
    rA, h = 0.038, 0.040
    aA = A_ROLL["steel"]
    vA = _v_start(p["run"], p["t_app"], aA)
    x_e = 0.0
    _plat(w, "plat", x_e - 0.36, x_e, h, y_half=0.11)
    w.ball("A", x_e - p["run"] - rA, 0.0, r=rA, mat="steel", e=p["e_pair"],
           v=(vA, 0, 0), z=w.table_top_z + h + rA, tint=0)
    hb = min(p["hb"], h - 0.002)
    w.box("B", x_e + p["x_off"] + 0.02, 0.0, size=(0.040, 0.050, hb),
          mat="wood", e=p["e_pair"], rho=700.0 * p["m_ratio"], tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M066")
def _m066(tr, events):
    """Criterion: whether A is still in the air at the moment of contact, not where objects end up."""
    ev = _ev(events, "A", "B")
    if ev is None:
        return "miss"
    P = _P(tr)
    kA = _k(tr, "A")
    z_rest = float(tr["table_top_z"]) + float(tr["char_size"][kA]) / 2
    f = max(0, min(len(P) - 1, ev["frames"][0]))
    return "midair" if (P[f, kA, 2] - z_rest) > 0.004 else "after_landing"


@mechanism(
    mid="M067", bodies=2, group="VII platform edges and short losses of support",
    description="A along +x and B along +y both head for the corner of a thin platform -> the collision swaps their exit edges",
    observables=["C", "D", "S"],
    outcomes=["swap", "one_swap", "keep", "no_hit"],
    axes={
        "delta": Axis(0.0, 0.070, unit="m", decision=True,
                      why="offset of the two paths from the bisector: 0 = head-on (momenta exchanged, A leaves over the Y edge and B over the X edge), large offsets only graze and each leaves over its own edge; counts how many exit edges the contact changed"),
        "t_app": Axis(0.90, 1.60, unit="s", why="time for both balls to reach the corner (main event, >= 0.9 s)"),
        "run": Axis(0.20, 0.30, unit="m", why="travel of each ball"),
        "m_ratio": Axis(0.55, 1.80, scale="log", why="mass ratio B/A via density, who is deflected more"),
        "e_pair": Axis(0.21, 0.52, why="ball-ball restitution (in-situ range)"),
        "h_plat": Axis(0.016, 0.030, unit="m", why="thickness of the thin platform = drop height (0.27-0.5 D)"),
    },
)
def m067(p, w: World):
    r = 0.030
    a = A_ROLL["rubber"]
    v = _v_start(p["run"], p["t_app"], a)
    cx = cy = 0.13
    mx, my = cx - 0.05, cy - 0.05
    w.step("plat", cx - 0.26, cy - 0.26, size=(0.52, 0.52, p["h_plat"]))
    z = w.table_top_z + p["h_plat"] + r
    w.ball("A", mx - p["run"], my - p["delta"] * 0.5, r=r, mat="rubber",
           e=p["e_pair"], v=(v, 0, 0), z=z, tint=0)
    w.ball("B", mx + p["delta"] * 0.5, my - p["run"], r=r, mat="rubber",
           e=p["e_pair"], v=(0, v, 0), rho=1500.0 * p["m_ratio"], z=z, tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M067")
def _m067(tr, events):
    """Exit edges are read from the velocity direction at the start of the fall; A's own edge is X (it comes along +x), B's
        is Y; counts how many changed.
    """
    if _ev(events, "A", "B") is None:
        return "no_hit"
    ea, eb = _exit_edge(tr, "A"), _exit_edge(tr, "B")
    if ea == "none" and eb == "none":
        return "keep"
    n = int(ea in ("y", "corner")) + int(eb in ("x", "corner"))
    return {0: "keep", 1: "one_swap", 2: "swap"}[n]


@mechanism(
    mid="M068", bodies=2, group="VII platform edges and short losses of support",
    description="A hits B, which rests near a corner -> B leaves over the X edge, the corner point, the Y edge, or does not leave at all",
    observables=["C", "D", "S"],
    outcomes=["edge_x", "corner", "edge_y", "stay", "no_hit"],
    axes={
        "delta": Axis(0.0, 0.058, unit="m", decision=True,
                      why="collision offset of B from A's path: 0 = central, B leaves over the X edge; larger offsets sweep B's exit through the corner to the Y edge; near 2R almost no momentum, B stays on the platform (four monotonic outcomes)"),
        "t_app": Axis(0.90, 1.60, unit="s", why="time for A to reach B (main event, >= 0.9 s)"),
        "run": Axis(0.22, 0.32, unit="m", why="net travel of A to the target"),
        "corner_d": Axis(0.06, 0.16, unit="m",
                         why="distance of B from the corner (how far it has to run to cross the edge)"),
        "m_ratio": Axis(0.50, 2.00, scale="log", why="mass ratio B/A via density (whether B gets enough momentum to reach the edge)"),
        "e_pair": Axis(0.21, 0.52, why="ball-ball restitution (in-situ range)"),
        "h_plat": Axis(0.016, 0.030, unit="m", why="thickness of the thin platform = drop height (0.27-0.5 D)"),
    },
)
def m068(p, w: World):
    r = 0.030
    aA, aB = A_ROLL["steel"], A_ROLL["rubber"]
    vA = _v_start(p["run"], p["t_app"], aA)
    cx, cy = 0.20, 0.11
    d = p["corner_d"] / math.sqrt(2.0)
    xB, yB = cx - d, cy - d
    w.step("plat", cx - 0.29, 0.0, size=(0.58, 2 * cy, p["h_plat"]))
    z = w.table_top_z + p["h_plat"] + r
    w.ball("A", xB - 2 * r - p["run"], yB - p["delta"], r=r, mat="steel",
           e=p["e_pair"], v=(vA, 0, 0), z=z, tint=0)
    w.ball("B", xB, yB, r=r, mat="rubber", e=p["e_pair"],
           rho=1500.0 * p["m_ratio"], z=z, tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M068")
def _m068(tr, events):
    if _ev(events, "A", "B") is None:
        return "no_hit"
    e = _exit_edge(tr, "B")
    return {"x": "edge_x", "corner": "corner", "y": "edge_y", "none": "stay"}[e]


@mechanism(
    mid="M069", bodies=2, group="VII platform edges and short losses of support",
    description="A drops a short distance from an upper thin platform onto a small lower platform and knocks B away -> afterwards only B goes over the edge, or both A and B",
    observables=["S", "T", "O"],
    outcomes=["none", "B_only", "both"],
    axes={
        "plat_w": Axis(0.05, 0.24, unit="m", decision=True,
                       why="width of the small lower platform from the collision point to its far edge: narrow -> A and B both leave, medium -> only B (most of the momentum) leaves, wide -> both stay; naturally monotonic"),
        "t_app": Axis(0.85, 1.40, unit="s", why="time for A to reach the edge of the upper level (plus the free fall = main event)"),
        "run": Axis(0.20, 0.26, unit="m",
                    why="travel of A on the upper level"),
        "m_ratio": Axis(0.45, 1.60, scale="log",
                        why="mass ratio B/A: < 1 lets A continue after the collision (two bodies can leave), > 1 stops A"),
        "e_pair": Axis(0.21, 0.52, why="restitution (speed A keeps after the collision)"),
        "h_lo": Axis(0.016, 0.030, unit="m", why="thickness of the small lower platform = final drop (0.27-0.5 D)"),
        "drop": Axis(0.008, 0.026, unit="m", why="drop from the upper to the lower platform (<= 0.43 D)"),
    },
)
def m069(p, w: World):
    r = 0.030
    aA = A_ROLL["steel"]
    vA = _v_start(p["run"], p["t_app"], aA)
    v_e = _v_hit(p["run"], p["t_app"], aA)
    x_ledge = -0.10
    tau = math.sqrt(2 * p["drop"] / G)
    xB = x_ledge + v_e * tau + 2 * r + 0.02
    x_e = xB + p["plat_w"]
    _plat(w, "plat_lo", x_ledge, x_e, p["h_lo"])
    _plat(w, "plat_hi", x_ledge - 0.32, x_ledge, p["h_lo"] + p["drop"])
    w.ball("A", x_ledge - p["run"] - r, 0.0, r=r, mat="steel", e=p["e_pair"],
           v=(vA, 0, 0), z=w.table_top_z + p["h_lo"] + p["drop"] + r, tint=0)
    w.ball("B", xB, 0.0, r=r, mat="rubber", e=p["e_pair"],
           rho=1500.0 * p["m_ratio"], z=w.table_top_z + p["h_lo"] + r, tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M069")
def _m069(tr, events):
    fa = _drop(tr, "A") > (0.010 + 0.026)
    fb = _drop(tr, "B") > 0.010
    if fa and fb:
        return "both"
    return "B_only" if fb else "none"


@mechanism(
    mid="M070", bodies=2, group="VII platform edges and short losses of support",
    description="A grazes a long bar B near the edge of a thin platform -> B first turns on the spot, then its center of mass slowly crosses the edge and it falls",
    observables=["D", "S", "T"],
    outcomes=["push_off", "spin_off", "spin_stay", "no_effect"],
    axes={
        "delta": Axis(0.0, 0.075, unit="m", decision=True,
                      why="offset of A's impact point from the centre of mass of the long bar B: 0 = pure push off the edge, larger offsets give more rotation and less translation (\"rotate, then fall\"), very large offsets only rotate it and the centre never crosses the edge"),
        "aspect": Axis(2.0, 5.0, unit="L/W",
                       why="aspect ratio of B (slender bars rotate faster for the same offset)"),
        "t_app": Axis(0.90, 1.60, unit="s", why="time for A to reach B (main event, >= 0.9 s)"),
        "run": Axis(0.22, 0.32, unit="m", why="net travel of A to the target"),
        "edge_gap": Axis(0.010, 0.070, unit="m", why="distance from B's near face to the platform edge (time scale of the delayed fall)"),
        "m_ratio": Axis(0.40, 1.80, scale="log", why="mass ratio B/A via density (split of the impulse into translation and rotation)"),
        "e_pair": Axis(0.21, 0.52, why="ball-ball restitution (in-situ range)"),
    },
)
def m070(p, w: World):
    r, h = 0.030, 0.024
    aA = A_ROLL["steel"]
    vA = _v_start(p["run"], p["t_app"], aA)
    bw = 0.030
    bl = min(0.16, bw * p["aspect"])
    x_e = 0.24
    xB = x_e - p["edge_gap"] - bw / 2
    _plat(w, "plat", xB - p["run"] - 2 * r - 0.06, x_e, h, y_half=0.12)
    z_top = w.table_top_z + h
    w.ball("A", xB - bw / 2 - r - p["run"], p["delta"], r=r, mat="steel",
           e=p["e_pair"], v=(vA, 0, 0), z=z_top + r, tint=0)
    w.box("B", xB, 0.0, size=(bw, bl, 0.026), mat="wood", e=p["e_pair"],
          rho=700.0 * p["m_ratio"], z=z_top + 0.013, tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M070")
def _m070(tr, events):
    """Reads rotation and edge crossing together to tell "rotates first" from "pushed straight off"."""
    if _ev(events, "A", "B") is None:
        return "no_effect"
    fell = _drop(tr, "B") > 0.008
    spun = _yaw_change(tr, "B") > 12.0
    if fell:
        return "spin_off" if spun else "push_off"
    return "spin_stay" if spun else "no_effect"


#
RAMP_D_SIGN = +1


def _ramp(w: World, name: str, x_c: float, y: float, *, run: float, drop: float,
          dir_x: int, width: float = 0.20, mat: str = "wood", mu=None):
    """Build a straight ramp; dir_x=+1 descends along +x. Returns (angle rad, surface height function z_top(x)); surface
        heights always come from `w.ramp_z()`.
    """
    w.ramp(name, x_c, y, run=run, drop=drop, width=width, d=RAMP_D_SIGN * dir_x,
           mat=mat, mu=mu)
    ang = math.atan2(drop, run)

    def z_top(x: float) -> float:
        return w.ramp_z(cx=x_c, run=run, drop=drop, d=RAMP_D_SIGN * dir_x, at_x=x)
    return ang, z_top


def _slide_v0(d: float, t: float, a_net: float) -> float:
    """Initial speed needed to cover d in t seconds at net acceleration a_net (downhill minus rolling resistance); 0 if
        gravity alone is fast enough (the slope axes are bounded so that the main event stays within 0.8-3.2 s).
    """
    return max(0.0, (d - 0.5 * a_net * t * t) / t)


def _net_a(ang: float, mu_r: float) -> float:
    return max(0.02, G * math.sin(ang) / 1.4 - mu_r * G)


@mechanism(
    mid="M071", bodies=3, group="VIII moving stops, removed supports and passive release",
    description="A slides down a slope and knocks away the stop block B -> C, which B held back, starts to roll down",
    observables=["C", "T", "O"],
    outcomes=["released", "blocked"],
    axes={
        "mB_ratio": Axis(0.15, 5.00, scale="log", decision=True,
                         why="mass ratio of the stop block B to the striking ball A: light B is pushed away and C loses its stop and rolls down; heavy B moves only millimetres and C's downhill push stays below B's static friction (flip near m_B ~ m_C tan(theta))"),
        "slope_drop": Axis(0.019, 0.045, unit="m",
                           why="drop over the 0.70 m ramp (1.6-3.7 deg; above the rolling-resistance angle, net acceleration <= 0.40 m/s^2)"),
        "runA": Axis(0.30, 0.45, unit="m",
                     why="travel of A to B on the ramp (0.30-0.45 m, with t_app locks the impact at 1.0-1.8 s)"),
        "t_app": Axis(1.00, 1.80, unit="s",
                      why="time at which A hits B (main event; speed solved by _slide_v0, 0 if gravity suffices)"),
        "mu_B": Axis(0.22, 0.45, why="friction between B and the ramp (how far B slides and whether it holds C)"),
        "e_pair": Axis(0.21, 0.52, why="restitution (in-situ range)"),
        "hB": Axis(0.038, 0.052, unit="m",
                   why="height of the stop block (above C's centre, but low enough that A does not roll over it)"),
    },
)
def m071(p, w: World):
    """B sits exactly on the ramp surface (with pitch, no initial gap) so that the C-B contact exists from the start and the
        main event is A hitting B; A gets a real run-up.
    """
    rA, rC = 0.026, 0.028
    RUN = 0.70
    ang, z_top = _ramp(w, "slope", -0.15, 0.0, run=RUN, drop=p["slope_drop"],
                       dir_x=+1, width=0.24)
    a_net = _net_a(ang, 0.006)
    xB = 0.02
    xA = xB - 0.015 - rA - p["runA"]
    cs, sn = math.cos(ang), math.sin(ang)
    zB = z_top(xB) + (p["hB"] / 2) / cs
    xC = xB - 0.015 - rC
    for _ in range(3):
        zC = z_top(xC) + rC / cs
        xC = xB - 0.015 * cs - ((rC - 4e-4) - (zC - zB - 0.015 * sn) * sn) / cs
    mA = 7850.0 * (4 / 3) * math.pi * rA ** 3
    w.ball("A", xA, 0.070, r=rA, mat="steel", e=p["e_pair"],
           v=(_slide_v0(p["runA"], p["t_app"], a_net), 0, 0),
           z=z_top(xA) + rA / math.cos(ang), tint=0)
    w.box("B", xB, 0.020, size=(0.030, 0.140, p["hB"]), mat="wood", e=p["e_pair"],
          rho=mA * p["mB_ratio"] / (0.030 * 0.140 * p["hB"]), mu=p["mu_B"],
          pitch_deg=math.degrees(ang),
          z=z_top(xB) + (p["hB"] / 2) / math.cos(ang), tint=1)
    w.ball("C", xC, 0.0, r=rC, mat="steel", e=p["e_pair"], v=(0.02, 0, 0),
           z=z_top(xC) + rC / math.cos(ang), tint=2)
    w.motion_axis_deg = 0.0
    return w


@classifier("M071")
def _m071(tr, events):
    """Reads whether the impact made C start rolling (C follows B a few millimetres when B is nudged, so the threshold is
        40 mm; a released C rolls about 100 mm or more).
    """
    if _ev(events, "A", "B") is None:
        return "blocked"
    return "released" if _disp(tr, "C") > 0.040 else "blocked"


@mechanism(
    mid="M072", bodies=3, group="VIII moving stops, removed supports and passive release",
    description="A knocks the plug plate B covering a hole sideways -> C, which rested on B, drops a short distance through the hole onto the table",
    observables=["S", "T", "C"],
    outcomes=["through", "held"],
    axes={
        "mu_B": Axis(0.05, 0.45, decision=True,
                     why="friction of the cover plate B on the two steps: B carries C, so its deceleration is mu_eff g (m_B + m_C)/m_B; high friction slides it only millimetres (C stays), low friction slides it past the critical point and C drops into the hole"),
        "t_app": Axis(0.90, 1.50, unit="s", why="time at which A hits B (main event, >= 0.9 s)"),
        "run": Axis(0.24, 0.32, unit="m", why="net travel of A to the target"),
        "gap": Axis(0.066, 0.085, unit="m",
                    why="hole width (larger than C's 0.058 side, not so wide that A falls in)"),
        "h_step": Axis(0.014, 0.020, unit="m",
                       why="height of the two steps (plus the plate thickness = C's drop, 0.48-0.59 D)"),
        "e_pair": Axis(0.21, 0.52, why="ball-ball restitution (in-situ range)"),
    },
)
def m072(p, w: World):
    h, tB, cw = p["h_step"], 0.014, 0.058
    g = p["gap"]
    w.step("stepF", 0.0, -(g / 2 + 0.075), size=(0.40, 0.15, h))
    w.step("stepB", 0.0, +(g / 2 + 0.075), size=(0.40, 0.15, h))
    over = 0.006
    xB = -(0.075 / 2 - over)
    w.box("B", xB, 0.0, size=(0.075, 0.22, tB), mat="wood", e=p["e_pair"],
          rho=900.0, mu=p["mu_B"], z=w.table_top_z + h + tB / 2, tint=1)
    w.box("C", 0.0, 0.0, size=(cw, cw, cw), mat="wood", e=p["e_pair"], rho=300.0,
          z=w.table_top_z + h + tB + cw / 2, tint=2)
    rA = 0.012
    vA = _v_start(p["run"], p["t_app"], A_ROLL["steel"])
    w.cylinder("A", xB + 0.075 / 2 + rA + p["run"], 0.0, r=rA, h=0.040,
               mat="steel", e=p["e_pair"], v=(-vA, 0, 0), lying=True, tint=0)
    w.motion_axis_deg = 0.0
    return w


@classifier("M072")
def _m072(tr, events):
    if _ev(events, "A", "B") is None:
        return "held"
    return "through" if _drop(tr, "C") > 0.010 else "held"


@mechanism(
    mid="M073", bodies=3, group="VIII moving stops, removed supports and passive release",
    description="A knocks away the roller B under the overhanging side of C -> C loses its side support and tips over the step edge onto the table",
    observables=["S", "T", "D"],
    outcomes=["fall", "stay", "no_release"],
    axes={
        "ov": Axis(-0.020, 0.026, unit="m", decision=True,
                   why="how far C's centre of mass lies beyond the static step edge: < 0 stays when B is removed, > 0 topples at once (flip exactly at 0)"),
        "t_app": Axis(0.90, 1.50, unit="s", why="time at which A hits the roller B (main event, >= 0.9 s)"),
        "run": Axis(0.24, 0.32, unit="m", why="net travel of A to the target"),
        "rB": Axis(0.022, 0.030, unit="m",
                   why="roller radius (half the step height and C's drop: 0.67-0.91 D; the step stays above A's top)"),
        "mB_ratio": Axis(0.30, 2.00, scale="log", why="mass ratio of roller B to A (rolls away without flying off)"),
        "e_pair": Axis(0.21, 0.52, why="ball-ball restitution (in-situ range)"),
    },
)
def m073(p, w: World):
    rA, rB, cw = 0.020, p["rB"], 0.066
    h = 2 * rB
    y_e = 0.05
    w.step("ledge", 0.0, y_e - 0.13, size=(0.30, 0.26, h))
    w.box("C", 0.0, y_e - cw / 2 + p["ov"], size=(cw, cw, cw), mat="wood",
          e=p["e_pair"], rho=400.0, z=w.table_top_z + h + cw / 2, tint=2)
    mA = 7850.0 * (4 / 3) * math.pi * rA ** 3
    w.cylinder("B", 0.0, y_e + 0.030, r=rB, h=0.10, mat="wood", e=p["e_pair"],
               lying=True, rho=mA * p["mB_ratio"] / (math.pi * rB ** 2 * 0.10), tint=1)
    vA = _v_start(p["run"], p["t_app"], A_ROLL["steel"])
    w.ball("A", -(rB + rA + p["run"]), y_e + 0.030, r=rA, mat="steel",
           e=p["e_pair"], v=(vA, 0, 0), tint=0)
    w.motion_axis_deg = 0.0
    return w


@classifier("M073")
def _m073(tr, events):
    if _ev(events, "A", "B") is None or _disp(tr, "B") < 0.030:
        return "no_release"
    return "fall" if _drop(tr, "C") > 0.010 else "stay"


@mechanism(
    mid="M074", bodies=4, group="VIII moving stops, removed supports and passive release",
    description="A knocks away the central divider B sideways -> C and D on the two inward-sloping ramps slide down at the same time and meet in the middle",
    observables=["C", "T", "O"],
    outcomes=["meet", "stall"],
    axes={
        "slope_drop": Axis(0.004, 0.032, unit="m", decision=True,
                           why="drop of the two inward slopes over 0.20 m (0.6-4.6 deg): below the rolling-resistance angle nothing starts, slightly above the balls stop on the flat, steeper they meet; monotonic"),
        "t_app": Axis(0.90, 1.50, unit="s", why="time at which A hits the divider (main event, >= 0.9 s)"),
        "run": Axis(0.24, 0.30, unit="m",
                    why="net travel of A along y (start within the table half width)"),
        "mB_ratio": Axis(0.10, 0.35, scale="log",
                         why="mass ratio of the divider B to A (light enough to be pushed away against the friction of C and D)"),
        "e_pair": Axis(0.21, 0.52, why="ball-ball restitution (in-situ range)"),
        "mCD_ratio": Axis(0.70, 1.40, scale="log", why="mass ratio of C and D via density (where they meet, who starts first)"),
    },
)
def m074(p, w: World):
    r, sw = 0.030, 0.20
    angL, zL = _ramp(w, "slopeL", -0.205, 0.0, run=0.20, drop=p["slope_drop"],
                     dir_x=+1, width=0.16)
    angR, zR = _ramp(w, "slopeR", +0.205, 0.0, run=0.20, drop=p["slope_drop"],
                     dir_x=-1, width=0.16)
    xC, xD = -(sw / 2 + r), +(sw / 2 + r)
    mA = 7850.0 * (4 / 3) * math.pi * 0.026 ** 3
    w.box("B", 0.0, 0.0, size=(sw, 0.016, 0.050), mat="wood", e=p["e_pair"],
          rho=mA * p["mB_ratio"] / (sw * 0.016 * 0.050), tint=1)
    w.ball("C", xC, 0.0, r=r, mat="nylon", e=p["e_pair"],
           z=zL(xC) + r / math.cos(angL), tint=2)
    w.ball("D", xD, 0.0, r=r, mat="nylon", e=p["e_pair"],
           rho=1150.0 * p["mCD_ratio"], z=zR(xD) + r / math.cos(angR), tint=3)
    vA = _v_start(p["run"], p["t_app"], A_ROLL["steel"])
    w.ball("A", 0.0, -(0.008 + 0.026 + p["run"]), r=0.026, mat="steel",
           e=p["e_pair"], v=(0, vA, 0), tint=0)
    w.motion_axis_deg = 90.0
    return w


@classifier("M074")
def _m074(tr, events):
    """Whether C and D really meet, after the divider has been knocked away."""
    ab = _ev(events, "A", "B")
    cd = _ev(events, "C", "D")
    if ab is None or cd is None:
        return "stall"
    return "meet" if cd["t0"] > ab["t0"] else "stall"


@mechanism(
    mid="M075", bodies=4, group="VIII moving stops, removed supports and passive release",
    description="A knocks away the stop block B on a ramp -> C is released down the ramp; does it cut into the path of D crossing independently",
    observables=["T", "C", "O"],
    outcomes=["hit", "miss"],
    axes={
        "d_lead": Axis(0.0, 0.60, unit="s", decision=True,
                       why="how many seconds earlier than C D passes the crossing point: 0 = exact interception, larger leads let D pass (one-sided to avoid a miss-hit-miss sandwich)"),
        "slope_drop": Axis(0.030, 0.052, unit="m",
                           why="drop over the 0.44 m ramp (3.9-6.7 deg; C must reach the crossing within about 2 s while D is still moving)"),
        "runA": Axis(0.22, 0.26, unit="m",
                     why="travel of A to B on the ramp (locks A's impact at 0.83-1.23 s)"),
        "runD": Axis(0.20, 0.26, unit="m",
                     why="crossing travel of D (D's speed solved from it and the meeting time)"),
        "mB_ratio": Axis(0.15, 0.60, scale="log", why="mass ratio of the stop to A (<= 0.6, otherwise C is never released)"),
        "e_pair": Axis(0.21, 0.52, why="ball-ball restitution (in-situ range)"),
    },
)
def m075(p, w: World):
    w.table_mu_r = 0.030
    rA, rC, rD = 0.026, 0.028, 0.028
    ang, z_top = _ramp(w, "slope", -0.17, 0.0, run=0.44, drop=p["slope_drop"],
                       dir_x=+1, width=0.24)
    a_net = _net_a(ang, 0.006)
    xB = -0.08
    xC = xB - 0.015 - rC
    xA = xB - 0.015 - rA - p["runA"]
    mA = 7850.0 * (4 / 3) * math.pi * rA ** 3
    w.ball("A", xA, 0.062, r=rA, mat="steel", e=p["e_pair"],
           v=(_slide_v0(p["runA"], 1.0, a_net), 0, 0),
           z=z_top(xA) + rA / math.cos(ang), tint=0)
    w.box("B", xB, 0.020, size=(0.030, 0.140, 0.044), mat="wood", e=p["e_pair"],
          rho=mA * p["mB_ratio"] / (0.030 * 0.140 * 0.044),
          z=z_top(xB) + 0.022 + 0.002, tint=1)
    w.ball("C", xC, 0.0, r=rC, mat="steel", e=p["e_pair"],
           z=z_top(xC) + rC / math.cos(ang), tint=2)
    x_foot = 0.05
    x_cross = x_foot + 0.06
    t_rel = 0.95
    d_slope = max(0.02, x_foot - xC)
    t1 = math.sqrt(2 * d_slope / a_net)
    v_exit = a_net * t1
    t_cross = t_rel + t1 + (x_cross - x_foot) / max(0.10, v_exit)
    tD = min(2.6, max(0.70, t_cross - p["d_lead"]))
    vD = _v_start(p["runD"], tD, A_ROLL["steel"])
    w.ball("D", x_cross, p["runD"] + rC + rD, r=rD, mat="steel", e=p["e_pair"],
           v=(0, -vD, 0), tint=3)
    w.motion_axis_deg = 0.0
    return w


@classifier("M075")
def _m075(tr, events):
    cd = _ev(events, "C", "D")
    ab = _ev(events, "A", "B")
    if ab is None or cd is None:
        return "miss"
    return "hit" if cd["t0"] > ab["t0"] else "miss"


@mechanism(
    mid="M076", bodies=3, group="VIII moving stops, removed supports and passive release",
    description="A knocks away the roller B under the upright block C -> half of C's base loses support, its center of mass crosses the edge and it topples",
    observables=["S", "T", "D"],
    outcomes=["topple", "stand", "no_release"],
    axes={
        "sup_frac": Axis(0.18, 0.82, unit="1", decision=True,
                         why="fraction of C's base resting on the static step: after the roller is removed C stands if its centre projects onto the remaining support and topples otherwise (flip exactly at 0.5)"),
        "aspect": Axis(1.6, 3.0, unit="H/W",
                       why="aspect ratio of C (taller blocks fall faster and more completely)"),
        "t_app": Axis(0.90, 1.50, unit="s", why="time at which A hits the roller (main event, >= 0.9 s)"),
        "run": Axis(0.24, 0.32, unit="m", why="net travel of A to the target"),
        "mB_ratio": Axis(0.30, 2.00, scale="log", why="mass ratio of roller to A (rolls away without flying off)"),
        "e_pair": Axis(0.21, 0.52, why="ball-ball restitution (in-situ range)"),
    },
)
def m076(p, w: World):
    rA, rB = 0.026, 0.024
    h = 2 * rB
    cw = 0.048
    ch = min(0.100, cw * p["aspect"])
    x_e = 0.0
    w.step("ledge", x_e - 0.16, 0.0, size=(0.32, 0.22, h))
    xC = x_e - cw * (p["sup_frac"] - 0.5)
    w.box("C", xC, 0.0, size=(cw, cw, ch), mat="wood", e=p["e_pair"], rho=500.0,
          z=w.table_top_z + h + ch / 2, tint=2)
    mA = 7850.0 * (4 / 3) * math.pi * rA ** 3
    w.cylinder("B", x_e + 0.030, 0.0, r=rB, h=0.10, mat="wood", e=p["e_pair"],
               lying=True, rho=mA * p["mB_ratio"] / (math.pi * rB ** 2 * 0.10), tint=1)
    vA = _v_start(p["run"], p["t_app"], A_ROLL["steel"])
    w.ball("A", x_e + 0.030 - rB - rA - p["run"], -0.075, r=rA, mat="steel",
           e=p["e_pair"], v=(vA, 0, 0), tint=0)
    w.motion_axis_deg = 0.0
    return w


@classifier("M076")
def _m076(tr, events):
    """Toppled = the standing block's centre of mass dropped clearly (standing ch/2, lying cw/2), not any displacement."""
    if _ev(events, "A", "B") is None or _disp(tr, "B") < 0.030:
        return "no_release"
    return "topple" if _drop(tr, "C") > 0.008 else "stand"


@mechanism(
    mid="M077", bodies=2, group="VIII moving stops, removed supports and passive release",
    description="the stop block B slides down a slight slope by gravity / does not move at all -> A sliding down afterwards follows freely / is stopped by B in place",
    observables=["S", "T", "O"],
    outcomes=["released", "blocked"],
    axes={
        "mu_B": Axis(0.020, 0.160, decision=True,
                     why="friction of B on the ramp: mu < tan(theta) slides B down to the rough band before A arrives (A finds the place empty), mu > tan(theta) keeps B in place and A is stopped by it; monotonic"),
        "slope_drop": Axis(0.0138, 0.0345, unit="m",
                           why="drop over the 0.46 m ramp (tan(theta) 0.030-0.075, a slight slope enclosing the flip of mu_B)"),
        "gap": Axis(0.17, 0.26, unit="m",
                    why="net travel of A to B on the ramp (a real run-up: 0.85-1.86 s by gravity alone)"),
        "t_app": Axis(1.00, 1.90, unit="s",
                      why="time at which A reaches B's original place (main event: B still there -> hit; B gone -> A catches it at the rough band about 0.2 s later)"),
        "mB_ratio": Axis(0.40, 2.50, scale="log",
                         why="mass ratio B/A via density (B pushed away or A stopped)"),
        "e_pair": Axis(0.21, 0.52, why="restitution (in-situ range)"),
    },
)
def m077(p, w: World):
    """B slides away by itself only when mu_B < tan(theta), starting at t=0; A gets a real run-up so that the main event
        (A reaching B's place) falls into 0.8-3.2 s.
    """
    rA = 0.026
    RUN, X_C = 0.46, -0.13
    ang, z_top = _ramp(w, "slope", X_C, 0.0, mu=0.010, run=RUN, drop=p["slope_drop"],
                       dir_x=+1, width=0.22)
    a_net = _net_a(ang, 0.006)
    bw, bl, bh = 0.045, 0.10, 0.050
    xB = 0.02
    xA = xB - bw / 2 - rA - p["gap"]
    mA = 7850.0 * (4 / 3) * math.pi * rA ** 3
    w.ball("A", xA, 0.0, r=rA, mat="steel", e=p["e_pair"],
           v=(_slide_v0(p["gap"], p["t_app"], a_net), 0, 0),
           z=z_top(xA) + rA / math.cos(ang), tint=0)
    w.box("B", xB, 0.0, size=(bw, bl, bh), mat="wood", e=p["e_pair"],
          rho=mA * p["mB_ratio"] / (bw * bl * bh), mu=p["mu_B"],
          pitch_deg=math.degrees(ang),
          z=z_top(xB) + (bh / 2) / math.cos(ang), tint=1)
    w.patch("brake", 0.20, 0.0, size_xy=(0.14, 0.18), mu=0.75)
    w.motion_axis_deg = 0.0
    return w


@classifier("M077")
def _m077(tr, events):
    """Reads whether B moved by itself before A arrived (both branches end with A and B together; only B's motion in the
        first 0.6 s separates them).
    """
    P, k, fps = _P(tr), _k(tr, "B"), float(tr["fps"])
    f = min(len(P) - 1, int(round(0.60 * fps)))
    early = float(np.linalg.norm(P[f, k, :2] - P[0, k, :2]))
    return "released" if early > 0.020 else "blocked"


@mechanism(
    mid="M078", bodies=3, group="VIII moving stops, removed supports and passive release",
    description="A hits the stop block B: B clears the downhill exit of C and at the same time moves into A's onward path",
    observables=["C", "O", "T"],
    outcomes=["release_and_block", "release_only", "none"],
    axes={
        "delta": Axis(0.0, 0.055, unit="m", decision=True,
                      why="offset of A on B: 0 = head-on, B is pushed along +y, clears C's exit but blocks A's way; larger offsets push B sideways (clears the exit and A's path); very large offsets only graze and C stays blocked"),
        "t_app": Axis(0.90, 1.50, unit="s", why="time at which A hits B (main event, >= 0.9 s)"),
        "run": Axis(0.22, 0.28, unit="m",
                    why="net travel of A along y"),
        "slope_drop": Axis(0.018, 0.038, unit="m", why="drop of C's ramp (0.28 m, 3.7-7.7 deg; how fast C leaves once released)"),
        "mB_ratio": Axis(0.20, 0.80, scale="log", why="mass ratio B/A (movable, not knocked out of the picture)"),
        "e_pair": Axis(0.21, 0.52, why="ball-ball restitution (in-situ range)"),
    },
)
def m078(p, w: World):
    rA, rC = 0.026, 0.028
    ang, z_top = _ramp(w, "chute", -0.16, 0.0, run=0.28, drop=p["slope_drop"],
                       dir_x=+1, width=0.16)
    x_f = -0.02
    xB = x_f + 0.045
    xC = -0.22
    mA = 7850.0 * (4 / 3) * math.pi * rA ** 3
    w.box("B", xB, 0.0, size=(0.060, 0.060, 0.052), mat="wood", e=p["e_pair"],
          rho=mA * p["mB_ratio"] / (0.060 ** 2 * 0.052), tint=1)
    w.ball("C", xC, 0.0, r=rC, mat="steel", e=p["e_pair"],
           z=z_top(xC) + rC / math.cos(ang), tint=2)
    vA = _v_start(p["run"], p["t_app"], A_ROLL["steel"])
    w.ball("A", xB + p["delta"], -(0.030 + rA + p["run"]), r=rA, mat="steel",
           e=p["e_pair"], v=(0, vA, 0), tint=0)
    w.motion_axis_deg = 90.0
    return w


@classifier("M078")
def _m078(tr, events):
    """Counts two things: whether C gets out (B cleared the exit) and whether A is stopped by the same B again."""
    ab = [e for e in events if set(e["pair"]) == {"A", "B"}]
    if not ab:
        return "none"
    released = _disp(tr, "C") > 0.050
    if not released:
        return "none"
    return "release_and_block" if len(ab) >= 2 else "release_only"


@mechanism(
    mid="M079", bodies=3, group="VIII moving stops, removed supports and passive release",
    description="the roller B rolls out from under the bridge plate C -> the free end of C drops a short distance and hits / misses D next to it",
    observables=["S", "T", "C"],
    outcomes=["hit", "miss", "no_release"],
    axes={
        "d_D": Axis(-0.020, 0.028, unit="m", decision=True,
                    why="horizontal position of D's centre relative to the free end of the bridge plate (positive = beyond the plate): negative values are always hit by the falling plate, beyond rD the plate end lands on the table and D stays still (the plate end retreats towards the pivot while falling)"),
        "rB": Axis(0.024, 0.036, unit="m",
                   why="roller radius = plate height (D's radius rB - 0.012, so the plate end drops a fixed 24 mm)"),
        "t_rel": Axis(0.85, 1.00, unit="s",
                      why="time at which the roller passes the plate end and the plate loses support (speed solved with rolling resistance plus the plate friction; main event at 0.93-1.08 s)"),
        "mC_ratio": Axis(0.25, 0.60,
                         why="mass ratio of plate to roller (also the normal load on the roller; keeps >= 0.06 m/s at the plate end)"),
        "yD": Axis(0.066, 0.084, unit="m",
                   why="lateral position of D (within the plate width, outside the roller length so that the roller does not hit D first)"),
        "e_pair": Axis(0.21, 0.52, why="restitution (in-situ range)"),
    },
)
def m079(p, w: World):
    """The roller must slip under the pinned plate to roll out, so the driving force must exceed the friction; it is given an
        initial speed solved with the extra deceleration, and D sits under the plate's end, not beyond it.
    """
    rB = p["rB"]
    rD = rB - 0.012
    plank = (0.54, 0.20, 0.010)
    x_tip, x_post = -plank[0] / 2, 0.22
    xB0 = -0.02
    top_B = w.table_top_z + 2 * rB
    for sy in (-0.06, +0.06):
        w.post(f"pivot{'m' if sy < 0 else 'p'}", x_post, sy, r=0.014,
               h=top_B - w.table_top_z)
    mB = 2500.0 * math.pi * rB ** 2 * 0.09
    mC = p["mC_ratio"] * mB
    #
    a_d = 0.2364 + 0.2890 * p["mC_ratio"]
    d_clear = xB0 - x_tip
    w.cylinder("B", xB0, 0.0, r=rB, h=0.09, mat="glass", e=p["e_pair"], lying=True,
               mu=0.02, v=(-_v_start(d_clear, p["t_rel"], a_d), 0, 0), tint=1)
    w.box("C", 0.0, 0.0, size=plank, mat="wood", e=p["e_pair"],
          rho=mC / (plank[0] * plank[1] * plank[2]), mu=0.02,
          z=top_B + plank[2] / 2, tint=2)
    w.ball("D", x_tip - p["d_D"], p["yD"], r=rD, mat="steel", e=p["e_pair"], tint=3)
    w.motion_axis_deg = 0.0
    return w


@classifier("M079")
def _m079(tr, events):
    if _disp(tr, "B") < 0.030:
        return "no_release"
    return "hit" if _ev(events, "C", "D") is not None else "miss"


@mechanism(
    mid="M080", bodies=3, group="VIII moving stops, removed supports and passive release",
    description="A knocks the free bridge plate B lying over a gap sideways -> C arriving afterwards crosses the bridge, or falls into the gap",
    observables=["D", "S", "T"],
    outcomes=["pass", "fall", "no_shift"],
    axes={
        "mA_ratio": Axis(0.8166, 7.94055, scale="log", decision=True,
                         why="mass ratio of A to the bridge plate B: the lateral shift of the plate grows with m_A / (m_A + m_B) (no_shift vs pass)"),
        "t_app": Axis(0.85, 1.30, unit="s", why="time at which A hits the bridge plate (main event)"),
        "runA": Axis(0.20, 0.25, unit="m",
                     why="net travel of A along y"),
        "t_C": Axis(1.9, 3.0, unit="s",
                    why="time at which C reaches the gap (after the impact, <= 4.5 s)"),
        "bridge_w": Axis(0.055, 0.095, unit="m", why="plate width along y (C's tolerance: a shift beyond half of it leaves C's path unsupported)"),
        "e_pair": Axis(0.21, 0.52, why="ball-ball restitution (in-situ range)"),
    },
)
def m080(p, w: World):
    h, rC = 0.030, 0.028
    gapw = 0.075
    w.step("stepL", -0.16, 0.0, size=(0.26, 0.22, h))
    w.step("stepR", +0.16, 0.0, size=(0.26, 0.22, h))
    tb = 0.010
    mB = 700.0 * 0.13 * p["bridge_w"] * tb
    w.box("B", 0.0, 0.0, size=(0.130, p["bridge_w"], tb), mat="wood", e=p["e_pair"],
          z=w.table_top_z + h + tb / 2, tint=1)
    mA = mB * p["mA_ratio"]
    rA = 0.024
    vA = _v_start(p["runA"], p["t_app"], A_ROLL["steel"])
    w.ball("A", 0.0, -(p["bridge_w"] / 2 + rA + p["runA"]), r=rA, mat="steel",
           e=p["e_pair"], rho=mA / ((4 / 3) * math.pi * rA ** 3),
           v=(0, vA, 0), tint=0)
    runC = 0.22
    vC = _v_start(runC, p["t_C"], A_ROLL["steel"])
    w.ball("C", -(gapw / 2 + rC + runC), 0.0, r=rC, mat="steel", e=p["e_pair"],
           v=(vC, 0, 0), z=w.table_top_z + h + rC, tint=2)
    w.motion_axis_deg = 0.0
    return w


@classifier("M080")
def _m080(tr, events):
    if _ev(events, "A", "B") is None or _disp(tr, "B") < 0.004:
        return "no_shift"
    return "fall" if _drop(tr, "C") > 0.010 else "pass"
