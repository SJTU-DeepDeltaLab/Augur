"""Mechanism group G02a: M021-M030, static-boundary reflections and repeated collisions.

The only group that uses side walls. Wall rules:
1. Wall normals are perpendicular to the main motion axis: balls move mainly along x, so walls only declare
   side="+y"/"-y" (no "+x"/"-x" walls); G1 compares the wall normal with the principal axis of the displacements.
2. Tilted walls are at most 45 deg from y (the normal is clamped by `_wall_between()`); a ball is never sent straight
   back by a wall in front of it.
3. Walls are lossy: the effective ball-wall restitution is about 0.2 (E_WALL = 0.20). For incidence theta from the
   normal: exit angle atan(tan(theta)/e), turn 180 - theta - atan(tan(theta)/e), kept speed sqrt(sin^2 + e^2 cos^2);
   so reflections here are 60-120 deg side turns, and return paths are sized by the range v^2 / (2 mu_r g). The only
   exception is the right-angle corner of M027, an exact corner reflector (v -> -e v).

Wall events are detected from the ball centre's y distance to the wall (window +-(r+6 mm)), so balls always hit walls
obliquely (>= 12 deg y component); otherwise the event would be logged at t=0 and G4 would flag the turn.

Rolling deceleration a = mu_r g depends only on `mat` (steel 0.059 / glass 0.079 / nylon 0.108 / wood 0.137 /
rubber 0.196 m/s^2); masses are set separately with `rho=`. Restitution in [0.21, 0.52], main event (first
object-object contact) within 0.8-3.2 s, last <= 4.5 s, one decision axis, action area <= 0.75 m; classifiers measure
what a contact or reflection changed.

Layouts were checked with a 2D kinematic model (rolling deceleration, lossy wall reflection, normal ball-ball impulses)
over the decision axes and random configurations. The least certain number is E_WALL; if measured differently, change
the constant and rescan the decision axes.
"""

from __future__ import annotations

import math

import numpy as np

from .spec import Axis, classifier, mechanism
from .world import MATERIALS, World

G = 9.81
E_LO, E_HI = 0.21, 0.52
R = 0.030
E_WALL = 0.20
MAX_TILT = 45.0


def _a_roll(mat: str) -> float:
    """Rolling deceleration a = mu_r g (engine: a = k_roll g / 1.4 with k_roll = 1.4 mu_r)."""
    return MATERIALS[mat]["mu_r"] * G


def _v_after(v: float, d: float, a: float) -> float:
    """Remaining speed after rolling distance d (0 if stopped)."""
    return math.sqrt(max(0.0, v * v - 2 * a * d))


def _reach(v: float, a: float) -> float:
    """Range v^2 / (2a); all "reaches or not" decision axes of this group are sized with it."""
    return v * v / (2 * a)


def _u(deg: float) -> tuple[float, float]:
    r = math.radians(deg)
    return math.cos(r), math.sin(r)


def _ang(vx: float, vy: float) -> float:
    return math.degrees(math.atan2(vy, vx))


def _bounce(u, m, e: float = E_WALL):
    """Lossy reflection v' = v - (1+e)(v.m)m. Returns (exit unit direction, kept speed ratio).

        Downstream objects must not be placed by mirror reflection: the tangential part is kept and the normal part
        scaled by e, so for e=0.2 a 45 deg incidence turns only 56 deg (mirror: 90 deg). Kept speed
        sqrt(sin^2 theta + e^2 cos^2 theta): 0.87 at 60 deg, 0.72 at 45 deg, 0.53 at 30 deg, 0.30 at 15 deg.
    """
    d = u[0] * m[0] + u[1] * m[1]
    vx, vy = u[0] - (1 + e) * d * m[0], u[1] - (1 + e) * d * m[1]
    n = math.hypot(vx, vy)
    return (vx / n, vy / n) if n > 1e-9 else u, n


def _wall_between(w: World, name: str, *, hit, in_deg: float, out_deg: float,
                  r: float = R, L: float = 0.16, t: float = 0.020, h: float = 0.060,
                  e_wall: float = E_WALL, mat: str = "wood"):
    """Place a side wall so that a ball arriving along in_deg is turned at hit (ball centre) into out_deg.

        The normal is solved from the lossy reflection law: with m ~ k u_out - u_in, k^2 + k cos(psi)(e - 1) - e = 0
        (psi = turn angle), positive root (k=1 for e=1, a mirror). Wall centre = hit - (r + t/2) m, so the contact point
        is at the middle of the wall face and inside the wall-event window. Normals beyond MAX_TILT (45 deg from y) are
        clamped. Returns (actual exit direction after clamping, kept speed ratio); callers place downstream objects with it.
    """
    ui, uo = _u(in_deg), _u(out_deg)
    cpsi = ui[0] * uo[0] + ui[1] * uo[1]
    bq = (1.0 - e_wall) * cpsi
    k = (bq + math.sqrt(bq * bq + 4.0 * e_wall)) / 2.0
    mx, my = k * uo[0] - ui[0], k * uo[1] - ui[1]
    n = math.hypot(mx, my)
    if n < 1e-9:
        raise ValueError(f"{name}: incoming and outgoing directions coincide, no reflecting wall possible")
    mx, my = mx / n, my / n
    if math.degrees(math.atan2(abs(mx), abs(my))) > MAX_TILT:
        c, s = math.cos(math.radians(MAX_TILT)), math.sin(math.radians(MAX_TILT))
        mx, my = math.copysign(s, mx), math.copysign(c, my)
    side = "-y" if my > 0 else "+y"
    yaw = math.degrees(math.atan2(-mx, my)) if side == "-y" else math.degrees(math.atan2(mx, -my))
    w.wall(name, hit[0] - (r + t / 2) * mx, hit[1] - (r + t / 2) * my,
           size=(L, t, h), side=side, yaw_deg=yaw, mat=mat)
    u2, keep = _bounce(ui, (mx, my), e_wall)
    return _ang(*u2), keep


def _hit_stationary(v: float, b: float, e: float, k: float):
    """A (mass 1, speed v along +x) hits the resting B (mass k) with offset b (in units of the sum of radii), B's centre
        on the +y side of A's line. Normal impulse only. Returns (A exit vector, B exit vector); B leaves along the line of
        centres at asin(b).
    """
    b = min(0.999, max(0.0, b))
    nx, ny = math.sqrt(1.0 - b * b), b
    vn = v * nx
    jb = (1.0 + e) * (1.0 / (1.0 + k)) * vn
    ja = (1.0 + e) * (k / (1.0 + k)) * vn
    return (v - ja * nx, -ja * ny), (jb * nx, jb * ny)


def _idx(tr, name: str) -> int:
    return list(tr["names"]).index(name)


def _pair(events, a: str, b: str):
    s = {a, b}
    return [e for e in events if set(e["pair"]) == s]


def _deflect_deg(V, k: int, i0: int, i1: int, lead: int = 1, lag: int = 3):
    """Rotation of object k's own velocity direction across one contact, in degrees; None if k did not move before."""
    a0 = V[max(0, i0 - lead), k, :2]
    a1 = V[min(len(V) - 1, i1 + lag), k, :2]
    n0, n1 = float(np.linalg.norm(a0)), float(np.linalg.norm(a1))
    if n0 < 1e-3:
        return None
    if n1 < 0.02:
        return 180.0
    c = float(a0 @ a1 / (n0 * n1))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _rel_dir_deg(V, k_hit: int, k_in: int, i0: int, i1: int, lag: int = 2):
    """Exit direction of the struck k_hit relative to the incoming direction of the striker k_in, in degrees (asin(offset)
        for an initially resting target). The incoming direction comes from a wall reflection here, not +x.
    """
    a0 = V[max(0, i0 - 1), k_in, :2]
    a1 = V[min(len(V) - 1, i1 + lag), k_hit, :2]
    n0, n1 = float(np.linalg.norm(a0)), float(np.linalg.norm(a1))
    if n0 < 1e-3 or n1 < 1e-3:
        return None
    c = float(a0 @ a1 / (n0 * n1))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _dir_breaks(V, k: int, i0: int = 0, i1: int | None = None,
                deg: float = 10.0, vmin: float = 0.015) -> int:
    """Number of sudden per-frame direction changes (> deg between neighbouring frames) of object k in [i0, i1).

        Without object-object contacts such changes can only come from walls; this is the same reading as G4, so it is
        consistent with the gate. (The sign of v_y is not used: after a lossy grazing bounce v_y is tiny.) Consecutive
        turning frames count once.
    """
    n = len(V) if i1 is None else min(len(V), i1)
    cnt, prev_hit = 0, False
    for t in range(max(1, i0), n):
        a, b = V[t - 1, k, :2], V[t, k, :2]
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na < vmin or nb < vmin:
            prev_hit = False
            continue
        c = float(a @ b / (na * nb))
        d = math.degrees(math.acos(max(-1.0, min(1.0, c))))
        if d > deg:
            if not prev_hit:
                cnt += 1
            prev_hit = True
        else:
            prev_hit = False
    return cnt


@mechanism(
    mid="M021", bodies=2, group="III reflections at static boundaries and repeated collisions",
    description="A hits a side wall obliquely -> deflected to the other side -> then hits the resting B",
    observables=["C", "T", "D", "O"],
    outcomes=["hit_center", "hit_oblique", "graze", "miss"],
    axes={
        "b_off": Axis(0.0, 1.30, unit="R_sum", decision=True,
                      why="perpendicular distance of B from A's reflected path (in units of the sum of radii): 0 = head-on along the reflected line, 0.5 -> B leaves at 30 deg, > 1.0 = miss; the flip (b = 1) is known analytically"),
        "out_deg": Axis(-32.0, -64.0, unit="deg",
                        why="required turn direction (the wall tilt is solved from the lossy reflection law and stays within 20-40 deg, below the 45 deg limit)"),
        "vA": Axis(0.30, 0.42, unit="m/s",
                   why="initial speed of A (covers the path to the wall and to B, keeps A on the table)"),
        "d_B": Axis(0.15, 0.22, unit="m",
                    why="distance of B from the wall along the reflected line (separates the wall and ball events in time, fits the action area)"),
        "e_pair": Axis(E_LO, E_HI, why="ball-ball restitution (in-situ range)"),
    },
    notes="distances are laid out with a conservative ball-wall restitution E_WALL = 0.20; a higher true value only makes B easier to hit",
)
def m021(p, w: World):
    """A runs up obliquely from the lower left into the side wall (+y side), is turned down to the right and hits the resting B.

        The incidence angle is fixed at 26 deg: it controls the wall-event detection, the turn angle and the action-area
        width at once; the turn is given by `out_deg` and the wall tilt is solved by `_wall_between`.
    """
    in_deg = 26.0
    run1 = 0.30
    x0, y0 = -0.34, -0.11
    hit = (x0 + run1 * math.cos(math.radians(in_deg)),
           y0 + run1 * math.sin(math.radians(in_deg)))
    out, _ = _wall_between(w, "W", hit=hit, in_deg=in_deg,
                           out_deg=p["out_deg"], L=0.16)
    ux, uy = _u(out)
    px, py = -uy, ux
    d = p["d_B"]
    w.ball("A", x0, y0, r=R, mat="steel", e=p["e_pair"], mu=0.10,
           v=(p["vA"] * math.cos(math.radians(in_deg)),
              p["vA"] * math.sin(math.radians(in_deg)), 0.0),
           omega=(-p["vA"] / R * math.sin(math.radians(in_deg)),
                  p["vA"] / R * math.cos(math.radians(in_deg)), 0.0), tint=0)
    w.ball("B", hit[0] + d * ux + p["b_off"] * 2 * R * px,
           hit[1] + d * uy + p["b_off"] * 2 * R * py,
           r=R, mat="steel", e=p["e_pair"], mu=0.10, tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M021")
def _m021_classify(tr, events):
    """Reads the exit direction of B relative to A's incoming direction (asin(b_off) analytically)."""
    if not events:
        return "miss"
    V = np.asarray(tr["lin_vel"], float)
    i0, i1 = events[0]["frames"]
    deg = _rel_dir_deg(V, _idx(tr, "B"), _idx(tr, "A"), i0, i1)
    if deg is None:
        return "miss"
    if deg < 25.0:
        return "hit_center"
    if deg < 60.0:
        return "hit_oblique"
    return "graze"


@mechanism(
    mid="M022", bodies=2, group="III reflections at static boundaries and repeated collisions",
    description="A hits B and stops on the spot -> B hits a side wall obliquely and is turned back -> B comes back and hits A again",
    observables=["O", "T", "C"],
    outcomes=["return_hit", "short", "no_wall"],
    axes={
        "s_wall": Axis(0.035, 0.150, unit="m", decision=True,
                       why="position of the tilted wall on B's exit line: B arrives at about 0.26 m/s and must turn 100-120 deg keeping only 0.30-0.40 of its speed, so the wall must be close; the flip is near 0.08 m"),
        "vA": Axis(0.46, 0.50, unit="m/s",
                   why="initial speed of A (rubber, stops right after the contact to serve as target; run-up and speed are increased together so that speed remains at the contact)"),
        "m_ratio": Axis(1.60, 2.60, scale="log",
                        why="m_A/m_B > 1: a heavy A is lifted only slightly by the graze and stops as a target; a light A would be knocked away"),
        "b_imp": Axis(0.30, 0.46, unit="R_sum",
                      why="offset, sets B's downward angle (17-27 deg)"),
        "e_pair": Axis(E_LO, E_HI, why="restitution (enters A's stopping point and B's exit speed)"),
    },
    notes="the wall tilt is not an axis: it is solved analytically so that the wall aims B back at A's stopping point; the only flipping quantity is the range (corner configurations that hit the 45 deg clamp only move the flip forward)",
)
def m022(p, w: World):
    """After grazing B, A stops within a few centimetres (rubber rolling resistance) and becomes a still target; B is sent down
        to the right, turned back by the tilted wall and returns onto A. The return is a 100-120 deg side turn, not a
        180 deg reversal (that would need a frontal wall).
    """
    b, k, e = p["b_imp"], 1.0 / p["m_ratio"], p["e_pair"]      # k = m_B/m_A
    a_A, a_B = _a_roll("rubber"), _a_roll("steel")
    x0 = -0.42
    xc = -0.06 * math.sqrt(max(0.0, 1.0 - b * b))
    vc = _v_after(p["vA"], xc - x0, a_A)
    (ax, ay), (bx, by) = _hit_stationary(vc, b, e, k)
    ay, by = -ay, -by
    vA2, dirA = math.hypot(ax, ay), _ang(ax, ay)
    vB2, dirB = math.hypot(bx, by), _ang(bx, by)
    park = (xc + _reach(vA2, a_A) * ax / max(vA2, 1e-6),
            _reach(vA2, a_A) * ay / max(vA2, 1e-6))
    start_B = (0.0, -b * 2 * R)
    hx = start_B[0] + p["s_wall"] * bx / max(vB2, 1e-6)
    hy = start_B[1] + p["s_wall"] * by / max(vB2, 1e-6)
    _wall_between(w, "W", hit=(hx, hy), in_deg=dirB,
                  out_deg=_ang(park[0] - hx, park[1] - hy), L=0.16)
    w.ball("A", x0, 0.0, r=R, mat="rubber", e=e, mu=0.30,
           v=(p["vA"], 0.0, 0.0), omega=(0.0, p["vA"] / R, 0.0),
           rho=2600.0 * p["m_ratio"], tint=0)
    w.ball("B", start_B[0], start_B[1], r=R, mat="steel", e=e, mu=0.10,
           rho=2600.0, tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M022")
def _m022_classify(tr, events):
    """Reads whether B touches A again after the return (AB < B-wall < BA); A is still, so this is purely a range question."""
    ab = _pair(events, "A", "B")
    if not ab:
        return "no_wall"
    if len(ab) >= 2:
        return "return_hit"
    V = np.asarray(tr["lin_vel"], float)
    if _dir_breaks(V, _idx(tr, "B"), ab[0]["frames"][1] + 2) < 1:
        return "no_wall"
    return "short"


@mechanism(
    mid="M023", bodies=2, group="III reflections at static boundaries and repeated collisions",
    description="A hits B and is turned back by an inclined wall -> comes back and hits B again, which has already stopped",
    observables=["O", "T", "C", "D"],
    outcomes=["return_hit", "short", "no_wall"],
    axes={
        "s_wall": Axis(0.045, 0.175, unit="m", decision=True,
                       why="position of the tilted wall on A's exit line: farther walls lengthen the way back to B and need larger turns (66-106 deg) with less kept speed (0.85-0.63); the flip is near 0.11 m"),
        "vA": Axis(0.34, 0.39, unit="m/s",
                   why="initial speed of A (keeps the first contact after 0.8 s)"),
        "m_ratio": Axis(0.40, 0.62, scale="log",
                        why="m_B/m_A < 1: a light B deflects A only 14-20 deg and A keeps about 70% of its speed for the return"),
        "b_imp": Axis(0.42, 0.60, unit="R_sum",
                      why="offset, sets where B is sent (-30 to -37 deg) and how much A rises"),
        "e_pair": Axis(E_LO, E_HI, why="restitution (enters A's exit angle and B's stopping point)"),
    },
    notes="B is rubber so that it stops close by as a target; the target point is computed in build and the wall aims A at it",
)
def m023(p, w: World):
    """Heavy steel A grazes light rubber B, which rolls off and stops; A is lifted slightly, hits the tilted wall, turns down
        to the right and returns onto B. The wall tilt is computed analytically so that aiming always works and only the
        range can flip the outcome.
    """
    b, k, e = p["b_imp"], p["m_ratio"], p["e_pair"]
    a_A, a_B = _a_roll("steel"), _a_roll("rubber")
    x0 = -0.37
    xc = -0.06 * math.sqrt(max(0.0, 1.0 - b * b))
    vc = _v_after(p["vA"], xc - x0, a_A)
    (ax, ay), (bx, by) = _hit_stationary(vc, b, e, k)
    ay, by = -ay, -by
    vA2, dirA = math.hypot(ax, ay), _ang(ax, ay)
    vB2, dirB = math.hypot(bx, by), _ang(bx, by)
    park = (xc + 0.06 * math.sqrt(max(0.0, 1.0 - b * b)) + _reach(vB2, a_B) * bx / max(vB2, 1e-6),
            -b * 2 * R + _reach(vB2, a_B) * by / max(vB2, 1e-6))
    hx, hy = xc + p["s_wall"] * ax / max(vA2, 1e-6), p["s_wall"] * ay / max(vA2, 1e-6)
    _wall_between(w, "W", hit=(hx, hy), in_deg=dirA,
                  out_deg=_ang(park[0] - hx, park[1] - hy), L=0.16)
    w.ball("A", x0, 0.0, r=R, mat="steel", e=e, mu=0.10,
           v=(p["vA"], 0.0, 0.0), omega=(0.0, p["vA"] / R, 0.0), tint=0)
    w.ball("B", 0.0, -b * 2 * R, r=R, mat="rubber", e=e,
           rho=7850.0 * k, tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M023")
def _m023_classify(tr, events):
    """Reads whether A, after the return, still has the energy to reach B (AB < A-wall < AB); not where A stops."""
    ab = _pair(events, "A", "B")
    if not ab:
        return "no_wall"
    if len(ab) >= 2:
        return "return_hit"
    V = np.asarray(tr["lin_vel"], float)
    if _dir_breaks(V, _idx(tr, "A"), ab[0]["frames"][1] + 2) < 1:
        return "no_wall"
    return "short"


@mechanism(
    mid="M024", bodies=2, group="III reflections at static boundaries and repeated collisions",
    description="A hits the lower and then the upper of two separate side walls -> after a zigzag it hits B",
    observables=["O", "T", "C"],
    outcomes=["zigzag_then_B", "one_wall"],
    axes={
        "gap2": Axis(0.035, 0.165, unit="m", decision=True,
                     why="perpendicular distance of the second (upper) wall from A's first reflected path: A climbs at in_deg and needs about 2 gap2 in x to reach it; the second wall is fixed near x = 0.03, so a large gap2 lets A pass beyond its end with only one reflection (flip near 0.13)"),
        "vA": Axis(0.34, 0.42, unit="m/s",
                   why="initial speed of A (three segments on one initial speed, two grazing reflections keep 0.79 each)"),
        "d_B": Axis(0.085, 0.115, unit="m",
                    why="distance of B from the wall along the second reflected line (keeps B on the table and the events apart)"),
        "in_deg": Axis(23.0, 29.0, unit="deg",
                       why="initial downward angle of A (>= 15 deg, required for the wall-event detection)"),
        "e_pair": Axis(E_LO, E_HI, why="ball-ball restitution, only for the final A-B contact"),
    },
)
def m024(p, w: World):
    """A hits the lower wall obliquely, is turned up into the upper wall, then dives towards the resting B. B lies on the line
        after the second reflection, so without the second reflection A always misses B (a clean binary axis).
    """
    a = _a_roll("steel")
    in_deg = -p["in_deg"]
    x0, y0 = -0.30, 0.10
    run1 = 0.20
    hit1 = (x0 + run1 * math.cos(math.radians(in_deg)),
            y0 + run1 * math.sin(math.radians(in_deg)))
    out1, _ = _wall_between(w, "W1", hit=hit1, in_deg=in_deg, out_deg=-in_deg, L=0.20)
    run2 = p["gap2"] / max(math.sin(math.radians(out1)), 1e-3)
    hit2 = (hit1[0] + run2 * math.cos(math.radians(out1)), hit1[1] + p["gap2"])
    out2, _ = _wall_between(w, "W2", hit=(0.02, hit2[1]), in_deg=out1, out_deg=-out1, L=0.14)
    ux, uy = _u(out2)
    hit2 = (min(hit2[0], 0.20), hit2[1])
    w.ball("A", x0, y0, r=R, mat="steel", e=p["e_pair"], mu=0.10,
           v=(p["vA"] * math.cos(math.radians(in_deg)),
              p["vA"] * math.sin(math.radians(in_deg)), 0.0),
           omega=(-p["vA"] / R * math.sin(math.radians(in_deg)),
                  p["vA"] / R * math.cos(math.radians(in_deg)), 0.0), tint=0)
    w.ball("B", hit2[0] + p["d_B"] * ux, hit2[1] + p["d_B"] * uy,
           r=R, mat="steel", e=p["e_pair"], mu=0.10, tint=1)
    w.meta["a_roll"] = a
    w.motion_axis_deg = 0.0
    return w


@classifier("M024")
def _m024_classify(tr, events):
    """Counts sign changes of A's v_y before the first object contact; without contacts they can only come from walls."""
    V = np.asarray(tr["lin_vel"], float)
    k = _idx(tr, "A")
    ab = _pair(events, "A", "B")
    end = ab[0]["frames"][0] if ab else len(V)
    return "zigzag_then_B" if (_dir_breaks(V, k, 0, end) >= 2 and ab) else "one_wall"


@mechanism(
    mid="M025", bodies=2, group="III reflections at static boundaries and repeated collisions",
    description="A and B are each reflected by a lower side wall -> they collide in the middle",
    observables=["T", "O", "C", "D"],
    outcomes=["central", "oblique", "graze", "miss"],
    axes={
        "v_ratio": Axis(0.60, 1.00, decision=True,
                        why="speed ratio of B to A: at 1 the balls are exact mirror images and meet head-on in the middle; lower ratios make B late and the closest distance 0.94 d; head-on above 0.72, glancing around 0.65, miss at 0.60"),
        "vA": Axis(0.34, 0.42, unit="m/s",
                   why="initial speed of A (nylon; reaches the middle at 1.06-1.31 s)"),
        "run1": Axis(0.18, 0.24, unit="m",
                     why="run-up to the wall (moves both walls along x for diversity)"),
        "in_deg": Axis(17.0, 24.0, unit="deg",
                       why="common downward angle (>= 15 deg for wall-event detection; not so large that the meeting angle exceeds 48 deg)"),
        "e_pair": Axis(E_LO, E_HI, why="ball-ball restitution (in-situ range)"),
    },
)
def m025(p, w: World):
    """A from the left and B from the right each graze their own lower wall and turn up to meet in the middle.

        The two sides are exact mirror images about x=0, so they always meet at x=0; only the arrival time difference
        can flip the outcome.
    """
    in_deg = -p["in_deg"]
    run1 = p["run1"]
    x0 = -0.32
    y0 = 0.06
    hit = (x0 + run1 * math.cos(math.radians(in_deg)),
           y0 + run1 * math.sin(math.radians(in_deg)))
    _wall_between(w, "WA", hit=hit, in_deg=in_deg, out_deg=-in_deg, L=0.16)
    _wall_between(w, "WB", hit=(-hit[0], hit[1]), in_deg=180.0 - in_deg,
                  out_deg=180.0 + in_deg, L=0.16)
    cx, cy = math.cos(math.radians(in_deg)), math.sin(math.radians(in_deg))
    w.ball("A", x0, y0, r=R, mat="nylon", e=p["e_pair"], mu=0.12,
           v=(p["vA"] * cx, p["vA"] * cy, 0.0),
           omega=(-p["vA"] / R * cy, p["vA"] / R * cx, 0.0), tint=0)
    vB = p["vA"] * p["v_ratio"]
    w.ball("B", -x0, y0, r=R, mat="nylon", e=p["e_pair"], mu=0.12,
           v=(-vB * cx, vB * cy, 0.0),
           omega=(-vB / R * cy, -vB / R * cx, 0.0), tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M025")
def _m025_classify(tr, events):
    """Reads how many degrees A itself is deflected by the contact (A moves on a clean straight line from the wall)."""
    if not events:
        return "miss"
    V = np.asarray(tr["lin_vel"], float)
    i0, i1 = events[0]["frames"]
    deg = _deflect_deg(V, _idx(tr, "A"), i0, i1)
    if deg is None:
        return "miss"
    if deg > 55.0:
        return "central"
    if deg > 18.0:
        return "oblique"
    return "graze"


@mechanism(
    mid="M026", bodies=2, group="III reflections at static boundaries and repeated collisions",
    description="A and B meet head-on and collide -> reflected by the upper and the lower side wall -> they collide again",
    observables=["O", "T", "C"],
    outcomes=["re_collide", "one_only"],
    axes={
        "width": Axis(0.020, 0.060, unit="m", decision=True,
                      why="distance of the side walls from the collision point (half the field width): after the collision the balls rise at only 12-28 deg, so a wide field makes the return longer than the remaining range and no second collision happens (flip near 0.04 m)"),
        "v_in": Axis(0.28, 0.33, unit="m/s",
                     why="common initial speed (run-up and speed increased together so that speed remains at the collision)"),
        "approach_deg": Axis(38.0, 50.0, unit="deg",
                             why="convergence angle of the two balls (too small: no separation towards the walls; too large: initial y distance exceeds the table)"),
        "e_pair": Axis(E_LO, E_HI,
                       why="restitution: sets the separation angle (post-collision v_y = e v_in sin(theta)) and thus the return geometry"),
        "y_shift": Axis(-0.02, 0.02, unit="m",
                        why="common y shift of both balls (diversity without breaking the mirror symmetry)"),
    },
    notes="the mirror symmetry about y = y_shift guarantees that both balls return to the centre line at the same time, so the decision axis is purely \"reaches or not\"",
)
def m026(p, w: World):
    """A (top) and B (bottom) converge, collide on the centre line, bounce back to their own sides, graze the side walls and
        turn back to collide a second time. The scene is mirror-symmetric, so a second meeting must happen on the centre
        line and simultaneously; only the length of the return path decides.
    """
    th = math.radians(p["approach_deg"])
    v = p["v_in"]
    y_c = p["y_shift"]
    y0 = 0.24
    run = (y0 - R) / math.sin(th)
    x_hit = 0.0
    x0 = -run * math.cos(th)
    vc = _v_after(v, run, _a_roll("steel"))
    out_deg = math.degrees(math.atan2(p["e_pair"] * vc * math.sin(th), vc * math.cos(th)))
    out_deg = max(out_deg, 6.0)
    wx = min(0.24, max(0.08, x_hit + p["width"] / math.tan(math.radians(out_deg))))
    hit_A = (wx, y_c + R + p["width"])
    _wall_between(w, "WA", hit=hit_A, in_deg=out_deg, out_deg=-out_deg, L=0.20)
    _wall_between(w, "WB", hit=(hit_A[0], 2 * y_c - hit_A[1]), in_deg=-out_deg,
                  out_deg=out_deg, L=0.20)
    w.ball("A", x0, y_c + y0, r=R, mat="steel", e=p["e_pair"], mu=0.10,
           v=(v * math.cos(th), -v * math.sin(th), 0.0),
           omega=(v / R * math.sin(th), v / R * math.cos(th), 0.0), tint=0)
    w.ball("B", x0, y_c - y0, r=R, mat="steel", e=p["e_pair"], mu=0.10,
           v=(v * math.cos(th), +v * math.sin(th), 0.0),
           omega=(-v / R * math.sin(th), v / R * math.cos(th), 0.0), tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M026")
def _m026_classify(tr, events):
    """Reads whether the A-B pair touches once or twice; the first contact always happens by design."""
    ab = _pair(events, "A", "B")
    return "re_collide" if len(ab) >= 2 else "one_only"


_M027_V = (0.10, 0.02)
_M027_MLO = (-math.sqrt(0.5), math.sqrt(0.5))
_M027_MHI = (-math.sqrt(0.5), -math.sqrt(0.5))


def _m027_chain(aim: float, in_deg: float, e_wall: float = E_WALL):
    """Walk the chain incidence -> lower plate -> upper plate analytically (lossy reflection law); returns
        [(contact point, incoming direction), ...] and the final (exit unit direction, cumulative kept speed ratio).

        aim is the distance of the first contact point from the corner along the lower plate (m).
    """
    V = _M027_V
    u = _u(in_deg)
    keep = 1.0
    fl = (-_M027_MLO[1], _M027_MLO[0])
    fl = (fl[0] * -1.0, fl[1] * -1.0) if fl[0] > 0 else fl
    q1 = (V[0] + aim * fl[0] + R * _M027_MLO[0], V[1] + aim * fl[1] + R * _M027_MLO[1])
    u, k1 = _bounce(u, _M027_MLO, e_wall)
    keep *= k1
    qh = (V[0] + R * _M027_MHI[0], V[1] + R * _M027_MHI[1])
    den = u[0] * _M027_MHI[0] + u[1] * _M027_MHI[1]
    s = ((qh[0] - q1[0]) * _M027_MHI[0] + (qh[1] - q1[1]) * _M027_MHI[1]) / (den if abs(den) > 1e-9 else -1e-9)
    q2 = (q1[0] + s * u[0], q1[1] + s * u[1])
    u, k2 = _bounce(u, _M027_MHI, e_wall)
    keep *= k2
    return q1, q2, u, keep


@mechanism(
    mid="M027", bodies=2, group="III reflections at static boundaries and repeated collisions",
    description="A enters a static right-angled corner obliquely -> pushed back by both walls in turn -> leaves the corner and hits B",
    observables=["C", "D", "O", "T"],
    outcomes=["corner_two_face", "one_face", "miss"],
    axes={
        "aim": Axis(0.090, 0.300, unit="m", decision=True,
                    why="distance of A's contact point from the corner along the lower plate (0.24 m long): beyond 0.24 the corner is missed; larger aim gives a larger parallel offset between the return and incoming lines (about 1.5 aim); both plates are 45 deg tilted walls (normals 45 deg from y, no x-facing wall)"),
        "vA": Axis(0.58, 0.66, unit="m/s",
                   why="initial speed of A: a right-angle corner always returns e_wall times the incoming speed (about 0.2), so A must enter fast (the only mechanism above 0.55 m/s)"),
        "in_deg": Axis(-18.0, -12.0, unit="deg",
                       why="incoming angle, downwards (so that the wall-event window triggers only about 2 frames early)"),
        "d_B": Axis(0.070, 0.115, unit="m",
                    why="distance of B on the exit line from the second contact point (at least 0.070 m so that B does not block A's way into the corner; at most 90% of the exit range)"),
        "e_pair": Axis(E_LO, E_HI, why="ball-ball restitution, only for the final A-B contact"),
    },
    notes="the exit speed is only e_wall times the incoming speed (estimate 0.20); a lower true value would turn corner_two_face into stuck in the corner (re-threshold), the anti-parallel direction reading is unaffected",
)
def m027(p, w: World):
    """Two perpendicular 45 deg walls form a V-shaped corner opening towards -x. A dives in, grazes the lower plate, presses
        the upper plate and leaves slowly to push B.

        A right-angle corner is an exact corner reflector even with lossy walls (each normal scales its component by -e,
        together v -> -e v): the return line is parallel to the incoming line with a lateral offset of about 1.5 aim; a
        small aim would make A hit B on its way in, which sets the lower bound of the decision axis.
    """
    V = _M027_V
    for nm, m, side, yaw, Lw in (("WLO", _M027_MLO, "-y", 45.0, 0.24),
                                 ("WHI", _M027_MHI, "+y", -45.0, 0.32)):
        fx, fy = (-m[1], m[0]) if -m[1] < 0 else (m[1], -m[0])
        w.wall(nm, V[0] + Lw / 2 * fx - 0.010 * m[0], V[1] + Lw / 2 * fy - 0.010 * m[1],
               size=(Lw, 0.020, 0.060), side=side, yaw_deg=yaw)
    in_deg = p["in_deg"]
    ux, uy = _u(in_deg)
    q1, q2, u3, keep = _m027_chain(p["aim"], in_deg)
    x0 = -0.34
    y0 = q1[1] - (q1[0] - x0) * math.tan(math.radians(in_deg))
    w.ball("A", x0, y0, r=R, mat="steel", e=p["e_pair"], mu=0.10,
           v=(p["vA"] * ux, p["vA"] * uy, 0.0),
           omega=(-p["vA"] / R * uy, p["vA"] / R * ux, 0.0), tint=0)
    w.ball("B", q2[0] + p["d_B"] * u3[0], q2[1] + p["d_B"] * u3[1],
           r=R, mat="steel", e=p["e_pair"], mu=0.10, tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M027")
def _m027_classify(tr, events):
    """Reads how much A's direction turns and how much speed it loses in the corner: both faces -> anti-parallel (~180 deg)
        with e_wall of the speed; one face -> 30-100 deg with more than 70% of the speed; no face -> ~0 deg.
    """
    V = np.asarray(tr["lin_vel"], float)
    k = _idx(tr, "A")
    ab = _pair(events, "A", "B")
    end = ab[0]["frames"][0] if ab else len(V) - 1
    v0 = V[1, k, :2]
    j = max(2, end - 2)
    v1 = V[j, k, :2]
    n0, n1 = float(np.linalg.norm(v0)), float(np.linalg.norm(v1))
    if n0 < 1e-3:
        return "miss"
    if n1 < 1e-3:
        return "corner_two_face"
    deg = math.degrees(math.acos(max(-1.0, min(1.0, float(v0 @ v1 / (n0 * n1))))))
    if deg > 140.0 or n1 < 0.35 * n0:
        return "corner_two_face"
    if deg > 25.0:
        return "one_face"
    return "miss"


@mechanism(
    mid="M028", bodies=3, group="III reflections at static boundaries and repeated collisions",
    description="A hits B -> B hits a side wall obliquely and changes direction -> B then hits the resting C",
    observables=["O", "T", "C"],
    outcomes=["relay", "relay_late", "break"],
    axes={
        "d_C": Axis(0.05, 0.18, unit="m", decision=True,
                    why="distance of C on B's line after the wall reflection: B leaves the wall at about 0.13 m/s with a range of about 0.14 m (flip near 0.09 m)"),
        "wall_gap": Axis(0.055, 0.085, unit="m",
                         why="distance of the side wall from B's start (B dives at 30 deg; too close mixes the events, too far leaves no speed)"),
        "vA": Axis(0.28, 0.33, unit="m/s",
                   why="initial speed of A (keeps the main event after 0.8 s)"),
        "m_ratio": Axis(0.70, 1.80, scale="log",
                        why="m_A/m_B: a heavier A gives B more speed and range, moving the flip (densities 7850 sqrt(r) / 7850/sqrt(r))"),
        "e_pair": Axis(E_LO, E_HI, why="restitution, sets how much speed is passed on at each step"),
    },
)
def m028(p, w: World):
    """Three balls, two hops with a side-wall reflection in between: A sends B down to the right, B grazes the lower wall,
        turns up and hits C, placed on the analytic reflected line; the only flip is "reaches or not".
    """
    b = 0.5
    sq = math.sqrt(p["m_ratio"])
    a = _a_roll("steel")
    x0 = -0.33
    xc = -0.06 * math.sqrt(1.0 - b * b)
    vc = _v_after(p["vA"], xc - x0, a)
    (_, _), (bx, by) = _hit_stationary(vc, b, p["e_pair"], 1.0 / p["m_ratio"])
    by = -by
    vB, dirB = math.hypot(bx, by), _ang(bx, by)
    start_B = (0.0, -b * 2 * R)
    s_wall = p["wall_gap"] / max(abs(math.sin(math.radians(dirB))), 1e-3)
    hit = (start_B[0] + s_wall * bx / max(vB, 1e-6),
           start_B[1] + s_wall * by / max(vB, 1e-6))
    out, _ = _wall_between(w, "W", hit=hit, in_deg=dirB, out_deg=-dirB, L=0.16)
    ux, uy = _u(out)
    w.ball("A", x0, 0.0, r=R, mat="steel", e=p["e_pair"], mu=0.10,
           v=(p["vA"], 0.0, 0.0), omega=(0.0, p["vA"] / R, 0.0),
           rho=7850.0 * sq, tint=0)
    w.ball("B", start_B[0], start_B[1], r=R, mat="steel", e=p["e_pair"], mu=0.10,
           rho=7850.0 / sq, tint=1)
    w.ball("C", hit[0] + p["d_C"] * ux, hit[1] + p["d_C"] * uy,
           r=R, mat="steel", e=p["e_pair"], mu=0.10, tint=2)
    w.motion_axis_deg = 0.0
    return w


@classifier("M028")
def _m028_classify(tr, events):
    """Event graph AB < B-wall < BC: does the impulse cross the wall hop and reach C, and how late."""
    if not _pair(events, "A", "B"):
        return "break"
    bc = _pair(events, "B", "C")
    if not bc:
        return "break"
    return "relay_late" if bc[0]["t0"] > 3.8 else "relay"


@mechanism(
    mid="M029", bodies=2, group="III reflections at static boundaries and repeated collisions",
    description="A first hits the upper side wall -> deflected down onto B -> B is sent towards the lower side wall",
    observables=["O", "T", "D"],
    outcomes=["B_to_wall", "B_short", "miss"],
    axes={
        "b_off": Axis(0.0, 1.15, unit="R_sum", decision=True,
                      why="offset of A on B: B leaves along the line of centres at A's direction minus asin(b) with speed ~cos(asin(b)); b <= 0.86 reaches the lower wall, b ~ 0.95 is too slow, b > 1.0 misses; three contiguous classes B_to_wall -> B_short -> miss"),
        "vA": Axis(0.34, 0.44, unit="m/s",
                   why="initial speed of A (first object contact at 1.0-1.8 s)"),
        "out_deg": Axis(-26.0, -44.0, unit="deg",
                        why="direction into which the upper wall turns A (wall tilt 16-30 deg solved from the reflection law; narrow because it shifts B's downward direction)"),
        "d_B": Axis(0.14, 0.19, unit="m",
                    why="distance of B from the upper wall along the reflected line"),
        "e_pair": Axis(E_LO, E_HI, why="ball-ball restitution, sets how much speed B gets to reach the second wall"),
    },
)
def m029(p, w: World):
    """A hits the upper wall -> turns down to the right -> hits the resting B -> B is sent towards the second wall.

        The second wall is fixed (x in [-0.04, 0.16], face at y=-0.175): with a large offset B leaves too steep and slow to
        reach it, so reaching the second wall is itself one class of the decision axis.
    """
    in_deg = 24.0
    x0, y0 = -0.34, -0.10
    run1 = 0.28
    hit = (x0 + run1 * math.cos(math.radians(in_deg)),
           y0 + run1 * math.sin(math.radians(in_deg)))
    out, _ = _wall_between(w, "W1", hit=hit, in_deg=in_deg,
                           out_deg=p["out_deg"], L=0.16)
    ux, uy = _u(out)
    px, py = uy, -ux
    w.ball("A", x0, y0, r=R, mat="steel", e=p["e_pair"], mu=0.10,
           v=(p["vA"] * math.cos(math.radians(in_deg)),
              p["vA"] * math.sin(math.radians(in_deg)), 0.0),
           omega=(-p["vA"] / R * math.sin(math.radians(in_deg)),
                  p["vA"] / R * math.cos(math.radians(in_deg)), 0.0), tint=0)
    w.ball("B", hit[0] + p["d_B"] * ux + p["b_off"] * 2 * R * px,
           hit[1] + p["d_B"] * uy + p["b_off"] * 2 * R * py,
           r=R, mat="steel", e=p["e_pair"], mu=0.10, tint=1)
    w.wall("W2", 0.06, -0.185, size=(0.20, 0.020, 0.060), side="-y")
    w.motion_axis_deg = 0.0
    return w


@classifier("M029")
def _m029_classify(tr, events):
    """Event graph A-wall < AB < B-wall: B either runs along or dives into the second wall; B is at rest before, so a sign
        change of its v_y comes from the contact plus the wall reflection.
    """
    ab = _pair(events, "A", "B")
    if not ab:
        return "miss"
    V = np.asarray(tr["lin_vel"], float)
    return "B_to_wall" if _dir_breaks(V, _idx(tr, "B"), ab[0]["frames"][1] + 2) >= 1 \
        else "B_short"


@mechanism(
    mid="M030", bodies=2, group="III reflections at static boundaries and repeated collisions",
    description="A and B are guided to the middle by two inclined walls -> they collide in the middle",
    observables=["T", "O", "C", "D"],
    outcomes=["central", "oblique", "graze", "miss"],
    axes={
        "lead": Axis(0.0, 0.24, unit="m", decision=True,
                     why="how far B's start is moved forward along its own line (= arriving lead/v earlier): with a meeting angle of about 44 deg the closest distance is 0.94 d, so beyond 60 mm head-on becomes glancing, then a miss (glancing from 0.11 m, miss from 0.18 m)"),
        "fan_A": Axis(0.0, 16.0, unit="deg",
                      why="extra turn of A's wall beyond the mirror angle (wall tilt 14-26 deg, raises the meeting point by 0-0.09 m for diversity)"),
        "vA": Axis(0.31, 0.36, unit="m/s",
                   why="initial speed of A (nylon; upper bound keeps the first contact after 0.8 s)"),
        "v_ratio": Axis(0.92, 1.08,
                        why="speed ratio of B to A (+-8% arrival jitter)"),
        "e_pair": Axis(E_LO, E_HI, why="ball-ball restitution (in-situ range)"),
    },
    notes="both walls are lower walls (side='-y'); A along +x and B along -x graze one each and meet; the balls are nylon (short post-collision range) so that the principal motion axis stays along x for G1",
)
def m030(p, w: World):
    """A from the left and B from the right each graze their tilted wall and turn towards the middle. A's wall fixes the
        meeting point M and B's wall tilt is solved to aim B at M, so they always meet geometrically; only the arrival
        time difference (decision axis lead) separates them.
    """
    in_deg = -22.0
    run1 = 0.14
    x0, y0 = -0.32, 0.10
    ci, si = math.cos(math.radians(in_deg)), math.sin(math.radians(in_deg))
    hitA = (x0 + run1 * ci, y0 + run1 * si)
    outA, _ = _wall_between(w, "WA", hit=hitA, in_deg=in_deg,
                            out_deg=-in_deg + p["fan_A"], L=0.16)
    ua = _u(outA)
    sA = (0.0 - hitA[0]) / max(ua[0], 1e-6)
    M = (0.0, hitA[1] + sA * ua[1])
    hitB = (-hitA[0], hitA[1])
    vec = (M[0] - hitB[0], M[1] - hitB[1])
    Rlen = math.hypot(*vec)
    psi = _ang(*vec)
    _wall_between(w, "WB", hit=hitB, in_deg=180.0 - in_deg, out_deg=psi, L=0.16)
    _ = Rlen
    w.ball("A", x0, y0, r=R, mat="nylon", e=p["e_pair"], mu=0.12,
           v=(p["vA"] * ci, p["vA"] * si, 0.0),
           omega=(-p["vA"] / R * si, p["vA"] / R * ci, 0.0), tint=0)
    vB = p["vA"] * p["v_ratio"]
    w.ball("B", -x0 - p["lead"] * ci, y0 + p["lead"] * si, r=R, mat="nylon",
           e=p["e_pair"], mu=0.12, v=(-vB * ci, vB * si, 0.0),
           omega=(-vB / R * si, -vB / R * ci, 0.0), tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M030")
def _m030_classify(tr, events):
    """Reads how many degrees A itself is deflected (A arrives on a clean straight line from its wall); decreases
        monotonically with lead to zero for a miss.
    """
    if not events:
        return "miss"
    V = np.asarray(tr["lin_vel"], float)
    i0, i1 = events[0]["frames"]
    deg = _deflect_deg(V, _idx(tr, "A"), i0, i1)
    if deg is None:
        return "miss"
    if deg > 50.0:
        return "central"
    if deg > 16.0:
        return "oblique"
    return "graze"
