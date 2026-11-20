"""Mechanism group G05: M081-M100, another dynamic body as the supporting surface; free wedges, rollers and moving
obstacles.

The body being stood on is itself a free rigid body, so every mechanism comes down to the tangential force at the
interface versus the friction between the support and the table. Some geometries are approximated with available
shapes (wedges as pitched boxes held by a static guide rail, a double wedge as a lying cylinder, in-plane wedges as
yawed boxes); the notes of each mechanism say so.
"""

from __future__ import annotations

import math

import numpy as np

from .spec import Axis, classifier, mechanism
from .world import Body, World

R_BALL = 0.030
MU_FLOOR = 0.010
PLATE_T = 0.012
BLOCK = 0.050
TINT_A, TINT_C, TINT_B = 0, 1, 2


def _low_mu_table(w: World, mu: float):
    """Lower the table friction to mu (stored as World.table_mu, used by the engine)."""
    if float(mu) < MU_FLOOR:
        raise ValueError(f"table friction {mu} is below the Genesis minimum {MU_FLOOR}; the engine would refuse to build the scene")
    w.table_mu = float(mu)
    w.meta["table_mu"] = float(mu)
    w.meta.setdefault("api_gaps", []).append("World.table_mu")
    return w


def _plate(w: World, name, x, y=0.0, *, L, W=0.18, t=PLATE_T, mu=0.012,
           rho=700.0, e=0.30, v=(0.0, 0.0, 0.0), tint=TINT_B):
    """Free supporting plate (a dynamic body, counts as a body). Returns the height of its top surface. Its friction is low
        so that the plate-table side is governed by the table (Genesis takes max(mu_a, mu_b)).
    """
    w.box(name, x, y, size=(L, W, t), mat="wood", e=e, v=v, mu=mu, rho=rho, tint=tint)
    return w.table_top_z + t


def _slab_on_plate(w: World, name, x, top_z, *, y=0.0, s=BLOCK, rho=2400.0,
                   mu=0.05, e=0.30, v=(0.0, 0.0, 0.0), tint=TINT_A):
    """Slider on top of the plate (a slider, not a ball: a rolling ball exerts almost no tangential force on its support)."""
    w.box(name, x, y, size=(s, s, s), mat="wood", e=e, v=v, mu=mu, rho=rho,
          tint=tint, z=top_z + s / 2)


def _wedge(w: World, name, x, y=0.0, *, size, pitch_deg, mat="wood", e=0.30,
           rho=None, mu=None, v=(0.0, 0.0, 0.0), tint=TINT_B):
    """Approximate free wedge: a box pitched about y resting on its lower edge (pitch_deg > 0: the +x end goes down). Alone
        it would fall flat about its lower edge, so it is held by `_wedge_rail`.
    """
    phi = math.radians(pitch_deg)
    sx, sy, sz = size
    z_c = w.table_top_z + abs(sx / 2 * math.sin(phi)) + sz / 2 * math.cos(phi)
    q = (math.cos(phi / 2), 0.0, math.sin(phi / 2), 0.0)
    w.bodies.append(Body(name, "box", (x, y, z_c), (sx, sy, sz), mat, e,
                         tuple(v), (0.0, 0.0, 0.0), q, True, tint, rho, mu))
    return z_c


def _wedge_rail(w: World, name, x_w, y=0.0, *, size, pitch_deg, z_c,
                at_frac=0.30, length=0.16, width=0.10, mat="glass"):
    """Static guide rail under the rear half of the tilted plate (long in x, the wedge still translates freely along x);
        only keeps the approximate wedge from falling flat.
    """
    phi = math.radians(pitch_deg)
    sx, _, sz = size
    u = -at_frac * sx * (1.0 if pitch_deg >= 0 else -1.0)
    x_r = x_w + u * math.cos(phi)
    h_r = z_c - u * math.sin(phi) - sz / 2 * math.cos(phi) - w.table_top_z
    h_r = max(0.004, h_r)
    w.step(name, x_r, y, size=(length, width, h_r), mat=mat)
    w.meta.setdefault("api_gaps", []).append("World.wedge / Prop.mu")
    return h_r


def _slope_point(x_w, z_c, pitch_deg, u, sz, r):
    """(x, z) of the centre of a ball of radius r on the wedge's top surface at distance u from the wedge centre along the
        plate; top normal (sin(phi), 0, cos(phi)), offset sz/2 + r.
    """
    phi = math.radians(pitch_deg)
    x = x_w + u * math.cos(phi) + (sz / 2 + r) * math.sin(phi)
    z = z_c - u * math.sin(phi) + (sz / 2 + r) * math.cos(phi)
    return x, z


def _k(tr, name):
    return list(tr["names"]).index(name)


def _slip_outcome(tr, a="A", b="B", *, slip_eps=0.02, move_eps=0.03):
    """Common reading of the support mechanisms: did interface friction remove the relative sliding, and is A still on B?
        Four mutually exclusive outcomes: sync (sliding removed, A on B, both moving), detach (A left B), stick, and
        stop (both at rest).
    """
    P = np.asarray(tr["positions"], float)
    V = np.asarray(tr["lin_vel"], float)
    ia, ib = _k(tr, a), _k(tr, b)
    half = float(tr["char_size"][ib]) / 2.0
    rel = P[:, ia, 0] - P[:, ib, 0]
    slip = V[:, ia, 0] - V[:, ib, 0]
    for t in range(1, len(slip)):
        if rel[t] > half:
            return "detach_front"
        if rel[t] < -half:
            return "detach_rear"
        if abs(slip[t]) < slip_eps:
            if max(abs(V[t, ia, 0]), abs(V[t, ib, 0])) > move_eps:
                return "sync"
            return "stalled"
    return "sync" if abs(rel[-1]) < half else "detach_front"


def _net_shift(tr, name, *, eps=0.006):
    """Net displacement direction of a support or wedge that starts at rest (its motion can only come from contacts)."""
    P = np.asarray(tr["positions"], float)
    k = _k(tr, name)
    d = float(P[-1, k, 0] - P[0, k, 0])
    if d > eps:
        return "+x", d
    if d < -eps:
        return "-x", d
    return "0", d


def _turned_back(tr, name="A", *, v_eps=0.04):
    """Whether the contact reversed A's direction of travel (not where it stops)."""
    V = np.asarray(tr["lin_vel"], float)
    k = _k(tr, name)
    vx = V[:, k, 0]
    s0 = math.copysign(1.0, vx[0]) if abs(vx[0]) > v_eps else 0.0
    if s0 == 0.0:
        return False
    for t in range(1, len(vx)):
        if abs(vx[t]) > v_eps and math.copysign(1.0, vx[t]) != s0:
            return True
    return False


G9 = "IX another dynamic rigid body as the supporting surface"
NOTE_T0 = ("the topology puts A on B from frame 0, so the first contact_events segment has t0=0 and the current G6 would misjudge it; see API request 4 in the module header.")
NOTE_MU = ("relies on World.table_mu (API request 1). The engine currently fixes the table friction at 0.30, which squeezes the events into the first 0.3 s.")


@mechanism(
    mid="M081", bodies=2, group=G9,
    description="sliding block A slides on the free plate B -> interface friction removes the relative sliding and both reach a common speed",
    observables=["C", "T", "S", "P"],
    outcomes=["detach_front", "sync", "stalled"],
    notes=NOTE_T0 + NOTE_MU,
    axes={
        "mu_top": Axis(0.015, 0.12, decision=True,
                       unit="μ_AB",
                       why="A-B interface friction: the flip is where the needed sliding distance S equals the usable plate length (0.03-0.05); effective only because the plate's own mu is lower (0.012)"),
        "m_ratio": Axis(0.25, 1.20, scale="log", unit="m_A/m_B",
                        why="slider/plate mass ratio (sync time and common speed; log scale)"),
        "vA": Axis(0.30, 0.50, unit="m/s",
                   why="initial speed of the slider (sync/detach after 0.8 s, plate stays on the table)"),
        "e_pair": Axis(0.21, 0.52,
                       why="restitution (only the landing of A on the table)"),
    },
)
def m081(p, w: World):
    _low_mu_table(w, 0.012)
    L = 0.44
    m_B = L * 0.18 * PLATE_T * 700.0
    CX = -0.15
    top = _plate(w, "B", CX, L=L, W=0.18)
    rho_A = p["m_ratio"] * m_B / BLOCK ** 3
    _slab_on_plate(w, "A", CX - 0.16, top, rho=rho_A, mu=p["mu_top"],
                   e=p["e_pair"], v=(p["vA"], 0.0, 0.0))
    w.motion_axis_deg = 0.0
    return w


@classifier("M081")
def _m081(tr, events):
    return _slip_outcome(tr)


@mechanism(
    mid="M082", bodies=2, group=G9,
    description="sliding block A slides on the free plate B but leaves B's front edge before the speeds equalize",
    observables=["C", "T", "S", "P"],
    outcomes=["detach_front", "sync", "stalled"],
    notes=NOTE_T0 + NOTE_MU + "same topology as M081, decision axis = plate length",
    axes={
        "L_plate": Axis(0.22, 0.55, unit="m", decision=True,
                        why="plate length: usable relative sliding distance about L - 0.06 m against the needed S ~ 0.31 m (detach after 0.8 s; framing < 0.75 m)"),
        "mu_top": Axis(0.020, 0.060,
                       why="interface friction, kept low so that synchronisation takes about a second"),
        "m_ratio": Axis(0.25, 1.20, scale="log", unit="m_A/m_B",
                        why="mass ratio (sets a_rel = mu g (1 + m_A/m_B), i.e. the distance needed to synchronise)"),
        "vA": Axis(0.40, 0.80, unit="m/s", why="initial speed difference of the slider relative to the plate"),
    },
)
def m082(p, w: World):
    _low_mu_table(w, 0.012)
    L = p["L_plate"]
    m_B = L * 0.18 * PLATE_T * 700.0
    top = _plate(w, "B", 0.0, L=L, W=0.18)
    rho_A = p["m_ratio"] * m_B / BLOCK ** 3
    _slab_on_plate(w, "A", -(L / 2 - 0.03), top, rho=rho_A, mu=p["mu_top"],
                   v=(p["vA"], 0.0, 0.0))
    w.motion_axis_deg = 0.0
    return w


@classifier("M082")
def _m082(tr, events):
    return _slip_outcome(tr)


@mechanism(
    mid="M083", bodies=2, group=G9,
    description="plate B slides into a rough pad area and decelerates sharply -> the sliding block A on top keeps moving by inertia and leaves over the front edge",
    observables=["C", "T", "S", "P"],
    outcomes=["detach_front", "sync", "stalled"],
    notes=NOTE_T0 + NOTE_MU +
          "the rough zone is a 1.8 mm rubber pad (static prop); the 2 mm step is well within the G2 tolerance",
    axes={
        "mu_top": Axis(0.020, 0.250, decision=True,
                       why="A-B interface friction: after B stops, A slides S = v^2 / (2 mu g) relative to the plate against a 50 mm margin (0.02 always slides off, 0.25 always stays)"),
        "margin": Axis(0.030, 0.075, unit="m",
                       why="distance from A's front to the plate's front edge (with mu sets the flip)"),
        "vB": Axis(0.20, 0.34, unit="m/s",
                   why="initial plate speed (reaches the pad at 0.7-1.1 s)"),
        "m_ratio": Axis(0.30, 1.30, scale="log", unit="m_A/m_B",
                        why="mass ratio (how much A drags B along when the pad brakes)"),
    },
)
def m083(p, w: World):
    _low_mu_table(w, 0.010)
    L = 0.22
    m_B = L * 0.18 * PLATE_T * 700.0
    top = _plate(w, "B", -0.20, L=L, W=0.18, v=(p["vB"], 0.0, 0.0))
    rho_A = p["m_ratio"] * m_B / BLOCK ** 3
    _slab_on_plate(w, "A", -0.20 + (L / 2 - p["margin"]), top, rho=rho_A,
                   mu=p["mu_top"], v=(p["vB"], 0.0, 0.0))
    w.step("rough_pad", 0.20, 0.0, size=(0.24, 0.22, 0.0018), mat="rubber")
    w.motion_axis_deg = 0.0
    return w


@classifier("M083")
def _m083(tr, events):
    return _slip_outcome(tr)


@mechanism(
    mid="M084", bodies=2, group=G9,
    description="plate B hits a static stop and stops -> the sliding block A on top keeps going and leaves over the front edge",
    observables=["C", "T", "S", "P"],
    outcomes=["detach_front", "sync", "stalled"],
    notes=NOTE_T0 + NOTE_MU +
          "the stop is a w.step() (kind='step'), not a wall (it is not a reflecting surface and would fail G1)",
    axes={
        "mu_top": Axis(0.025, 0.300, decision=True,
                       why="A-B interface friction: after B stops hard, A slides S = v^2 / (2 mu g) relative to the plate against the margin"),
        "vB": Axis(0.24, 0.38, unit="m/s",
                   why="initial plate speed (hits the stop at 0.75-1.15 s)"),
        "margin": Axis(0.030, 0.070, unit="m", why="distance from A's front to the plate's front edge"),
        "e_pair": Axis(0.21, 0.52,
                       why="restitution (B sticking to the stop or bouncing back a little, which adds relative speed)"),
    },
)
def m084(p, w: World):
    _low_mu_table(w, 0.012)
    L = 0.24
    top = _plate(w, "B", -0.20, L=L, W=0.18, e=p["e_pair"],
                 v=(p["vB"], 0.0, 0.0))
    _slab_on_plate(w, "A", -0.20 + (L / 2 - p["margin"]), top, rho=2400.0,
                   mu=p["mu_top"], e=p["e_pair"], v=(p["vB"], 0.0, 0.0))
    w.step("curb", 0.18, 0.0, size=(0.04, 0.22, 0.030), mat="wood")
    w.motion_axis_deg = 0.0
    return w


@classifier("M084")
def _m084(tr, events):
    return _slip_outcome(tr)


@mechanism(
    mid="M085", bodies=2, group=G9,
    description="ball A rolls on the top of the moving plate B -> the relative speed decides whether it rolls off the front or the back",
    observables=["C", "T", "D", "P"],
    outcomes=["exit_rear", "stay_on", "exit_front"],
    notes=NOTE_T0 + NOTE_MU +
          "A is a ball: rolling transmits almost no tangential force to the plate, so the decision axis is the sign of the relative velocity (a clean zero-crossing axis)",
    axes={
        "v_rel": Axis(-0.30, 0.30, unit="m/s", decision=True,
                      why="speed difference of the ball relative to the plate: |v_rel| t covers the 0.17 m half plate and the ball rolls off (+-0.30 -> 0.57 s, +-0.15 -> 1.1 s; near 0 stays)"),
        "vB": Axis(0.22, 0.42, unit="m/s",
                   why="initial plate speed (the plate is slowed by the table, adding relative drift)"),
        "mu_top": Axis(0.03, 0.20,
                       why="ball-plate friction (pure rolling or sliding first; changes the roll-off time, not the side)"),
        "e_pair": Axis(0.21, 0.52, why="restitution (the 12 mm drop of the ball onto the table)"),
    },
)
def m085(p, w: World):
    w.table_mu_r = 0.030
    _low_mu_table(w, 0.020)
    L = 0.34
    top = _plate(w, "B", 0.0, L=L, W=0.20, v=(p["vB"], 0.0, 0.0))
    w.ball("A", 0.0, 0.0, r=R_BALL, mat="steel", e=p["e_pair"],
           mu=p["mu_top"], v=(p["vB"] + p["v_rel"], 0.0, 0.0),
           z=top + R_BALL, tint=TINT_A)
    w.motion_axis_deg = 0.0
    return w


@classifier("M085")
def _m085(tr, events):
    """Reads over which plate edge the ball's displacement relative to the plate centre leaves, not where it ends on the
        table (contaminated by how far the plate itself slid).
    """
    P = np.asarray(tr["positions"], float)
    ia, ib = _k(tr, "A"), _k(tr, "B")
    half = float(tr["char_size"][ib]) / 2.0
    rel = P[:, ia, 0] - P[:, ib, 0]
    if float(np.max(rel)) > half:
        return "exit_front"
    if float(np.min(rel)) < -half:
        return "exit_rear"
    return "stay_on"


@mechanism(
    mid="M086", bodies=2, group=G9,
    description="sliding block A and plate B start moving in opposite directions -> interface friction reverses A's direction completely, but A stays on the plate",
    observables=["C", "T", "D", "S"],
    outcomes=["A_keeps_dir", "A_reversed"],
    notes=NOTE_T0 + NOTE_MU,
    axes={
        "m_ratio": Axis(0.25, 3.00, scale="log", unit="m_A/m_B", decision=True,
                        why="slider/plate mass ratio: the sign of the common velocity flips at m_A/m_B = v_B/|v_A| = 1.4; both ends far from the flip"),
        "vB": Axis(0.28, 0.45, unit="m/s",
                   why="initial plate speed (+x); with |v_A| sets the flip"),
        "vA": Axis(0.18, 0.32, unit="m/s", why="slider speed (towards -x)"),
        "mu_top": Axis(0.025, 0.055,
                       why="interface friction (synchronisation over 0.8-1.5 s; relative sliding fits on the 0.44 m plate)"),
    },
)
def m086(p, w: World):
    _low_mu_table(w, 0.012)
    L = 0.44
    m_B = L * 0.18 * PLATE_T * 700.0
    top = _plate(w, "B", 0.02, L=L, W=0.18, v=(p["vB"], 0.0, 0.0))
    rho_A = p["m_ratio"] * m_B / BLOCK ** 3
    _slab_on_plate(w, "A", 0.02 + 0.13, top, rho=rho_A, mu=p["mu_top"],
                   v=(-p["vA"], 0.0, 0.0))
    w.motion_axis_deg = 0.0
    return w


@classifier("M086")
def _m086(tr, events):
    """Whether the contact reversed the sign of A's horizontal velocity (reversed = the support won)."""
    if _slip_outcome(tr) in ("detach_front", "detach_rear"):
        return "A_keeps_dir"
    return "A_reversed" if _turned_back(tr, "A") else "A_keeps_dir"


@mechanism(
    mid="M087", bodies=3, group=G9,
    description="sliding blocks A and C slide in opposite directions on the same free plate B -> B's net displacement is to the left, to the right or close to zero",
    observables=["C", "T", "D", "P"],
    outcomes=["B_to_minus", "B_near_zero", "B_to_plus"],
    notes=NOTE_T0 + NOTE_MU,
    axes={
        "m_ratio": Axis(0.30, 3.00, scale="log", unit="m_C/m_A", decision=True,
                        why="mass ratio C/A: the difference of the friction impulses on the plate crosses zero near 1"),
        "mu_top": Axis(0.030, 0.120,
                       why="friction of the two sliders on the plate (scales the impulses, not their sign)"),
        "v_out": Axis(0.25, 0.50, unit="m/s",
                      why="speeds of the two sliders (opposite directions; scales the impulses)"),
        "x_off": Axis(0.10, 0.18, unit="m",
                      why="initial distance of the sliders from the plate centre (how long each can slide on the plate)"),
    },
)
def m087(p, w: World):
    _low_mu_table(w, 0.012)
    L = 0.50
    m_B = L * 0.20 * PLATE_T * 700.0
    top = _plate(w, "B", 0.0, L=L, W=0.20)
    rho_A = 0.45 * m_B / BLOCK ** 3
    _slab_on_plate(w, "A", -p["x_off"], top, rho=rho_A, mu=p["mu_top"],
                   v=(-p["v_out"], 0.0, 0.0), tint=TINT_A)
    _slab_on_plate(w, "C", +p["x_off"], top, rho=rho_A * p["m_ratio"],
                   mu=p["mu_top"], v=(+p["v_out"], 0.0, 0.0), tint=TINT_C)
    w.motion_axis_deg = 0.0
    return w


@classifier("M087")
def _m087(tr, events):
    """The plate starts at rest, so its net displacement can only come from the difference of the two friction impulses."""
    d, _ = _net_shift(tr, "B", eps=0.008)
    return {"+x": "B_to_plus", "-x": "B_to_minus", "0": "B_near_zero"}[d]


@mechanism(
    mid="M088", bodies=3, group=G9,
    description="sliding blocks A and C collide head-on on the free platform B -> friction drags the platform into a linear recoil at the same time",
    observables=["C", "T", "O", "P"],
    outcomes=["collide_on_plate", "pass_by"],
    notes=NOTE_MU + "the first A-C contact at 0.8-1.1 s is a real new pair; A-B and C-B touch from frame 0 (support topology)",
    axes={
        "delta": Axis(0.0, 1.40, unit="W_block", decision=True,
                      why="lateral offset of the two sliders in slider widths (50 mm): 0 = head-on, ~0.5 = offset (with rotation), > 1.0 = miss; decides whether the platform receives one collision impulse or two separate drags"),
        "m_ratio": Axis(0.60, 3.00, scale="log", unit="m_C/m_A",
                        why="mass ratio (middle 1.34, not 1, so that the base configuration moves the platform)"),
        "e_pair": Axis(0.21, 0.52, why="restitution between the sliders"),
        "v_in": Axis(0.30, 0.42, unit="m/s",
                     why="approach speed of the sliders (sliding distance v^2 / (2 mu g) must reach the other slider)"),
    },
)
def m088(p, w: World):
    _low_mu_table(w, MU_FLOOR)
    L = 0.60
    m_B = L * 0.26 * PLATE_T * 700.0
    top = _plate(w, "B", 0.0, L=L, W=0.26, mu=MU_FLOOR)
    rho_A = 0.40 * m_B / BLOCK ** 3
    _slab_on_plate(w, "A", -0.20, top, rho=rho_A, mu=0.025, e=p["e_pair"],
                   v=(+p["v_in"], 0.0, 0.0), tint=TINT_A)
    w.box("C", +0.20, p["delta"] * BLOCK, size=(BLOCK, BLOCK, BLOCK), mat="wood",
          e=p["e_pair"], v=(-p["v_in"], 0.0, 0.0), mu=0.025,
          rho=rho_A * p["m_ratio"], tint=TINT_C, z=top + BLOCK / 2)
    w.motion_axis_deg = 0.0
    return w


@classifier("M088")
def _m088(tr, events):
    """Whether the A-C collision really happens (engine contacts)."""
    for ev in events or []:
        if set(ev["pair"]) == {"A", "C"}:
            return "collide_on_plate"
    return "pass_by"


@mechanism(
    mid="M089", bodies=2, group=G9,
    description="sliding block A drops from a very low height onto the moving plate B -> it sticks and rides along, or skids all the way and leaves over the back edge",
    observables=["C", "T", "S", "P"],
    outcomes=["detach_rear", "sync", "stalled"],
    notes=NOTE_MU + "the drop is only 6 mm (bounce < 0.5 mm), not a drop-and-bounce mechanism; the landing contact at about 0.035 s is not the main event",
    axes={
        "mu_top": Axis(0.020, 0.300, decision=True,
                       why="A-B interface friction after landing: relative slide S = v_B^2 / (2 mu g) against the 0.28 m rear margin (low values slide off the rear, 0.30 sticks immediately)"),
        "vB": Axis(0.45, 0.70, unit="m/s",
                   why="initial plate speed (sync at 0.8-1.3 s)"),
        "drop": Axis(0.004, 0.012, unit="m",
                     why="drop height (4-12 mm, below the 0.5 D limit, so the slider is not bounced)"),
        "m_ratio": Axis(0.30, 1.20, scale="log", unit="m_A/m_B",
                        why="mass ratio (common speed and slowing of the plate)"),
    },
)
def m089(p, w: World):
    _low_mu_table(w, 0.012)
    L = 0.44
    m_B = L * 0.20 * PLATE_T * 700.0
    top = _plate(w, "B", 0.0, L=L, W=0.20, v=(p["vB"], 0.0, 0.0))
    rho_A = p["m_ratio"] * m_B / BLOCK ** 3
    w.box("A", +0.06, 0.0, size=(BLOCK, BLOCK, BLOCK), mat="wood", e=0.21,
          mu=p["mu_top"], rho=rho_A, tint=TINT_A,
          z=top + BLOCK / 2 + p["drop"])
    w.motion_axis_deg = 0.0
    return w


@classifier("M089")
def _m089(tr, events):
    return _slip_outcome(tr)


@mechanism(
    mid="M090", bodies=2, group=G9,
    description="sliding block A leaves the front edge of plate B onto the table -> table friction slows it down quickly -> B, still sliding, catches up and touches it again",
    observables=["C", "T", "O", "P"],
    outcomes=["no_recontact", "recontact"],
    notes=NOTE_T0 + NOTE_MU +
          "the original \"leave, short flight, land on B again\" is not allowed (no jumping); here A leaves onto the table (12 mm drop), the contact breaks and B catches up and touches it again (detach -> recontact)",
    axes={
        "mu_A": Axis(0.030, 0.400, decision=True,
                     why="friction of A itself (deceleration on the table): 0.03 slides over 1 m (not caught), 0.40 stops within 0.05 m (caught)"),
        "dv": Axis(0.25, 0.45, unit="m/s",
                   why="initial excess speed of A over the plate (leaves the front edge at 0.5-0.9 s)"),
        "vB": Axis(0.30, 0.55, unit="m/s",
                   why="initial plate speed (faster plates catch up more easily)"),
        "m_ratio": Axis(0.30, 1.20, scale="log", unit="m_A/m_B",
                        why="mass ratio (a heavier A slows the plate more before leaving)"),
    },
)
def m090(p, w: World):
    w.table_xy = (1.30, 0.85)
    w.table_mu_r = 0.030
    _low_mu_table(w, 0.012)
    L = 0.30
    m_B = L * 0.18 * PLATE_T * 700.0
    top = _plate(w, "B", -0.10, L=L, W=0.18, v=(p["vB"], 0.0, 0.0))
    rho_A = p["m_ratio"] * m_B / BLOCK ** 3
    _slab_on_plate(w, "A", -0.10 + (L / 2 - 0.10), top, rho=rho_A,
                   mu=p["mu_A"], v=(p["vB"] + p["dv"], 0.0, 0.0))
    w.motion_axis_deg = 0.0
    return w


@classifier("M090")
def _m090(tr, events):
    """Whether the contact closes again after breaking: counts the contact segments of the pair A-B (engine contacts)."""
    segs = [e for e in (events or []) if set(e["pair"]) == {"A", "B"}]
    return "recontact" if len(segs) >= 2 else "no_recontact"


G10 = "X free wedges, rollers and reactions of moving obstacles"
NOTE_WEDGE = ("the wedge is an approximation: a free cuboid pitching about the y axis plus a static rail that supports its rear half (otherwise the tilted plate would fall flat about its bottom edge). A true triangular prism API is needed (API request 2 in the module header); the 0.20 friction of the rail absorbs part of the recoil (API request 3).")


@mechanism(
    mid="M091", bodies=2, group=G10,
    description="ball A rolls down the slope of the free wedge B -> the reaction pushes B the opposite way",
    observables=["C", "T", "D", "P"],
    outcomes=["wedge_static", "wedge_recoils"],
    notes=NOTE_T0 + NOTE_MU + NOTE_WEDGE,
    axes={
        #   m_A·g·sinθ·cosθ > μ_gr·(m_A·g·cos²θ + m_B·g)
        "theta": Axis(3.0, 20.0, unit="deg", decision=True,
                      why="wedge angle: tan(theta) vs mu_gr (1 + m_B/m_A) decides whether the wedge moves (upper bound 20 deg keeps the main event in the window)"),
        "m_ratio": Axis(0.40, 2.00, scale="log", unit="m_A/m_B",
                        why="mass ratio ball/wedge (enters the flip condition directly)"),
        "u_start": Axis(-0.13, -0.04, unit="m",
                        why="start position of the ball on the slope (relative to the wedge centre, negative = high end): duration of the reaction"),
        "e_pair": Axis(0.21, 0.52, why="restitution (the ball reaching the table)"),
    },
)
def m091(p, w: World):
    w.table_xy = (1.30, 0.85)
    w.table_mu_r = 0.030
    _low_mu_table(w, 0.05)
    size = (0.30, 0.20, 0.012)
    th = p["theta"]
    m_B = size[0] * size[1] * size[2] * 700.0
    z_c = _wedge(w, "B", 0.02, size=size, pitch_deg=+th, e=0.30)
    _wedge_rail(w, "wedge_rail", 0.02, size=size, pitch_deg=+th, z_c=z_c,
                length=0.18, width=0.12)
    x, z = _slope_point(0.02, z_c, +th, p["u_start"], size[2], R_BALL)
    rho_A = p["m_ratio"] * m_B / (4 / 3 * math.pi * R_BALL ** 3)
    w.ball("A", x, 0.0, r=R_BALL, mat="steel", e=p["e_pair"], rho=rho_A,
           z=z, tint=TINT_A)
    w.motion_axis_deg = 0.0
    return w


@classifier("M091")
def _m091(tr, events):
    """The wedge starts at rest: its net displacement can only come from the horizontal reaction of the ball on the slope;
        reads whether the displacement passes a threshold opposite to the ball's direction.
    """
    d, val = _net_shift(tr, "B", eps=0.006)
    return "wedge_recoils" if d == "-x" else "wedge_static"


@mechanism(
    mid="M092", bodies=2, group=G10,
    description="ball A runs up the slope of the free wedge B from the low side -> it goes over the top, or rolls back halfway",
    observables=["C", "T", "D", "P"],
    outcomes=["roll_back", "crest_over"],
    notes=NOTE_WEDGE + "first contact (ball moving up the slope) at 0.6-1.2 s",
    axes={
        "v0": Axis(0.35, 0.95, unit="m/s", decision=True,
                   why="initial speed of the ball vs the speed needed to pass the top sqrt(2 g sin(theta) L / 1.4) ~ 0.71 m/s (0.35 always returns, 0.95 always passes)"),
        "theta": Axis(6.0, 14.0, unit="deg",
                      why="wedge angle (climb height L sin(theta), shifts the flip)"),
        "m_ratio": Axis(0.50, 3.00, scale="log", unit="m_A/m_B",
                        why="mass ratio ball/wedge (heavier balls push the wedge back more and pass less easily)"),
        "e_pair": Axis(0.21, 0.52, why="restitution (the ball hitting the foot of the slope)"),
    },
)
def m092(p, w: World):
    _low_mu_table(w, 0.05)
    size = (0.26, 0.20, 0.012)
    th = p["theta"]
    m_B = size[0] * size[1] * size[2] * 700.0
    z_c = _wedge(w, "B", 0.02, size=size, pitch_deg=-th, e=p["e_pair"])
    _wedge_rail(w, "wedge_rail", 0.02, size=size, pitch_deg=-th, z_c=z_c,
                length=0.16, width=0.12)
    rho_A = p["m_ratio"] * m_B / (4 / 3 * math.pi * R_BALL ** 3)
    w.ball("A", 0.02 - 0.42, 0.0, r=R_BALL, mat="steel", e=p["e_pair"],
           rho=rho_A, v=(p["v0"], 0.0, 0.0), tint=TINT_A)
    w.motion_axis_deg = 0.0
    return w


@classifier("M092")
def _m092(tr, events):
    """Passing the top = the ball's horizontal velocity was never reversed by the slope (not where it stops)."""
    return "roll_back" if _turned_back(tr, "A", v_eps=0.05) else "crest_over"


@mechanism(
    mid="M093", bodies=3, group=G10,
    description="balls A and C slide down both sides of the free cylinder ridge B at the same time -> B's net displacement is to the left, to the right or close to zero",
    observables=["C", "T", "D", "P"],
    outcomes=["B_to_minus", "B_near_zero", "B_to_plus"],
    notes=NOTE_T0 +
          "approximation: a double-sided wedge cannot be built; a lying free cylinder serves as the ridge with one ball resting on each side (two opposite slopes, but the ridge responds by rolling)",
    axes={
        "m_ratio": Axis(2.04601, 11.0288, scale="log", unit="m_C/m_A", decision=True,
                        why="mass ratio of the two balls: the net reaction on the cylinder ridge crosses zero near 1 (B_near_zero vs B_to_minus)"),
        "alpha": Axis(18.0, 34.0, unit="deg",
                      why="initial angular position of the balls on the curved surface (18-34 deg from vertical: slides against friction without leaving the surface)"),
        "r_ridge": Axis(0.028, 0.045, unit="m",
                        why="ridge radius (sliding path and the cylinder's moment of inertia)"),
        "e_pair": Axis(0.21, 0.52, why="restitution (balls landing on the table)"),
    },
)
def m093(p, w: World):
    w.table_mu_r = 0.030
    R = p["r_ridge"]
    a = math.radians(p["alpha"])
    w.cylinder("B", 0.0, 0.0, r=R, h=0.20, mat="wood", e=0.30, lying=True,
               tint=TINT_B)
    d = R + R_BALL
    z = w.table_top_z + R + d * math.cos(a)
    rho0 = 2500.0
    w.ball("A", -d * math.sin(a), 0.0, r=R_BALL, mat="glass", e=p["e_pair"],
           rho=rho0, z=z, tint=TINT_A)
    w.ball("C", +d * math.sin(a), 0.0, r=R_BALL, mat="glass", e=p["e_pair"],
           rho=rho0 * p["m_ratio"], z=z, tint=TINT_C)
    w.motion_axis_deg = 0.0
    return w


@classifier("M093")
def _m093(tr, events):
    d, _ = _net_shift(tr, "B", eps=0.008)
    return {"+x": "B_to_plus", "-x": "B_to_minus", "0": "B_near_zero"}[d]


@mechanism(
    mid="M094", bodies=3, group=G10,
    description="balls A and C slide down the same side of the free wedge B one after the other -> B receives two recoils at different times",
    observables=["C", "T", "O", "P"],
    outcomes=["merged_recoil", "two_stage_recoil"],
    notes=NOTE_T0 + NOTE_MU + NOTE_WEDGE,
    axes={
        "gap": Axis(0.02, 0.24, unit="m", decision=True,
                    why="initial spacing of the two balls along the slope: time difference of leaving the foot vs the 0.20 s threshold for two separate reactions"),
        "theta": Axis(5.0, 10.0, unit="deg",
                      why="wedge angle (a = g sin(theta) / 1.4 scales both leaving times)"),
        "m_ratio": Axis(0.50, 2.00, scale="log", unit="m_C/m_A",
                        why="mass ratio of the two balls (relative size of the two reactions)"),
        "e_pair": Axis(0.21, 0.52, why="restitution"),
    },
)
def m094(p, w: World):
    w.table_xy = (1.30, 0.85)
    w.table_mu_r = 0.030
    _low_mu_table(w, 0.05)
    size = (0.34, 0.20, 0.012)
    th = p["theta"]
    z_c = _wedge(w, "B", 0.0, size=size, pitch_deg=+th, e=0.30)
    _wedge_rail(w, "wedge_rail", 0.0, size=size, pitch_deg=+th, z_c=z_c,
                length=0.18, width=0.12)
    u_A = -0.12
    u_C = min(+0.12, u_A + p["gap"])
    xA, zA = _slope_point(0.0, z_c, +th, u_A, size[2], R_BALL)
    xC, zC = _slope_point(0.0, z_c, +th, u_C, size[2], R_BALL)
    w.ball("A", xA, 0.0, r=R_BALL, mat="steel", e=p["e_pair"], z=zA, tint=TINT_A)
    w.ball("C", xC, 0.0, r=R_BALL, mat="steel", e=p["e_pair"],
           rho=7850.0 * p["m_ratio"], z=zC, tint=TINT_C)
    w.motion_axis_deg = 0.0
    return w


@classifier("M094")
def _m094(tr, events):
    """Reads when each ball's contact with the wedge ends (the final wedge displacement can be identical for overlapping and
        separate reactions).
    """
    end = {}
    for ev in events or []:
        pair = set(ev["pair"])
        for nm in ("A", "C"):
            if pair == {nm, "B"}:
                end[nm] = max(end.get(nm, 0.0), float(ev["t1"]))
    if len(end) < 2:
        return "merged_recoil"
    return "two_stage_recoil" if abs(end["A"] - end["C"]) > 0.20 else "merged_recoil"


@mechanism(
    mid="M095", bodies=2, group=G10,
    description="ball A hits the slope of the free wedge B head-on -> A is deflected by the slope while B is pushed into translation",
    observables=["C", "T", "D", "P"],
    outcomes=["push_straight", "deflected", "graze"],
    notes="in-plane wedge: a free box yawed by psi about the vertical axis; its struck face is inclined in the horizontal plane, so the deflection stays on the table (no take-off)",
    axes={
        "psi": Axis(0.0, 60.0, unit="deg", decision=True,
                    why="yaw of the wedge face: A's deflection is about 180 - 2 psi (0 deg head-on, 60 deg mostly grazing; the box is still always hit)"),
        "m_ratio": Axis(0.35, 2.50, scale="log", unit="m_B/m_A",
                        why="mass ratio wedge/ball (how far B is pushed, how much speed A keeps)"),
        "v0": Axis(0.35, 0.60, unit="m/s",
                   why="ball speed (impact at 0.7-1.2 s)"),
        "e_pair": Axis(0.21, 0.52, why="restitution (strength of A's rebound)"),
    },
)
def m095(p, w: World):
    m_A = 7850.0 * 4 / 3 * math.pi * R_BALL ** 3
    size = (0.12, 0.10, 0.055)
    rho_B = p["m_ratio"] * m_A / (size[0] * size[1] * size[2])
    w.box("B", 0.02, 0.0, size=size, mat="wood", e=p["e_pair"],
          yaw_deg=p["psi"], rho=rho_B, tint=TINT_B)
    w.ball("A", 0.02 - 0.40, 0.0, r=R_BALL, mat="steel", e=p["e_pair"],
           v=(p["v0"], 0.0, 0.0), tint=TINT_A)
    w.motion_axis_deg = 0.0
    return w


@classifier("M095")
def _m095(tr, events):
    """Classifies by A's own deflection angle, not by the angle between the final velocities."""
    if not events:
        return "graze"
    V = np.asarray(tr["lin_vel"], float)
    k = _k(tr, "A")
    i0, i1 = events[0]["frames"]
    a0 = V[max(0, i0 - 1), k, :2]
    a1 = V[min(len(V) - 1, i1 + 3), k, :2]
    n0, n1 = float(np.linalg.norm(a0)), float(np.linalg.norm(a1))
    if n0 < 1e-3:
        return "graze"
    if n1 < 0.03:
        return "push_straight"
    cos = float(a0 @ a1 / (n0 * n1))
    deg = math.degrees(math.acos(max(-1.0, min(1.0, cos))))
    if deg > 100.0:
        return "push_straight"
    if deg > 18.0:
        return "deflected"
    return "graze"


@mechanism(
    mid="M096", bodies=3, group=G10,
    description="balls A and C hit the same free wedge B from opposite directions -> the net momentum decides which way B goes",
    observables=["C", "T", "D", "O"],
    outcomes=["B_to_minus", "B_near_zero", "B_to_plus"],
    notes="the wedge is again an in-plane free box (see M095); both balls start at the same distance, so the arrival time difference comes from the speeds only",
    axes={
        "vC": Axis(0.08, 0.60, unit="m/s", decision=True,
                   why="speed of C (towards -x): the net momentum crosses zero near v_C ~ 0.31 m/s (0.08: B already pushed by A, net +x; 0.60: net -x)"),
        "vA": Axis(0.24, 0.38, unit="m/s",
                   why="speed of A (+x; impact at 0.8-1.2 s)"),
        "m_ratio": Axis(0.50, 2.00, scale="log", unit="m_C/m_A",
                        why="mass ratio of the two balls (with the speeds sets the net momentum)"),
        "e_pair": Axis(0.21, 0.52,
                       why="restitution (separation speed of both impacts)"),
    },
)
def m096(p, w: World):
    size = (0.10, 0.10, 0.055)
    w.box("B", 0.0, 0.0, size=size, mat="wood", e=p["e_pair"], rho=900.0,
          tint=TINT_B)
    w.ball("A", -0.32, 0.0, r=R_BALL, mat="steel", e=p["e_pair"],
           v=(p["vA"], 0.0, 0.0), tint=TINT_A)
    w.ball("C", +0.32, 0.0, r=R_BALL, mat="steel", e=p["e_pair"],
           rho=7850.0 * p["m_ratio"], v=(-p["vC"], 0.0, 0.0), tint=TINT_C)
    w.motion_axis_deg = 0.0
    return w


@classifier("M096")
def _m096(tr, events):
    d, _ = _net_shift(tr, "B", eps=0.008)
    return {"+x": "B_to_plus", "-x": "B_to_minus", "0": "B_near_zero"}[d]


@mechanism(
    mid="M097", bodies=3, group=G10,
    description="ball A slides down the slope of the free wedge B -> B recoils backwards -> the high end of B hits the resting ball C behind it",
    observables=["C", "T", "O", "P"],
    outcomes=["B_stalls", "B_hits_C"],
    notes=NOTE_T0 + NOTE_MU + NOTE_WEDGE +
          "the B-C pair first touches at 0.8-2.0 s (main event)",
    axes={
        "theta": Axis(4.0, 22.0, unit="deg", decision=True,
                      why="wedge angle: the reaction displacement grows with tan(theta) and is compared with the 31 mm gap (4 deg barely moves, 22 deg reaches C)"),
        "gap": Axis(0.015, 0.055, unit="m",
                    why="gap from the wedge's high end to C (with theta sets the flip)"),
        "m_ratio": Axis(0.60, 2.50, scale="log", unit="m_A/m_B",
                        why="mass ratio ball/wedge (heavier balls give larger reactions)"),
        "e_pair": Axis(0.21, 0.52, why="restitution (B hitting C)"),
    },
)
def m097(p, w: World):
    _low_mu_table(w, 0.05)
    size = (0.28, 0.20, 0.012)
    th = p["theta"]
    m_B = size[0] * size[1] * size[2] * 700.0
    x_w = 0.05
    z_c = _wedge(w, "B", x_w, size=size, pitch_deg=+th, e=p["e_pair"])
    _wedge_rail(w, "wedge_rail", x_w, size=size, pitch_deg=+th, z_c=z_c,
                length=0.16, width=0.12)
    xA, zA = _slope_point(x_w, z_c, +th, -0.11, size[2], R_BALL)
    rho_A = p["m_ratio"] * m_B / (4 / 3 * math.pi * R_BALL ** 3)
    w.ball("A", xA, 0.0, r=R_BALL, mat="steel", e=p["e_pair"], rho=rho_A,
           z=zA, tint=TINT_A)
    x_high = x_w - size[0] / 2 * math.cos(math.radians(th))
    w.ball("C", x_high - p["gap"] - R_BALL, 0.0, r=R_BALL, mat="wood",
           e=p["e_pair"], tint=TINT_C)
    w.motion_axis_deg = 0.0
    return w


@classifier("M097")
def _m097(tr, events):
    for ev in events or []:
        if set(ev["pair"]) == {"B", "C"}:
            return "B_hits_C"
    return "B_stalls"


@mechanism(
    mid="M098", bodies=3, group=G10,
    description="ball A hits the free wedge B -> B moves forward along the table and its thin end slides under ball C -> C is lifted passively",
    observables=["C", "T", "H", "P"],
    outcomes=["C_untouched", "C_lifted"],
    notes=NOTE_MU + NOTE_WEDGE +
          "first contact (A hits the wedge's high end) near 0.8 s; the lifting is the thin edge of the wedge sliding under C, a real passive lift, not a bounce",
    axes={
        "gap": Axis(0.005, 0.100, unit="m", decision=True,
                    why="initial gap between the wedge's thin end and C vs the wedge's sliding distance (5 mm always wedges under, 100 mm never reaches)"),
        "v0": Axis(0.22, 0.55, unit="m/s",
                   why="speed of the striking ball A (impact time and the wedge's sliding distance)"),
        "theta": Axis(6.0, 16.0, unit="deg",
                      why="wedge angle (how high C is lifted, how sharp the edge is)"),
        "m_ratio": Axis(0.60, 2.50, scale="log", unit="m_A/m_B",
                        why="mass ratio ball/wedge (momentum handed to the wedge)"),
    },
)
def m098(p, w: World):
    _low_mu_table(w, 0.05)
    size = (0.24, 0.20, 0.012)
    th = p["theta"]
    m_B = size[0] * size[1] * size[2] * 700.0
    z_c = _wedge(w, "B", 0.0, size=size, pitch_deg=+th, e=0.30)
    _wedge_rail(w, "wedge_rail", 0.0, size=size, pitch_deg=+th, z_c=z_c,
                length=0.20, width=0.12)
    rho_A = p["m_ratio"] * m_B / (4 / 3 * math.pi * R_BALL ** 3)
    w.ball("A", -0.38, 0.0, r=R_BALL, mat="steel", e=0.30, rho=rho_A,
           v=(p["v0"], 0.0, 0.0), tint=TINT_A)
    x_thin = size[0] / 2 * math.cos(math.radians(th))
    w.ball("C", x_thin + p["gap"] + R_BALL, 0.0, r=R_BALL, mat="wood",
           e=0.30, tint=TINT_C)
    w.motion_axis_deg = 0.0
    return w


@classifier("M098")
def _m098(tr, events):
    """How much C was lifted: it starts at rest on the table, so any increase in z comes from the wedge."""
    P = np.asarray(tr["positions"], float)
    k = _k(tr, "C")
    rise = float(np.max(P[:, k, 2]) - P[0, k, 2])
    return "C_lifted" if rise > 0.008 else "C_untouched"


@mechanism(
    mid="M099", bodies=2, group=G10,
    description="ball A hits the lying free roller B -> goes over it, or is stopped and sent back",
    observables=["C", "T", "D", "P"],
    outcomes=["cross_over", "blocked_back"],
    notes="the roller mass is fixed at 0.50 kg through rho, so the decision axis is purely geometric (radius = obstacle height only); crossing the roller the ball climbs along its surface (rolling, not flying)",
    axes={
        "r_roller": Axis(0.00125, 0.01169, unit="m", decision=True,
                         why="roller radius (obstacle height): blocked_back vs cross_over"),
        "v0": Axis(0.35, 0.60, unit="m/s",
                   why="ball speed (impact at 0.65-1.1 s; kinetic energy for crossing >= sqrt(2 g r_B))"),
        "m_ratio": Axis(0.50, 2.00, scale="log", unit="m_A/m_B",
                        why="mass ratio ball/roller (light rollers are pushed away, heavy ones act as fixed obstacles)"),
        "e_pair": Axis(0.21, 0.52, why="restitution (how far the ball bounces back when blocked)"),
    },
)
def m099(p, w: World):
    rB, hB = p["r_roller"], 0.16
    m_B = 0.50
    rho_B = m_B / (math.pi * rB * rB * hB)
    w.cylinder("B", 0.0, 0.0, r=rB, h=hB, mat="steel", e=p["e_pair"],
               lying=True, rho=rho_B, tint=TINT_B)
    rho_A = p["m_ratio"] * m_B / (4 / 3 * math.pi * R_BALL ** 3)
    w.ball("A", -0.44, 0.0, r=R_BALL, mat="steel", e=p["e_pair"], rho=rho_A,
           v=(p["v0"], 0.0, 0.0), tint=TINT_A)
    w.motion_axis_deg = 0.0
    return w


@classifier("M099")
def _m099(tr, events):
    """Uses two readings together: whether the direction of travel was reversed, and whether the ball passed the roller's
        initial position; both must hold for cross_over.
    """
    P = np.asarray(tr["positions"], float)
    ia, ib = _k(tr, "A"), _k(tr, "B")
    x_gate = float(P[0, ib, 0])
    passed = bool(np.max(P[:, ia, 0]) > x_gate + 0.5 * float(tr["char_size"][ib]))
    return "cross_over" if (passed and not _turned_back(tr, "A")) else "blocked_back"


@mechanism(
    mid="M100", bodies=2, group=G10,
    description="a short lying cylinder A rolls towards a movable low block B -> it climbs over B's edge, or is stopped and can only push it along",
    observables=["C", "T", "D", "P"],
    outcomes=["blocked_push", "cross_edge"],
    notes="unlike M099 the outcome is decided by kinetic energy (enough to pivot over an edge of fixed height); A is a short lying cylinder instead of a capsule",
    axes={
        "v0": Axis(0.50, 0.82, unit="m/s", decision=True,
                   why="initial speed of the short cylinder (blocked_push vs cross_edge)"),
        "h_block": Axis(0.010, 0.022, unit="m",
                        why="block height (edge height; shifts the crossing threshold)"),
        "m_ratio": Axis(0.20, 0.80, unit="m_B/m_A",
                        why="mass ratio block/cylinder (0.2-0.8: a lighter block would just be kicked away)"),
        "e_pair": Axis(0.21, 0.52, why="restitution (bounce off the edge)"),
    },
)
def m100(p, w: World):
    rA, hA = 0.030, 0.14
    m_A = 700.0 * math.pi * rA * rA * hA
    size = (0.05, 0.16, p["h_block"])
    rho_B = p["m_ratio"] * m_A / (size[0] * size[1] * size[2])
    w.box("B", 0.0, 0.0, size=size, mat="wood", e=p["e_pair"], rho=rho_B,
          tint=TINT_B)
    w.cylinder("A", -0.55, 0.0, r=rA, h=hA, mat="wood", e=p["e_pair"],
               lying=True, v=(p["v0"], 0.0, 0.0), tint=TINT_A)
    w.motion_axis_deg = 0.0
    return w


@classifier("M100")
def _m100(tr, events):
    """Crossing = the cylinder's centre was lifted by the edge (pivoting leaves a rise in z) and its direction was not
        reversed; pushing the block along leaves no such rise.
    """
    P = np.asarray(tr["positions"], float)
    ia = _k(tr, "A")
    rise = float(np.max(P[:, ia, 2]) - P[0, ia, 2])
    return "cross_edge" if (rise > 0.004 and not _turned_back(tr, "A")) else "blocked_push"
