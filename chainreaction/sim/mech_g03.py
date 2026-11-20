"""Mechanism group G03: M041-M060.

  V  friction differences and surface changes  M041-M050
  VI non-circular rolling, tumbling and spin geometry  M051-M060

Engine facts used here:
1. Contact friction is the maximum of the two geoms and the table / floor / ordinary props use table_mu = 0.02, so
   `mu=` of an object is the effective friction; rough ground must be a `w.patch()` (level with the table, no step).
2. Rolling resistance applies only to balls and lying cylinders (a = mu_r g, by material); boxes slide. Friction can be
   a continuous decision axis only for sliding objects; rolling resistance has only five discrete material levels.
3. Slip -> rolling (M047-M049): s = w0 R / v0, v_roll = (5 + 2s)/7 v0, slip duration t* = |v0 - w0 R| / (3.5 mu g);
   s=0 keeps 5/7, s=-1 3/7, s=+2 9/7 (the ball speeds up). On the 0.02 table the slip phase lasts 0.3-0.5 m.
4. An initial angular velocity does not make a box tumble (a base pressed on the table only wobbles), and a tilted start
   tumbles after only sqrt(h/g) ~ 0.15 s (main event too early). Tumbling mechanisms therefore slide first and trip on
   a low step (M052/M053/M058) or the ramp-foot edge (M054). Tripping criterion (angular momentum about the edge
   L = m v (h/2 - step_h)): tips over iff 0.5 L^2 / I_edge > m g (sqrt(w^2 + h^2) - h) / 2, I_edge / m = (w^2 + h^2)/3;
   the left side does not depend on size, the right side grows with it, so larger blocks are harder to tip.
   Static toppling criterion: tan(initial tilt) + mu > w/h.

Table budget 1.10 x 0.75 m: sliders on mu=0.02 from 0.55 m/s slide 0.77 m (initial speeds below 0.6); long pure rolling
uses wood/rubber. M043 never makes contact by design and M045/M046 start in contact (their main event is a change of
contact state).
"""

from __future__ import annotations

import math

import numpy as np

from .spec import Axis, classifier, mechanism
from .world import World

MU_R = {"steel": 0.006, "glass": 0.008, "nylon": 0.011, "wood": 0.014, "rubber": 0.020}


def _roll_omega(vx: float, r: float) -> tuple[float, float, float]:
    """Pure rolling angular velocity: rolling along +x -> w = (0, v/R, 0) (contact-point velocity 0, consistent with
        observe.motion_states).
    """
    return (0.0, vx / r, 0.0)


def _ramp_rest_z(w: World, *, cx, run, drop, at_x, half_h, d=1):
    """Centre-of-mass z of an object resting on a ramp surface: planes offset by t along the normal differ by t / cos(theta)
        vertically (balls and pitched boxes). Boxes on ramps also need `pitch_deg` = ramp angle.
    """
    ang = math.atan2(drop, run)
    return w.ramp_z(cx=cx, run=run, drop=drop, d=d, at_x=at_x) + half_h / math.cos(ang)


def _tilt_box_z(w: World, *, sx, sz, pitch_deg):
    """Centre-of-mass z of a box pitched by pitch_deg about y resting on one lower edge (avoids an initial overlap)."""
    ph = abs(math.radians(pitch_deg))
    return w.table_top_z + (sx / 2) * math.sin(ph) + (sz / 2) * math.cos(ph)


def _first_between(events, a, b):
    for e in events or []:
        if set(e["pair"]) == {a, b}:
            return e
    return None


def _vel_around(tr, name, frames, back=1, fwd=3):
    """Horizontal velocity of an object before and after a contact."""
    V = np.asarray(tr["lin_vel"], float)
    k = list(tr["names"]).index(name)
    i0, i1 = frames
    return V[max(0, i0 - back), k, :2], V[min(len(V) - 1, i1 + fwd), k, :2]


def _slip_at(tr, name, frame):
    """Tangential slip speed |u| of a ball's contact point in a frame (the reading for sliding vs rolling)."""
    V = np.asarray(tr["lin_vel"], float)
    W = np.asarray(tr["ang_vel"], float)
    cs = np.asarray(tr["char_size"], float)
    k = list(tr["names"]).index(name)
    i = max(0, min(len(V) - 1, frame))
    R = cs[k] / 2
    return float(math.hypot(V[i, k, 0] - W[i, k, 1] * R, V[i, k, 1] + W[i, k, 0] * R))


def _lead_swap_time(tr, a, b):
    """Time at which a overtakes b (x order inverted); None if it never does."""
    P = np.asarray(tr["positions"], float)
    names = list(tr["names"])
    d = P[:, names.index(a), 0] - P[:, names.index(b), 0]
    if d[0] >= 0:
        return None
    idx = np.nonzero(d > 0)[0]
    return None if idx.size == 0 else float(idx[0]) / float(tr["fps"])


def _upright_z(tr, name):
    """Vertical component of an object's local z axis over time: standing ~ +-1, lying ~ 0."""
    Q = np.asarray(tr["quaternions"], float)
    k = list(tr["names"]).index(name)
    return 1 - 2 * (Q[:, k, 1] ** 2 + Q[:, k, 2] ** 2)


@mechanism(
    mid="M041", bodies=2, group="V friction differences and surface changes",
    description="A and B slide in the same direction at the same speed, A with lower sliding friction -> A gradually catches up with B and hits it",
    observables=["C", "T", "O"],
    outcomes=["catch", "no_catch"],
    axes={
        "mu_A": Axis(0.012, 0.060, unit="μ", decision=True,
                     why="sliding friction of the trailing slider (effective mu): 0.012 slides 0.61 m and catches up, 0.060 only 0.12 m"),
        "mu_B": Axis(0.050, 0.090,
                     why="friction of the leading slider, above the middle of mu_A so that the friction difference is the cause"),
        "gap": Axis(0.10, 0.22, unit="m",
                    why="initial gap (keeps the catch-up after 0.8 s and within reach)"),
        "v0": Axis(0.30, 0.46, unit="m/s",
                   why="common initial speed"),
        "e_pair": Axis(0.21, 0.52, why="restitution (in-situ range, world.E_CURVE)"),
    },
)
def m041(p, w: World):
    sz = (0.075, 0.070, 0.026)
    xB = -0.06
    w.box("B", xB, 0.0, size=sz, mat="nylon", e=p["e_pair"],
          v=(p["v0"], 0, 0), mu=p["mu_B"], tint=1)
    w.box("A", xB - sz[0] - p["gap"], 0.0, size=sz, mat="nylon", e=p["e_pair"],
          v=(p["v0"], 0, 0), mu=p["mu_A"], tint=0)
    w.motion_axis_deg = 0.0
    return w


@classifier("M041")
def _m041(tr, events):
    return "catch" if _first_between(events, "A", "B") else "no_catch"


@mechanism(
    mid="M042", bodies=2, group="V friction differences and surface changes",
    description="A in front slides into a rough band and decelerates sharply -> B behind, which started slower, catches up and hits A",
    observables=["C", "T", "O"],
    outcomes=["catch", "no_catch"],
    notes="the rough band is a w.patch() (level with the table): sliding objects only feel the friction change; it only acts on sliding objects, so A and B are sliders",
    axes={
        "band_len": Axis(0.015, 0.075, unit="m", decision=True,
                         why="length of the rough band: 0.015 m lets A cross it and slide on (B cannot catch up), 0.075 m stops A in the band (B catches up)"),
        "mu_band": Axis(0.20, 0.45, unit="μ",
                        why="friction of the rough band (with the length it sets the boundary, which depends on mu_p L)"),
        "vA": Axis(0.42, 0.58, unit="m/s",
                   why="initial speed of the leading slider (energy entering the band)"),
        "dv": Axis(0.08, 0.18, unit="m/s",
                   why="how much slower B is than A (0 reduces to M041)"),
        "gap": Axis(0.08, 0.14, unit="m", why="initial gap (with dv keeps the collision after 0.8 s)"),
    },
)
def m042(p, w: World):
    sz = (0.075, 0.070, 0.026)
    xA = -0.10
    lead = 0.12
    xp = xA + sz[0] / 2 + lead + p["band_len"] / 2
    w.patch("rough", xp, 0.0, size_xy=(p["band_len"], 0.26), mu=p["mu_band"])
    w.box("A", xA, 0.0, size=sz, mat="wood", e=0.35, v=(p["vA"], 0, 0), mu=0.02, tint=1)
    w.box("B", xA - sz[0] - p["gap"], 0.0, size=sz, mat="nylon", e=0.35,
          v=(max(0.08, p["vA"] - p["dv"]), 0, 0), mu=0.02, tint=0)
    w.motion_axis_deg = 0.0
    return w


@classifier("M042")
def _m042(tr, events):
    return "catch" if _first_between(events, "A", "B") else "no_catch"


@mechanism(
    mid="M043", bodies=2, group="V friction differences and surface changes",
    description="A and B slide side by side in neighbouring lanes at the same speed; the friction difference lets A, which falls behind, overtake B without any contact",
    observables=["O", "T"],
    outcomes=["inverted", "kept_order", "contact"],
    notes="no contact by design; the main event is the order-inversion time",
    axes={
        "mu_B": Axis(0.020, 0.100, unit="μ", decision=True,
                     why="friction of the leading slider: 0.020 = equal, never overtaken; 0.100 = B slides only 0.08 m and A overtakes (boundary near 0.043)"),
        "d0": Axis(0.14, 0.30, unit="m",
                   why="initial lag of A (overtaking after 0.8 s and within A's total sliding distance)"),
        "dy": Axis(0.11, 0.20, unit="m",
                   why="lateral distance of the two lanes (> sum of half widths, so no contact)"),
        "v0": Axis(0.34, 0.46, unit="m/s", why="common initial speed"),
        "e_pair": Axis(0.21, 0.52, why="restitution (unused here, kept for uniform sampling)"),
    },
)
def m043(p, w: World):
    sz = (0.070, 0.065, 0.024)
    w.box("B", 0.0, +p["dy"] / 2, size=sz, mat="wood", e=p["e_pair"],
          v=(p["v0"], 0, 0), mu=p["mu_B"], tint=1)
    w.box("A", -p["d0"], -p["dy"] / 2, size=sz, mat="nylon", e=p["e_pair"],
          v=(p["v0"], 0, 0), mu=0.020, tint=0)
    w.motion_axis_deg = 0.0
    return w


@classifier("M043")
def _m043(tr, events):
    if events:
        return "contact"
    return "inverted" if _lead_swap_time(tr, "A", "B") is not None else "kept_order"


@mechanism(
    mid="M044", bodies=2, group="V friction differences and surface changes",
    description="A slides into a rough band and is stopped completely by friction -> B behind then hits the resting A",
    observables=["C", "T", "S"],
    outcomes=["hit_stopped", "hit_moving", "no_hit"],
    notes="the rough band is a w.patch(); unlike M042 the decision axis is the incoming speed (outcome: hits a resting A or never reaches it)",
    axes={
        "vA": Axis(0.30, 0.75, unit="m/s", decision=True,
                   why="initial speed of the leading slider: 0.30 stops A at the band entrance (B hits it), 0.75 carries A through the band beyond B's reach (boundary about 0.59)"),
        "band_len": Axis(0.045, 0.085, unit="m",
                         why="band length (moves the boundary speed)"),
        "mu_band": Axis(0.20, 0.32, unit="μ", why="band friction (moves the boundary speed)"),
        "vB": Axis(0.34, 0.46, unit="m/s",
                   why="initial speed of the trailing slider; its sliding distance v_B^2 / 0.392 is the reach"),
        "gap": Axis(0.10, 0.18, unit="m", why="initial gap (keeps the collision after 0.8 s)"),
    },
)
def m044(p, w: World):
    sz = (0.075, 0.070, 0.026)
    xA = -0.16
    lead = 0.14
    xp = xA + sz[0] / 2 + lead + p["band_len"] / 2
    w.patch("rough", xp, 0.0, size_xy=(p["band_len"], 0.26), mu=p["mu_band"])
    w.box("A", xA, 0.0, size=sz, mat="wood", e=0.35, v=(p["vA"], 0, 0), mu=0.02, tint=1)
    w.box("B", xA - sz[0] - p["gap"], 0.0, size=sz, mat="nylon", e=0.35,
          v=(p["vB"], 0, 0), mu=0.02, tint=0)
    w.motion_axis_deg = 0.0
    return w


@classifier("M044")
def _m044(tr, events):
    ev = _first_between(events, "A", "B")
    if ev is None:
        return "no_hit"
    a_before, _ = _vel_around(tr, "A", ev["frames"])
    return "hit_stopped" if float(np.linalg.norm(a_before)) < 0.02 else "hit_moving"


@mechanism(
    mid="M045", bodies=2, group="V friction differences and surface changes",
    description="A and B start touching and slide down together -> with low friction the front one slides away, with high friction it is pushed along by the one behind",
    observables=["C", "S", "T"],
    outcomes=["separate", "stay_in_contact"],
    notes="starts in contact; the main event is the end of the contact (separation)",
    axes={
        "mu_front": Axis(0.012, 0.100, unit="μ", decision=True,
                         why="friction of the leading ball: the boundary (2/7) tan(theta) lies between 0.020 and 0.050 for all slopes"),
        "slope_deg": Axis(4.0, 10.0, unit="deg",
                          why="slope angle (4-10 deg)"),
        "mu_rear": Axis(0.20, 0.40,
                        why="friction of the trailing ball, in the pure-rolling regime (well above (2/7) tan(theta))"),
        "m_ratio": Axis(0.50, 2.00, scale="log",
                        why="mass ratio (how hard the trailing ball pushes)"),
        "e_pair": Axis(0.21, 0.52, why="restitution"),
    },
)
def m045(p, w: World):
    w.table_mu_r = 0.030
    r = 0.030
    run, cx = 0.42, 0.0
    drop = run * math.tan(math.radians(p["slope_deg"]))
    w.ramp("slope", cx, 0.0, run=run, drop=drop, width=0.20, d=1,
           mat="wood", mu=0.010)
    xF = cx - run / 2 + 0.10
    xR = xF - 2 * r
    for nm, x, mu, rho, tint in (("F", xF, p["mu_front"], 7850.0, 1),
                                 ("R", xR, p["mu_rear"], 7850.0 * p["m_ratio"], 0)):
        w.ball(nm, x, 0.0, r=r, mat="steel", e=p["e_pair"], mu=mu, rho=rho, tint=tint,
               z=_ramp_rest_z(w, cx=cx, run=run, drop=drop, at_x=x, half_h=r))
    w.motion_axis_deg = 0.0
    return w


@classifier("M045")
def _m045(tr, events):
    """Reads whether the contact breaks, not the final distance (balls stopped at the ramp foot drift apart a few
        centimetres even if they stayed together).
    """
    P = np.asarray(tr["positions"], float)
    ev = _first_between(events, "F", "R")
    if ev is None:
        return "separate"
    i1 = ev["frames"][1]
    if i1 >= len(P) - 3:
        return "stay_in_contact"
    ka, kb = list(tr["names"]).index("F"), list(tr["names"]).index("R")
    d_end = float(abs(P[i1, ka, 0] - P[i1, kb, 0]))
    d_last = float(abs(P[-1, ka, 0] - P[-1, kb, 0]))
    return "separate" if (d_last - d_end) > 0.020 else "stay_in_contact"


@mechanism(
    mid="M046", bodies=2, group="V friction differences and surface changes",
    description="A rides on B as both slide down a slope -> on a shallow slope A stays put relative to B, on a steep enough slope A starts to slide on B",
    observables=["S", "D", "T"],
    outcomes=["breakaway", "rides_along"],
    notes="starts in contact; both blocks lie on the ramp with pitch_deg",
    axes={
        "slope_deg": Axis(0.75, 9.5625, unit="deg", decision=True,
                          why="slope angle: the boundary atan(mu_AB) = 16.7 deg is mid-axis (breakaway vs rides_along)"),
        "mu_AB": Axis(0.22, 0.45,
                      why="friction between A and B (the maximum, set by A); shifts the boundary slope"),
        "mu_Bg": Axis(0.025, 0.060,
                      why="friction between B and the ramp, well below mu_AB so that B does not stop first"),
        "m_ratio": Axis(0.30, 1.20, scale="log",
                        why="mass ratio of the upper to the lower block (density)"),
        "e_pair": Axis(0.21, 0.52, why="restitution"),
    },
)
def m046(p, w: World):
    run, cx = 0.34, 0.0
    th = p["slope_deg"]
    drop = run * math.tan(math.radians(th))
    w.ramp("slope", cx, 0.0, run=run, drop=drop, width=0.22, d=1, mat="wood")
    xb = cx - run / 2 + 0.09
    hB, hA = 0.030, 0.028
    zb = _ramp_rest_z(w, cx=cx, run=run, drop=drop, at_x=xb, half_h=hB / 2)
    w.box("B", xb, 0.0, size=(0.14, 0.10, hB), mat="nylon", e=p["e_pair"],
          mu=p["mu_Bg"], pitch_deg=th, z=zb, tint=0)
    w.box("A", xb, 0.0, size=(0.055, 0.055, hA), mat="wood", e=p["e_pair"],
          mu=p["mu_AB"], pitch_deg=th, rho=700.0 * p["m_ratio"], tint=1,
          z=zb + (hB + hA) / 2 / math.cos(math.radians(th)))
    w.motion_axis_deg = 0.0
    return w


@classifier("M046")
def _m046(tr, events):
    """Reads the displacement of A relative to B (absolute displacements grow with the slope even without breakaway)."""
    P = np.asarray(tr["positions"], float)
    names = list(tr["names"])
    rel = P[:, names.index("A"), :2] - P[:, names.index("B"), :2]
    drift = float(np.linalg.norm(rel - rel[0], axis=1).max())
    return "breakaway" if drift > 0.012 else "rides_along"


@mechanism(
    mid="M047", bodies=2, group="V friction differences and surface changes",
    description="A starts in pure translation (skidding) -> a rough band on the way locks it into pure rolling -> it hits B while skidding or while rolling",
    observables=["S", "C", "T"],
    outcomes=["hit_sliding", "hit_rolling", "no_hit"],
    notes="the specification asked for roll -> slip when entering a low-friction zone, which is impossible here (0.02 is the global minimum and a rolling ball needs no friction); this is the reverse surface change slip -> roll, with the same readings",
    axes={
        "band_x": Axis(0.04, 0.40, unit="m", decision=True,
                       why="distance from A's start to the front of the rough band: shorter than B's distance locks A into rolling before the hit (hit_rolling), longer leaves A still sliding (hit_sliding)"),
        "dist": Axis(0.26, 0.34, unit="m",
                     why="distance of B (also the position of the boundary)"),
        "v0": Axis(0.34, 0.46, unit="m/s",
                   why="initial speed of A (slip distance ~ v0^2)"),
        "mu_band": Axis(0.25, 0.50, unit="μ",
                        why="band friction (the band locks the ball into rolling within 2.5 cm, much shorter than the 0.10 m band)"),
        "m_ratio": Axis(0.40, 2.50, scale="log", why="mass ratio (how fast B is pushed away)"),
    },
)
def m047(p, w: World):
    r = 0.030
    x0 = -0.20
    band = 0.10
    w.patch("rough", x0 + p["band_x"] + band / 2, 0.0, size_xy=(band, 0.24),
            mu=p["mu_band"])
    w.ball("A", x0, 0.0, r=r, mat="steel", e=0.36, mu=0.02,
           v=(p["v0"], 0, 0), omega=(0, 0, 0), tint=0)
    w.ball("B", x0 + p["dist"], 0.0, r=r, mat="wood", e=0.36, mu=0.30,
           rho=700.0 * p["m_ratio"], tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M047")
def _m047(tr, events):
    """Criterion: slip speed of A's contact point in the frame before the contact (the state in which the contact happens);
        post-contact speeds of sliding and rolling balls differ too little.
    """
    ev = _first_between(events, "A", "B")
    if ev is None:
        return "no_hit"
    return "hit_sliding" if _slip_at(tr, "A", ev["frames"][0] - 1) > 0.02 else "hit_rolling"


@mechanism(
    mid="M048", bodies=2, group="V friction differences and surface changes",
    description="A starts with backspin -> friction turns it into pure rolling with only part of its speed left -> does it reach the resting B ahead",
    observables=["S", "C", "D"],
    outcomes=["reach", "stall_short"],
    axes={
        #   s=-1.2 -> 0.37·v0   s=0 -> 0.71·v0   s=+1.0 -> 1.00·v0
        "spin_ratio": Axis(-1.2, 1.0, unit="ωR/v", decision=True,
                           why="initial spin ratio: -1.2 = strong backspin (friction cuts the speed to 37%), +1.0 = rolling start (no loss); the boundary of reaching B lies near -0.1"),
        "v0": Axis(0.30, 0.42, unit="m/s",
                   why="initial speed of A (rubber ball so that it stays on the table)"),
        "mu_A": Axis(0.06, 0.20,
                     why="sliding friction of A: only how fast the slip ends (t* ~ 1/mu), not v_roll"),
        "dist": Axis(0.16, 0.26, unit="m",
                     why="distance of B (contact after 0.8 s)"),
        "e_pair": Axis(0.21, 0.52, why="restitution"),
    },
)
def m048(p, w: World):
    r = 0.030
    w0 = p["spin_ratio"] * p["v0"] / r      # ω0 = s·v0/R
    w.ball("A", -0.14, 0.0, r=r, mat="rubber", e=p["e_pair"], mu=p["mu_A"],
           v=(p["v0"], 0, 0), omega=(0.0, w0, 0.0), tint=0)
    w.ball("B", -0.14 + p["dist"], 0.0, r=r, mat="wood", e=p["e_pair"], mu=0.30, tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M048")
def _m048(tr, events):
    return "reach" if _first_between(events, "A", "B") else "stall_short"


@mechanism(
    mid="M049", bodies=2, group="V friction differences and surface changes",
    description="A starts with overspin (omega R > v) -> friction turns spin into translation and A speeds up -> it catches up with B ahead",
    observables=["S", "C", "T"],
    outcomes=["catch", "no_catch"],
    axes={
        "spin_ratio": Axis(1.0, 3.2, unit="ωR/v", decision=True,
                           why="over-spin ratio: 1.0 = pure rolling (no speed-up, never catches up), 3.2 = speed grows to 1.63x (always catches up); boundary 2.19"),
        "v0": Axis(0.16, 0.26, unit="m/s",
                   why="initial speed of A, deliberately below B's"),
        "vB_ratio": Axis(0.80, 1.05,
                         why="B's initial speed relative to A"),
        "mu_A": Axis(0.06, 0.20,
                     why="sliding friction of A: how fast spin is converted, not the final speed"),
        "gap": Axis(0.08, 0.16, unit="m", why="initial gap (catch-up after 0.8 s)"),
    },
)
def m049(p, w: World):
    r, e = 0.030, 0.36
    vB = p["v0"] * p["vB_ratio"]
    w.ball("A", -0.18, 0.0, r=r, mat="rubber", e=e, mu=p["mu_A"],
           v=(p["v0"], 0, 0), omega=(0.0, p["spin_ratio"] * p["v0"] / r, 0.0), tint=0)
    w.ball("B", -0.18 + 2 * r + p["gap"], 0.0, r=r, mat="rubber", e=e, mu=0.30,
           v=(vB, 0, 0), omega=_roll_omega(vB, r), tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M049")
def _m049(tr, events):
    return "catch" if _first_between(events, "A", "B") else "no_catch"


@mechanism(
    mid="M050", bodies=2, group="V friction differences and surface changes",
    description="only the +y half of the sliding block A rests on a rough band -> unequal friction on the two sides creates a yaw torque -> the front corner swings out and hits or misses B",
    observables=["D", "C", "T"],
    outcomes=["hit", "graze", "miss"],
    notes="the rough band (w.patch(), level with the table) covers the +y half along the motion, so a slider straddling its edge gets a yaw torque; it acts only on sliding objects, so A is a slider",
    axes={
        "y_off": Axis(-0.045, 0.005, unit="m", decision=True,
                      why="lateral position of the slider centre relative to the band edge: -0.045 = fully on the smooth table (straight, misses), 0 = half on the band (largest yaw)"),
        "mu_band": Axis(0.06, 0.16, unit="μ",
                        why="band friction (sets yaw torque and deceleration)"),
        "v0": Axis(0.42, 0.60, unit="m/s", why="initial speed (sliding distance and accumulated yaw)"),
        "y_B": Axis(0.045, 0.075, unit="m",
                    why="lateral position of B on the rough side (straight sliders reach +0.030 at their edge, 15 deg of yaw swings the front corner to 0.045)"),
        "x_B": Axis(0.16, 0.26, unit="m", why="longitudinal distance of B (meeting after 0.8 s)"),
    },
)
def m050(p, w: World):
    sz = (0.085, 0.060, 0.024)
    x0 = -0.18
    band_y0 = -p["y_off"]
    w.patch("rough", x0 + 0.20, band_y0 + 0.13, size_xy=(0.44, 0.26), mu=p["mu_band"])
    w.box("A", x0, 0.0, size=sz, mat="nylon", e=0.35, v=(p["v0"], 0, 0), mu=0.02, tint=0)
    w.ball("B", x0 + p["x_B"], p["y_B"], r=0.028, mat="wood", e=0.35, mu=0.30, tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M050")
def _m050(tr, events):
    """Three classes by how much B is changed by the contact (B starts at rest); A's final lateral shift cannot tell a graze
        from a hit.
    """
    ev = _first_between(events, "A", "B")
    if ev is None:
        return "miss"
    _, b_after = _vel_around(tr, "B", ev["frames"])
    sp = float(np.linalg.norm(b_after))
    return "hit" if sp > 0.10 else ("graze" if sp > 0.02 else "miss")


def _cyl_rest_z(w: World, *, r, h, tilt_deg, standing):
    """Centre-of-mass z of a tilted cylinder resting on an end rim or its side: the lowest point relative to the centre is
        -(h/2)|a_z| - r sqrt(1 - a_z^2) with a_z the vertical component of the axis (cos(tilt) standing, -sin(tilt) lying).
    """
    t = math.radians(tilt_deg)
    az = math.cos(t) if standing else math.sin(t)
    return w.table_top_z + (h / 2) * abs(az) + r * math.sqrt(max(0.0, 1 - az * az))


def _quat_x(theta):
    """Quaternion of a rotation by theta (radians) about x."""
    return (math.cos(theta / 2), math.sin(theta / 2), 0.0, 0.0)


def _quat_y(theta):
    return (math.cos(theta / 2), 0.0, math.sin(theta / 2), 0.0)


@mechanism(
    mid="M051", bodies=2, group="VI non-round rolling, tumbling and spin geometry",
    description="a ball and a lying cylinder are released at rest on the same ramp -> the ball, with the smaller moment of inertia, accelerates faster -> it catches up with the cylinder or the order is kept",
    observables=["O", "C", "T"],
    outcomes=["catch", "keep_order"],
    notes="I/(mR^2) is 0.4 (ball) vs 0.5 (cylinder): only 7% difference in ramp acceleration, so the decision axis is the initial spacing with a small range",
    axes={
        "gap": Axis(0.09758, 0.17525, unit="m", decision=True,
                    why="initial lag of the ball behind the cylinder: 0.004 m catches up on the ramp (about 0.9 s), larger lags cannot be made up within 3.2 s (catch vs keep_order)"),
        "slope_deg": Axis(2.0, 3.4, unit="deg",
                          why="slope angle (finish the ramp within 1.5 s, stay on the table)"),
        "r_ratio": Axis(0.85, 1.15,
                        why="cylinder radius relative to the ball radius (rolling acceleration does not depend on radius; diversity only)"),
        "cyl_len": Axis(0.055, 0.090, unit="m",
                        why="cylinder length (only the length of the contact line)"),
        "e_pair": Axis(0.21, 0.52, why="restitution"),
    },
)
def m051(p, w: World):
    r = 0.030
    run, cx = 0.24, -0.24
    drop = run * math.tan(math.radians(p["slope_deg"]))
    w.ramp("slope", cx, 0.0, run=run, drop=drop, width=0.20, d=1, mat="wood")
    rc = r * p["r_ratio"]
    xc = cx + run / 2 - 0.04
    w.cylinder("C", xc, 0.0, r=rc, h=p["cyl_len"], mat="rubber", e=p["e_pair"],
               lying=True, mu=0.35, tint=1,
               z=_ramp_rest_z(w, cx=cx, run=run, drop=drop, at_x=xc, half_h=rc))
    xb = xc - (r + rc) - p["gap"]
    w.ball("B", xb, 0.0, r=r, mat="rubber", e=p["e_pair"], mu=0.35, tint=0,
           z=_ramp_rest_z(w, cx=cx, run=run, drop=drop, at_x=xb, half_h=r))
    w.motion_axis_deg = 0.0
    return w


@classifier("M051")
def _m051(tr, events):
    return "catch" if _first_between(events, "B", "C") else "keep_order"


@mechanism(
    mid="M052", bodies=2, group="VI non-round rolling, tumbling and spin geometry",
    description="a flat prism A slides on a smooth table -> its bottom edge catches on a low step -> a small block tips right over and reaches the slowly rolling B ahead, a large one is just stopped",
    observables=["T", "C", "O"],
    outcomes=["tumble_reach", "settle_short"],
    notes="driven by sliding first and tripping on a step (an initial angular velocity only wobbles the block, an initial tilt tumbles too early); the prism is a box (near-square prisms are too stable to tumble)",
    axes={
        "a_side": Axis(0.018, 0.050, unit="m", decision=True,
                       why="base width of the block (height scaled by the aspect ratio): the barrier grows with size while the step adds a size-independent rotational energy, so small blocks tip over and large ones are stopped (boundary about 0.029, monotonic)"),
        "aspect": Axis(2.2, 2.8, unit="h/w",
                       why="aspect ratio (shifts the decision boundary; below 2.2 blocks do not tumble)"),
        "v0": Axis(0.48, 0.58, unit="m/s",
                   why="initial speed (speed left at the step and run-up time)"),
        "approach": Axis(0.34, 0.44, unit="m",
                         why="run-up distance (puts the main event into 0.8-3.2 s: the step is hit at 0.66-1.22 s)"),
        "vB": Axis(0.04, 0.12, unit="m/s",
                   why="initial speed of B (rubber, rolls only a few centimetres)"),
    },
)
def m052(p, w: World):
    wd = p["a_side"]
    h = wd * p["aspect"]
    step_h = 0.005
    x0 = -0.30
    x_step = x0 + wd / 2 + p["approach"]
    w.step("kerb", x_step + 0.006, 0.0, size=(0.012, 0.20, step_h), mat="wood")
    w.box("A", x0, 0.0, size=(wd, 0.070, h), mat="nylon", e=0.30, mu=0.02,
          v=(p["v0"], 0, 0), tint=0)
    w.ball("B", x_step + 0.55 * h + 0.012 + 0.028, 0.0, r=0.028,
           mat="rubber", e=0.30, mu=0.30, v=(p["vB"], 0, 0),
           omega=_roll_omega(p["vB"], 0.028), tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M052")
def _m052(tr, events):
    """Reads whether the pose tipped over (local z axis towards horizontal), not only whether B was touched."""
    return "tumble_reach" if float(np.abs(_upright_z(tr, "A")).min()) < 0.45 else "settle_short"


@mechanism(
    mid="M053", bodies=2, group="VI non-round rolling, tumbling and spin geometry",
    description="a prism A with rectangular cross-section slides and its bottom edge catches on a low step -> the larger the aspect ratio, the more easily it tips over and reaches B; closer to square it is just stopped",
    observables=["T", "C", "O"],
    outcomes=["tumble_reach", "settle_short"],
    notes="the specification asked for an ellipsoid; approximated by a rectangular prism (rolling radius varying with phase, in four discrete steps), driven by sliding and tripping on a step",
    axes={
        "ratio": Axis(1.9, 3.3, unit="b/a", decision=True,
                      why="cross-section aspect ratio (boundary 2.45-2.73 over the a axis; a longer major axis brings the centre of mass closer to the unstable standing phase)"),
        "a_side": Axis(0.024, 0.032, unit="m",
                       why="short side a of the cross section (shifts the boundary ratio)"),
        "v0": Axis(0.48, 0.58, unit="m/s",
                   why="initial speed (speed left at the step and run-up time)"),
        "approach": Axis(0.34, 0.44, unit="m",
                         why="run-up distance (puts the main event into 0.8-3.2 s)"),
        "step_h": Axis(0.004, 0.008, unit="m",
                       why="step height (much smaller than the block width: tripping, not climbing; shortens the lever arm by step_h)"),
    },
)
def m053(p, w: World):
    a = p["a_side"]
    b = a * p["ratio"]
    x0 = -0.30
    x_step = x0 + a / 2 + p["approach"]
    w.step("kerb", x_step + 0.006, 0.0, size=(0.012, 0.20, p["step_h"]), mat="wood")
    w.box("A", x0, 0.0, size=(a, 0.070, b), mat="nylon", e=0.30, mu=0.02,
          v=(p["v0"], 0, 0), tint=0)
    w.ball("B", x_step + 0.60 * b + 0.012 + 0.028, 0.0, r=0.028,
           mat="wood", e=0.30, mu=0.30, tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M053")
def _m053(tr, events):
    return "tumble_reach" if float(np.abs(_upright_z(tr, "A")).min()) < 0.45 else "settle_short"


@mechanism(
    mid="M054", bodies=2, group="VI non-round rolling, tumbling and spin geometry",
    description="a prism with off-center cross-section slides down a ramp from rest -> the steeper the ramp, the faster at the foot -> it trips over the edge at the foot and lands on B, or just slides onto the flat and stops",
    observables=["T", "C", "O"],
    outcomes=["tumble_down", "slide_and_stop"],
    notes="the specification asked for an off-centre disc; approximated by a prism that slides down a ramp within its static stability range (tan(theta) < w/h) and trips over the ramp-foot edge; it tips only once (a second tip would need tan(theta) > h/w)",
    axes={
        "slope_deg": Axis(8.0, 18.0, unit="deg", decision=True,
                          why="slope angle: 8 deg reaches the foot at 0.26 m/s and slides onto the flat, 18 deg at 0.38 m/s and trips (boundary 13.5 deg; below atan(w/h) = 21 deg so the block is statically stable on the ramp)"),
        "mu_ratio": Axis(0.88, 0.96, unit="μ/tanθ",
                         why="friction margin: the block's mu is this multiple of tan(theta) (just below 1: slides slowly, net acceleration 0.1-0.3 m/s^2, run-up 1.4-2.4 s)"),
        "a_side": Axis(0.028, 0.040, unit="m",
                       why="short side of the cross section (w in the trip criterion; shifts the boundary slope 11.9-15.1 deg)"),
        "aspect": Axis(2.0, 2.6, unit="h/w",
                       why="aspect ratio (static stability limit atan(w/h) above the slope range)"),
        "gap": Axis(0.004, 0.020, unit="m",
                    why="margin from the ramp foot to B (tripped blocks always land on B, non-tripped ones never reach it)"),
    },
)
def m054(p, w: World):
    a = p["a_side"]
    b = a * p["aspect"]
    th = p["slope_deg"]
    run, cx = 0.32, -0.18
    drop = run * math.tan(math.radians(th))
    w.ramp("slope", cx, 0.0, run=run, drop=drop, width=0.20, d=1, mat="wood")
    xa = cx - run / 2 + 0.02
    w.box("A", xa, 0.0, size=(a, 0.070, b), mat="nylon", e=0.30,
          mu=p["mu_ratio"] * math.tan(math.radians(th)), pitch_deg=th, tint=0,
          z=_ramp_rest_z(w, cx=cx, run=run, drop=drop, at_x=xa, half_h=b / 2))
    x_foot = cx + run / 2
    w.ball("B", x_foot + 0.55 * b + p["gap"] + 0.028, 0.0, r=0.028,
           mat="wood", e=0.30, mu=0.30, tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M054")
def _m054(tr, events):
    """Reads whether the block tripped from its pose, not whether it touched B."""
    return "tumble_down" if float(np.abs(_upright_z(tr, "A")).min()) < 0.45 else "slide_and_stop"


@mechanism(
    mid="M055", bodies=2, group="VI non-round rolling, tumbling and spin geometry",
    description="an upright cylinder A is pushed off with a slight forward tilt -> a tall thin one falls over, rolls on its side and hits B, a short wide one stays upright, slides and soon stops",
    observables=["S", "C", "T"],
    outcomes=["topple_and_roll", "stay_upright"],
    notes="the specification asked for a capsule; a cylinder is used (same end-contact -> side-rolling switch); rolling resistance is registered from the initial shape, so after falling over it rolls without resistance: low initial speed and a long free run keep it on the table",
    axes={
        "aspect": Axis(1.4, 3.4, unit="h/2r", decision=True,
                       why="aspect ratio (length / diameter): 1.4 stays upright and slides 3 cm, 3.4 falls and rolls on its side (boundary 2.04)"),
        "tilt_deg": Axis(4.0, 12.0, unit="deg",
                         why="initial forward tilt (adds to mu in the toppling criterion; with 0 neither shape falls)"),
        "mu_A": Axis(0.28, 0.45,
                     why="cylinder-table friction (also how far an upright cylinder slides)"),
        "v0": Axis(0.24, 0.40, unit="m/s",
                   why="initial speed (at most 0.40 to stay on the table)"),
        "dist": Axis(0.13, 0.22, unit="m",
                     why="distance of B (contact after 0.8 s)"),
    },
)
def m055(p, w: World):
    rc = 0.025
    h = p["aspect"] * 2 * rc
    x0 = -0.34
    w.cylinder("A", x0, 0.0, r=rc, h=h, mat="nylon", e=0.30, mu=p["mu_A"],
               lying=False, v=(p["v0"], 0, 0), tint=0,
               z=_cyl_rest_z(w, r=rc, h=h, tilt_deg=p["tilt_deg"], standing=True))
    w.bodies[-1].quat = _quat_y(math.radians(p["tilt_deg"]))
    w.ball("B", x0 + p["dist"], 0.0, r=0.028, mat="wood", e=0.30, mu=0.30, tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M055")
def _m055(tr, events):
    """Reads whether the cylinder fell over from its pose (axis from vertical to horizontal), not whether it touched B."""
    return "topple_and_roll" if float(np.abs(_upright_z(tr, "A")).min()) < 0.45 else "stay_upright"


@mechanism(
    mid="M056", bodies=2, group="VI non-round rolling, tumbling and spin geometry",
    description="a slender rod A translates while spinning about the vertical axis -> both ends sweep the neighbouring lane periodically -> they hit or miss B there",
    observables=["C", "D", "T"],
    outcomes=["swept", "missed"],
    notes="the specification asked for a rigid dumbbell; approximated by a slender bar (same sweep radius and period); spinning about the vertical axis needs no tilt",
    axes={
        "bar_len": Axis(0.07, 0.20, unit="m", decision=True,
                        why="bar length: boundary L = 2 (|y_B| - r_B) (0.144 for y_B = 0.10)"),
        "y_B": Axis(0.075, 0.125, unit="m",
                    why="lateral distance of B's lane (with the bar length sets the boundary)"),
        "omega_z": Axis(6.0, 11.0, unit="rad/s",
                        why="spin about the vertical axis (spin damping 10 rad/s^2: number of sweeps)"),
        "v0": Axis(0.26, 0.40, unit="m/s",
                   why="translation speed (when the bar reaches B's x)"),
        "x_B": Axis(0.16, 0.26, unit="m", why="longitudinal position of B"),
    },
)
def m056(p, w: World):
    L = p["bar_len"]
    x0 = -0.16
    w.box("A", x0, 0.0, size=(0.026, L, 0.022), mat="nylon", e=0.32, mu=0.02,
          v=(p["v0"], 0, 0), omega=(0.0, 0.0, p["omega_z"]), tint=0)
    w.ball("B", x0 + p["x_B"], -p["y_B"], r=0.028, mat="wood", e=0.32, mu=0.30, tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M056")
def _m056(tr, events):
    """Reads the speed given to B (from rest), not A's final orientation."""
    ev = _first_between(events, "A", "B")
    if ev is None:
        return "missed"
    _, b_after = _vel_around(tr, "B", ev["frames"])
    return "swept" if float(np.linalg.norm(b_after)) > 0.02 else "missed"


@mechanism(
    mid="M057", bodies=2, group="VI non-round rolling, tumbling and spin geometry",
    description="cylinder A has one end on a thin pad, so the two ends roll with different radii -> it veers along an arc -> hits or misses B ahead to the side",
    observables=["D", "C", "T"],
    outcomes=["hit", "graze", "miss"],
    notes="the specification asked for a cone; a cylinder raised on one end gives an equivalent cone angle atan(dh / (L/2)) and path radius r / tan(alpha); the tilted initial pose is given directly",
    axes={
        "pad_h": Axis(0.0005, 0.0050, unit="m", decision=True,
                      why="thickness of the shim (near straight and missing B at the low end, drifting 0.19 m sideways and hitting B at the high end)"),
        "v0": Axis(0.28, 0.40, unit="m/s",
                   why="initial speed (wood, stays on the table)"),
        "cyl_len": Axis(0.085, 0.115, unit="m",
                        why="cylinder length L (the cone angle is inversely proportional to it)"),
        "y_B": Axis(-0.14, -0.07, unit="m", why="lateral offset of B (with the drift sets the boundary)"),
        "x_B": Axis(0.24, 0.34, unit="m", why="longitudinal distance of B (meeting after 0.8 s)"),
    },
)
def m057(p, w: World):
    r = 0.030
    L = p["cyl_len"]
    x0 = -0.18
    alpha = math.atan2(p["pad_h"], L / 2)
    w.step("pad", x0 + 0.14, +0.11, size=(0.32, 0.22, p["pad_h"]), mat="wood")
    w.cylinder("A", x0, 0.0, r=r, h=L, mat="wood", e=0.32, mu=0.30,
               lying=True, v=(p["v0"], 0, 0), omega=_roll_omega(p["v0"], r), tint=0,
               z=_cyl_rest_z(w, r=r, h=L, tilt_deg=math.degrees(alpha), standing=False))
    w.bodies[-1].quat = _quat_x(math.pi / 2 + alpha)
    w.ball("B", x0 + p["x_B"], p["y_B"], r=0.028, mat="wood", e=0.32, mu=0.30, tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M057")
def _m057(tr, events):
    ev = _first_between(events, "A", "B")
    if ev is None:
        return "miss"
    _, b_after = _vel_around(tr, "B", ev["frames"])
    sp = float(np.linalg.norm(b_after))
    return "hit" if sp > 0.10 else ("graze" if sp > 0.02 else "miss")


@mechanism(
    mid="M058", bodies=2, group="VI non-round rolling, tumbling and spin geometry",
    description="cuboid A slides on a smooth table -> its bottom hits a low step -> with enough speed it tips over the edge onto B, otherwise it rocks back",
    observables=["T", "C", "S"],
    outcomes=["full_tumble", "rock_back"],
    notes="triggered by a step: Coulomb friction is speed-independent, so only an impulsive event (hitting the step) brings the speed into the criterion 0.5 v^2 >= k g dz",
    axes={
        "v0": Axis(0.30, 0.65, unit="m/s", decision=True,
                   why="initial speed: 0.30 rocks back at the step, 0.65 tips over (boundary 0.45)"),
        "approach": Axis(0.18, 0.30, unit="m",
                         why="sliding distance to the step (contact after 0.8 s; shifts the boundary)"),
        "step_h": Axis(0.004, 0.009, unit="m",
                       why="step height (much smaller than the block width; too low and the block slides over it)"),
        "aspect": Axis(2.0, 2.8, unit="h/w",
                       why="aspect ratio (shifts the boundary; below 2 blocks only stop)"),
        "gap": Axis(0.004, 0.020, unit="m",
                    why="margin from the step to B (tipped blocks reach B, rocking ones never)"),
    },
)
def m058(p, w: World):
    wd = 0.038
    h = wd * p["aspect"]
    x0 = -0.26
    x_step = x0 + wd / 2 + p["approach"]
    w.step("kerb", x_step + 0.006, 0.0, size=(0.012, 0.20, p["step_h"]), mat="wood")
    w.box("A", x0, 0.0, size=(wd, 0.075, h), mat="nylon", e=0.30, mu=0.02,
          v=(p["v0"], 0, 0), tint=0)
    w.ball("B", x_step + 0.60 * h + p["gap"] + 0.028, 0.0, r=0.028,
           mat="wood", e=0.30, mu=0.30, tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M058")
def _m058(tr, events):
    """Reads whether the block tipped over from its pose, not whether it touched B."""
    return "full_tumble" if float(np.abs(_upright_z(tr, "A")).min()) < 0.45 else "rock_back"


@mechanism(
    mid="M059", bodies=2, group="VI non-round rolling, tumbling and spin geometry",
    description="cylinder A rushes obliquely between two rails -> its ends knock against the rails in turn and it is straightened -> the speed left afterwards decides whether it reaches B",
    observables=["D", "C", "T"],
    outcomes=["aligned_hit", "stalled"],
    notes="the specification asked for a cylinder with a skewed axis entering a V groove; the cylinder enters with a skewed velocity instead (an axial velocity component) and is straightened by hitting the rails",
    axes={
        "yaw_deg": Axis(4.0, 30.0, unit="deg", decision=True,
                        why="incidence angle (sin^2 psi of the energy is absorbed by the rails; boundary about 19 deg)"),
        "v0": Axis(0.32, 0.46, unit="m/s",
                   why="incoming speed (rubber, stays on the table)"),
        "channel": Axis(0.135, 0.175, unit="m",
                        why="clear width between the rails (wider than the 0.10 m cylinder)"),
        "dist": Axis(0.24, 0.34, unit="m",
                     why="distance of B from the start"),
        "e_pair": Axis(0.21, 0.52, why="restitution of the rail contacts"),
    },
)
def m059(p, w: World):
    r, L = 0.030, 0.10
    x0 = -0.20
    half = p["channel"] / 2
    for nm, sgn in (("rail_p", +1.0), ("rail_n", -1.0)):
        w.step(nm, x0 + 0.16, sgn * (half + 0.007), size=(0.34, 0.014, 0.022), mat="wood")
    ang = math.radians(p["yaw_deg"])
    w.cylinder("A", x0, 0.0, r=r, h=L, mat="rubber", e=p["e_pair"], mu=0.30,
               lying=True, tint=0,
               v=(p["v0"] * math.cos(ang), p["v0"] * math.sin(ang), 0.0),
               omega=_roll_omega(p["v0"] * math.cos(ang), r))
    w.ball("B", x0 + p["dist"], 0.0, r=0.028, mat="wood", e=p["e_pair"], mu=0.30, tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M059")
def _m059(tr, events):
    return "aligned_hit" if _first_between(events, "A", "B") else "stalled"


@mechanism(
    mid="M060", bodies=2, group="VI non-round rolling, tumbling and spin geometry",
    description="a thin disc A rolls upright on its rim -> the larger the initial tilt, the earlier it becomes unstable -> it falls onto B before B's line, or keeps rolling upright past it",
    observables=["T", "D", "C"],
    outcomes=["falls_onto_B", "rolls_past"],
    notes="a thin disc on its rim has a stability margin of atan((h/2)/r) (7.2 deg for r=0.0475, h=0.012): smaller tilts right themselves, larger ones fall over",
    waive_gates={"G4_unexplained_turn": "a thin disc rolls upright; the arc caused by its initial tilt is exactly what this mechanism tests"},
axes={
        "tilt_deg": Axis(1.0, 12.0, unit="deg", decision=True,
                         why="initial tilt: the boundary is the disc's stability margin (6.2-8.5 deg over the radius axis); 1 deg rolls upright past B, 12 deg falls over onto B"),
        "v0": Axis(0.26, 0.40, unit="m/s",
                   why="forward speed (where the disc falls)"),
        "r_disc": Axis(0.040, 0.055, unit="m",
                       why="disc radius (shifts the stability margin; lateral reach when falling)"),
        "y_B": Axis(-0.085, -0.050, unit="m",
                    why="lateral position of B on the falling side"),
        "x_B": Axis(0.14, 0.24, unit="m",
                    why="longitudinal position of B"),
    },
)
def m060(p, w: World):
    rd = p["r_disc"]
    thick = 0.012
    x0 = -0.16
    tilt = math.radians(p["tilt_deg"])
    w.cylinder("A", x0, 0.0, r=rd, h=thick, mat="wood", e=0.30, mu=0.30,
               lying=True, v=(p["v0"], 0, 0), omega=_roll_omega(p["v0"], rd), tint=0,
               z=_cyl_rest_z(w, r=rd, h=thick, tilt_deg=p["tilt_deg"], standing=False))
    w.bodies[-1].quat = _quat_x(math.pi / 2 + tilt)
    w.ball("B", x0 + p["x_B"], p["y_B"], r=0.028, mat="wood", e=0.30, mu=0.30, tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M060")
def _m060(tr, events):
    """Falling onto B pushes it; no push means only a graze, not covered."""
    ev = _first_between(events, "A", "B")
    if ev is None:
        return "rolls_past"
    _, b_after = _vel_around(tr, "B", ev["frames"])
    return "falls_onto_B" if float(np.linalg.norm(b_after)) > 0.02 else "rolls_past"


# ══════════════════════════════════════════════════════════════════════
# ══════════════════════════════════════════════════════════════════════
#
#
#
