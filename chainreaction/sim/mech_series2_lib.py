"""Topologies and object factories of the second mechanism series (V-prefixed mechanisms).

The series is a small set of topologies x a small set of objects x a few collision geometries, enumerated by tables
in the mech_series2_g0x modules instead of one function per mechanism. Every launched object starts on a launch ramp;
gaps between bodies are surface gaps computed from the actual half extents.
"""
from __future__ import annotations

import math

from .world import MATERIALS, World

HIT_X = 0.0
RUN_IN = 0.30
R_BALL = 0.030
TABLE_MU_R = 0.010
TABLE_XY = (1.60, 0.80)
TABLE_XY_WIDE = (1.70, 1.50)

TINT = {"A": 0, "B": 1, "C": 2, "D": 3}


def new_world(wide: bool = False) -> World:
    w = World()
    w.table_mu_r = TABLE_MU_R
    w.table_xy = TABLE_XY_WIDE if wide else TABLE_XY
    return w


ROLLING = ("ball", "cylinder", "ring")


def _decel(kind: str, mat: str) -> float:
    """Deceleration on the flat: rolling bodies mu_r g, sliding bodies the real Coulomb friction mu g."""
    g = 9.81
    if kind in ROLLING:
        return (MATERIALS[mat]["mu_r"] + TABLE_MU_R) * g
    return MATERIALS[mat]["mu"] * g


SHAPE_OF = {"ball": "sphere", "cylinder": "cylinder", "ring": "cylinder",
            "block": "box", "disc": "box"}


def feasible_run_in(kind: str, mat: str, v_hit: float) -> tuple[float, float]:
    """Physically allowed flat run for this (kind, material, arrival speed): the launch ramp angle is fixed at a visible
        value, so its exit speed has lower and upper bounds, and the flat run is bounded too:
            d_lo = (v_ramp_min^2 - v_hit^2) / 2a, d_hi = (v_ramp_max^2 - v_hit^2) / 2a.
    """
    a = _decel(kind, mat)
    lo, hi = World.ramp_speed_range(mat, SHAPE_OF[kind])
    if v_hit > hi + 1e-9:
        raise ValueError(
            f"the launch ramp for {mat} {kind} delivers at most {hi:.3f} m/s, but the mechanism needs {v_hit:.3f} m/s on arrival at the collision point; the flat only slows it further. Change the material (a nylon slider reaches 0.582) or lower the speed axis")
    d_lo = max(0.012, (lo * lo - v_hit * v_hit) / (2.0 * a))
    d_hi = max(d_lo, (hi * hi - v_hit * v_hit) / (2.0 * a))
    return d_lo, d_hi


def run_in_of(kind: str, mat: str, v_hit: float) -> float:
    """Flat run from the ramp foot to the collision point, solved from physics: the ramp has a minimum exit speed (steel ball
        0.407 m/s), so slower arrival speeds come from a longer roll, not a flatter ramp.
    """
    d_lo, d_hi = feasible_run_in(kind, mat, v_hit)
    want = RUN_IN if kind in ROLLING else 0.5 * (d_lo + d_hi)
    return min(d_hi, max(d_lo, want))


def launch_speed(kind: str, mat: str, v_hit: float, run_in: float = None) -> float:
    """Exit speed needed to arrive at the collision point with v_hit: v^2 = v_hit^2 + 2 a d."""
    d = run_in_of(kind, mat, v_hit) if run_in is None else run_in
    return math.sqrt(v_hit * v_hit + 2.0 * _decel(kind, mat) * d)


def incident(w: World, name: str, kind: str, *, v: float, y: float = 0.0,
             mat: str = "steel", rho: float = None, tint: int = 0):
    """Incoming body: placed at `HIT_X - RUN_IN` with a velocity (replaced by a launch ramp by the World). `v` is the arrival
        speed at the collision point; the exit speed is solved per material.
    """
    d = run_in_of(kind, mat, v)
    v = launch_speed(kind, mat, v, d)
    _place(w, name, kind, x=HIT_X - d, y=y, v=v, mat=mat, tint=tint, rho=rho)
    return name


def target(w: World, name: str, kind: str, *, x: float = HIT_X, y: float = 0.0,
           mat: str = "wood", rho: float = None, tint: int = 1, scale: float = 1.0):
    """Resting target; each kind has a different main post-collision state (a criterion for distinct templates)."""
    if kind == "ball":
        w.ball(name, x, y, r=R_BALL * scale, mat=mat, e=0.35, rho=rho, tint=tint)
    elif kind == "low_block":
        w.box(name, x, y, size=(0.055 * scale, 0.070 * scale, 0.028 * scale),
              mat=mat, e=0.30, rho=rho, tint=tint)
    elif kind == "domino":
        w.box(name, x, y, size=(0.018 * scale, 0.050 * scale, 0.085 * scale),
              mat=mat, e=0.30, rho=rho, tint=tint)
    elif kind == "lying_cylinder":
        w.cylinder(name, x, y, r=0.028 * scale, h=0.080 * scale, mat=mat,
                   e=0.30, lying=True, roll_axis="y", rho=rho, tint=tint)
    elif kind == "standing_cylinder":
        w.cylinder(name, x, y, r=0.026 * scale, h=0.085 * scale, mat=mat,
                   e=0.30, lying=False, rho=rho, tint=tint)
    elif kind == "disc":
        w.cylinder(name, x, y, r=0.034 * scale, h=0.014 * scale, mat=mat,
                   e=0.25, lying=False, rho=rho, tint=tint)
    elif kind == "ring":
        w.cylinder(name, x, y, r=0.030 * scale, h=0.026 * scale, mat=mat,
                   e=0.30, lying=True, roll_axis="y", rho=rho, tint=tint)
    elif kind == "rounded_block":
        w.box(name, x, y, size=(0.045 * scale, 0.045 * scale, 0.040 * scale),
              mat=mat, e=0.32, rho=rho, tint=tint)
    else:
        raise ValueError(f"unknown target {kind}")
    return name


_HALF = {                       # kind: (half_x, half_y)
    "ball":              (R_BALL, R_BALL),
    "low_block":         (0.0275, 0.0350),
    "domino":            (0.0090, 0.0250),
    "lying_cylinder":    (0.0280, 0.0400),
    "standing_cylinder": (0.0260, 0.0260),
    "disc":              (0.0340, 0.0340),
    "ring":              (0.0300, 0.0130),
    "rounded_block":     (0.0225, 0.0225),
}


#
#
_VOL_TGT = {
    "ball": 4 / 3 * math.pi * 0.030 ** 3,
    "low_block": 0.055 * 0.070 * 0.028,
    "domino": 0.018 * 0.050 * 0.085,
    "lying_cylinder": math.pi * 0.028 ** 2 * 0.080,
    "standing_cylinder": math.pi * 0.026 ** 2 * 0.085,
    "disc": math.pi * 0.034 ** 2 * 0.014,
    "ring": math.pi * 0.030 ** 2 * 0.026,
    "rounded_block": 0.045 ** 3,
}
_VOL_INC = {
    "ball": 4 / 3 * math.pi * R_BALL ** 3,
    "block": 0.050 * 0.050 * 0.048,
    "cylinder": math.pi * R_BALL ** 2 * 0.075,
    "ring": math.pi * R_BALL ** 2 * 0.026,
    "disc": math.pi * 0.034 ** 2 * 0.014,
}
_MAT_BY_RHO = ["wood", "nylon", "rubber", "glass", "steel"]


def target_mass(kind: str, mat: str, scale: float = 1.0) -> float:
    return _VOL_TGT[kind] * scale ** 3 * MATERIALS[mat]["rho"]


def incident_mass(kind: str, mat: str) -> float:
    return _VOL_INC[kind] * MATERIALS[mat]["rho"]


def safe_tgt_mat(inc_kind: str, inc_mat: str, tgt_kind: str,
                 want: str = "wood", scale: float = 1.0) -> str:
    """Clamp the target material listed in the mechanism table to a range that can be pushed; returned unchanged if fine."""
    m_inc = incident_mass(inc_kind, inc_mat)
    if target_mass(tgt_kind, want, scale) <= m_inc:
        return want
    for mat in reversed(_MAT_BY_RHO):
        if target_mass(tgt_kind, mat, scale) <= m_inc:
            return mat
    return "wood"


def balanced_mat(a_kind: str, a_mat: str, b_kind: str, b_mat: str,
                 cap: float = 4.0) -> str:
    """In topologies where both bodies move (crossings, merges), clamp B's material to a mass comparable with A, so that a
        heavy body is not visibly knocked back by a light one.
    """
    ma = incident_mass(a_kind, a_mat)
    mb = incident_mass(b_kind, b_mat)
    if mb <= cap * ma:
        return b_mat
    ok = []
    for mat in reversed(_MAT_BY_RHO):
        try:
            World.ramp_speed_range(mat, SHAPE_OF[b_kind])
        except Exception:
            continue
        ok.append(mat)
    for mat in ok:
        if incident_mass(b_kind, mat) <= cap * ma:
            return mat
    return ok[-1] if ok else b_mat


def target_half(kind: str, axis: str = "x", scale: float = 1.0) -> float:
    """Half extent of a target along `axis` ("x"/"y"); initial gaps always use it."""
    return _HALF[kind][0 if axis == "x" else 1] * scale


def target_radius(kind: str, scale: float = 1.0) -> float:
    """Half extent of a target along the motion axis (x)."""
    return target_half(kind, "x", scale)


def incident_radius(kind: str) -> float:
    return {"ball": R_BALL, "block": 0.025, "cylinder": R_BALL,
            "ring": R_BALL, "disc": 0.034}[kind]


def opposing(w: World, a_kind: str, b_kind: str, *, v_a: float, v_b: float,
             a_mat="steel", b_mat="steel", dy: float = 0.0, half_gap: float = None):
    """Two objects roll down ramps at both ends and collide in the middle (opposed ramps); the ramps are at opposite ends and
        do not block each other (same-direction objects use `same_lane()`).
    """
    da = run_in_of(a_kind, a_mat, v_a) if half_gap is None else half_gap
    db = run_in_of(b_kind, b_mat, v_b) if half_gap is None else half_gap
    _place(w, "A", a_kind, x=HIT_X - da, y=0.0, v=+launch_speed(a_kind, a_mat, v_a, da),
           mat=a_mat, tint=0)
    _place(w, "B", b_kind, x=HIT_X + db, y=dy, v=-launch_speed(b_kind, b_mat, v_b, db),
           mat=b_mat, tint=1)
    w.motion_axis_deg = 0.0
    return w


SHARED_RUN = 0.34

def same_lane(w: World, front_kind: str, rear_kind: str, *, drop: float, f_front: float,
              front_mat="steel", rear_mat="steel"):
    """Rear-end collision on one shared ramp: the trailing object at the top, the leading one at `f_front` (0 = top, 1 = foot).
        Two separate ramps would put B's ramp across A's path (gate B1).
    """
    cx = HIT_X - SHARED_RUN / 2 - 0.02
    ang = math.atan2(drop, SHARED_RUN)
    w.ramp("ramp:same_lane", cx, 0.0, run=SHARED_RUN, drop=drop, width=0.14, d=1, mat="wood")

    def _on_ramp(name, kind, frac, mat, tint):
        x = cx - SHARED_RUN / 2 + frac * SHARED_RUN
        half = _half_of(kind)
        z = w.ramp_z(cx=cx, run=SHARED_RUN, drop=drop, d=1, at_x=x) + half / math.cos(ang)
        _place(w, name, kind, x=x, y=0.0, v=0.0, mat=mat, tint=tint, z=z,
               pitch_deg=math.degrees(ang))
    _on_ramp("B", front_kind, min(0.92, max(0.15, f_front)), front_mat, 1)
    _on_ramp("A", rear_kind, 0.04, rear_mat, 0)
    w.motion_axis_deg = 0.0
    return w


def _half_of(kind: str) -> float:
    return {"ball": R_BALL, "block": 0.024, "cylinder": R_BALL,
            "ring": R_BALL, "disc": 0.007}[kind]


def _place(w: World, name: str, kind: str, *, x: float, y: float, v: float,
           mat: str, tint: int, rho: float = None, z=None, pitch_deg: float = 0.0):
    """Place one object by kind; a velocity becomes a launch ramp, a given z means it already sits on a ramp."""
    vv = (v, 0.0, 0.0)
    if kind == "ball":
        w.ball(name, x, y, r=R_BALL, mat=mat, e=0.35, v=vv, rho=rho, tint=tint, z=z)
    elif kind == "block":
        w.box(name, x, y, size=(0.050, 0.050, 0.048), mat=mat, e=0.30,
              v=vv, rho=rho, tint=tint, z=z, pitch_deg=pitch_deg)
    elif kind == "cylinder":
        w.cylinder(name, x, y, r=R_BALL, h=0.075, mat=mat, e=0.30, lying=True,
                   roll_axis="y", v=vv, rho=rho, tint=tint, z=z)
    elif kind == "ring":
        w.cylinder(name, x, y, r=R_BALL, h=0.026, mat=mat, e=0.30, lying=True,
                   roll_axis="y", v=vv, rho=rho, tint=tint, z=z)
    elif kind == "disc":
        w.cylinder(name, x, y, r=0.034, h=0.014, mat=mat, e=0.25, lying=False,
                   v=vv, rho=rho, tint=tint, z=z)
    else:
        raise ValueError(f"unknown object {kind}")


def arrival_time(kind: str, mat: str, v_hit: float, run_in: float) -> float:
    """Total time from release to arrival at the collision point = delivery on the ramp (from the calibration table) + flat
        run under uniform deceleration t = (v0 - v_hit) / a.
    """
    a = _decel(kind, mat)
    v0 = math.sqrt(v_hit * v_hit + 2.0 * a * run_in)
    try:
        _drop, _run, t_ramp, _ang = World.drop_for_speed(v0, mat, SHAPE_OF[kind])
    except ValueError:
        t_ramp = 0.6
    return t_ramp + (v0 - v_hit) / a


def distance_for_arrival(kind: str, mat: str, v_hit: float, t_target: float) -> float:
    """Solve the flat run needed to arrive at the collision point at `t_target` seconds, by bisection within the feasible
        range; equal distances on both sides would make different materials arrive at different times and never meet.
    """
    lo, hi = feasible_run_in(kind, mat, v_hit)
    for _ in range(40):
        mid = (lo + hi) / 2
        if arrival_time(kind, mat, v_hit, mid) < t_target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def crossing(w: World, a_kind: str, b_kind: str, *, v_a: float, v_b: float,
             cross_deg: float = 90.0, a_mat="steel", b_mat="steel", dt_lead: float = 0.0):
    """Two tracks meet at the origin: A comes along +x, B along `cross_deg`. The ramps are upstream in different directions;
        `dt_lead` (how much farther B starts) decides who arrives first and is the decision axis of this family.
    """
    th = math.radians(cross_deg)
    b_mat = balanced_mat(a_kind, a_mat, b_kind, b_mat)
    dA = run_in_of(a_kind, a_mat, v_a)
    _place(w, "A", a_kind, x=HIT_X - dA, y=0.0,
           v=+launch_speed(a_kind, a_mat, v_a, dA), mat=a_mat, tint=0)
    tA = arrival_time(a_kind, a_mat, v_a, dA)
    d = max(0.25, distance_for_arrival(b_kind, b_mat, v_b, max(0.35, tA + dt_lead)))
    bx, by = HIT_X - d * math.cos(th), -d * math.sin(th)
    _place_dir(w, "B", b_kind, x=bx, y=by, speed=launch_speed(b_kind, b_mat, v_b, d),
               yaw=th, mat=b_mat, tint=1)
    w.motion_axis_deg = cross_deg / 2.0
    return w


def _place_dir(w: World, name, kind, *, x, y, speed, yaw, mat, tint, rho=None):
    """Launch an object along an arbitrary horizontal direction (the launch ramp turns with it)."""
    vx, vy = speed * math.cos(yaw), speed * math.sin(yaw)
    if kind == "ball":
        w.ball(name, x, y, r=R_BALL, mat=mat, e=0.35, v=(vx, vy, 0.0), rho=rho, tint=tint)
    elif kind == "block":
        w.box(name, x, y, size=(0.050, 0.050, 0.048), mat=mat, e=0.30,
              v=(vx, vy, 0.0), yaw_deg=math.degrees(yaw), rho=rho, tint=tint)
    elif kind == "cylinder":
        w.cylinder(name, x, y, r=R_BALL, h=0.075, mat=mat, e=0.30, lying=True,
                   roll_axis=yaw + math.pi / 2, v=(vx, vy, 0.0), rho=rho, tint=tint)
    elif kind == "ring":
        w.cylinder(name, x, y, r=R_BALL, h=0.026, mat=mat, e=0.30, lying=True,
                   roll_axis=yaw + math.pi / 2, v=(vx, vy, 0.0), rho=rho, tint=tint)
    elif kind == "disc":
        w.cylinder(name, x, y, r=0.034, h=0.014, mat=mat, e=0.25, lying=False,
                   v=(vx, vy, 0.0), rho=rho, tint=tint)
    else:
        raise ValueError(f"unknown object {kind}")


def one_hits_two(w: World, inc_kind: str, tgt_kind: str, *, v: float, sep: float,
                 dy: float = 0.0, inc_mat="steel", tgt_mat="wood", tgt_scale=1.0):
    """A comes down a straight ramp and hits two targets B, C side by side (separated by `sep` in y); `dy` is A's lateral
        offset (0 = right between them, one in two out).
    """
    gx = HIT_X + incident_radius(inc_kind) + target_radius(tgt_kind, tgt_scale) + 0.004
    tgt_mat = safe_tgt_mat(inc_kind, inc_mat, tgt_kind, tgt_mat, tgt_scale)
    off = sep / 2 + target_half(tgt_kind, "y", tgt_scale)
    target(w, "B", tgt_kind, x=gx, y=+off, tint=1, scale=tgt_scale, mat=tgt_mat)
    target(w, "C", tgt_kind, x=gx, y=-off, tint=2, scale=tgt_scale, mat=tgt_mat)
    incident(w, "A", inc_kind, v=v, y=dy, mat=inc_mat, tint=0)
    w.motion_axis_deg = 0.0
    return w


def line_of_three(w: World, inc_kind: str, tgt_kind: str, *, v: float, pitch: float,
                  inc_mat="steel", tgt_mat="wood", tgt_scale=1.0, dy_c: float = 0.0):
    """A hits B, B hits C. `pitch` is the surface gap between B and C; `dy_c` moves C sideways, making a short chain with a
        change of direction (B has to reach C at an angle; the larger the offset the harder).
    """
    tgt_mat = safe_tgt_mat(inc_kind, inc_mat, tgt_kind, tgt_mat, tgt_scale)
    gx = HIT_X + incident_radius(inc_kind) + target_radius(tgt_kind, tgt_scale) + 0.004
    hx = target_half(tgt_kind, "x", tgt_scale)
    target(w, "B", tgt_kind, x=gx, tint=1, scale=tgt_scale, mat=tgt_mat)
    target(w, "C", tgt_kind, x=gx + hx + pitch + hx, y=dy_c, tint=2,
           scale=tgt_scale, mat=tgt_mat)
    incident(w, "A", inc_kind, v=v, mat=inc_mat, tint=0)
    w.motion_axis_deg = 0.0
    return w


#
PEND_R = 0.024


def pend_period(L: float) -> float:
    return 2.0 * math.pi * math.sqrt(L / 9.81)


def pendulum_hits(w: World, length: float, theta0_deg: float, tgt_kind: str, *,
                  gap: float = 0.004, mat="steel", tgt_mat="wood", tgt_scale=1.0):
    """A pendulum released from -theta0 swings to its lowest point and hits a target right next to its rest point (placing
        the target at the far extreme makes the bob arrive with almost no speed).
    """
    w.table_xy = (2.00, 0.90)
    w.table_mu_r = 0.030
    piv_x = HIT_X
    w.pendulum("P", piv_x, 0.0, length=length, theta0_deg=+abs(theta0_deg), r=PEND_R,
               mat=mat, pivot_h=length + PEND_R + 0.004, tint=0)
    m_bob = 4 / 3 * math.pi * PEND_R ** 3 * MATERIALS[mat]["rho"]
    for _m in reversed(_MAT_BY_RHO):
        if target_mass(tgt_kind, _m, tgt_scale) <= m_bob:
            tgt_mat = _m if target_mass(tgt_kind, tgt_mat, tgt_scale) > m_bob else tgt_mat
            break
    else:
        tgt_mat = "wood"
    if target_mass(tgt_kind, tgt_mat, tgt_scale) > m_bob:
        tgt_mat = "wood"
    gx = piv_x + PEND_R + gap + target_half(tgt_kind, "x", tgt_scale)
    target(w, "B", tgt_kind, x=gx, y=0.0, tint=1, scale=tgt_scale, mat=tgt_mat)
    w.motion_axis_deg = 0.0
    return w


def pend_hit_speed(length: float, theta0_deg: float) -> float:
    """Bob speed at the lowest point (used to size the axes)."""
    return math.sqrt(2 * 9.81 * length * (1 - math.cos(math.radians(theta0_deg))))


def ramp_hits_pendulum(w: World, inc_kind: str, length: float, *, v_hit: float,
                       inc_mat="steel", pend_mat="steel", theta0_deg: float = 0.0):
    """An object rolls down a ramp and hits a pendulum bob: `theta0_deg = 0` the bob hangs still as a target,
        `theta0_deg != 0` the bob swings too and they meet halfway.
    """
    #
    w.pendulum("P", HIT_X, 0.0, length=length, theta0_deg=-theta0_deg, r=PEND_R,
               mat=pend_mat, pivot_h=length + PEND_R + 0.004, tint=1)
    #
    #
    #
    #
    swing = length * math.sin(math.radians(abs(theta0_deg)))
    ang = 0.0
    try:
        _drop, _run, _t, ang = w.drop_for_speed(v_hit, inc_mat, SHAPE_OF[inc_kind])
    except Exception:                                            # noqa: BLE001
        ang = math.radians(18.0)
    lo, hi = feasible_run_in(inc_kind, inc_mat, v_hit)
    d0 = run_in_of(inc_kind, inc_mat, v_hit)

    def clears(d):
        """Whether the bob's arc stays above the ramp surface everywhere (3 mm margin) with the ramp foot at HIT_X - d."""
        if swing <= 1e-6:
            return True
        for k in range(41):
            x = -swing * k / 40.0
            bob_bot = 0.004 + length - math.sqrt(max(length ** 2 - x * x, 0.0))
            up = (HIT_X - d) - x
            ramp_top = max(0.0, up) * math.tan(ang)
            if bob_bot - ramp_top < 0.003:
                return False
        return True

    d = d0
    if not clears(d):
        for k in range(1, 121):
            cand = d0 + k * 0.01
            if cand > hi:
                break
            if clears(cand):
                d = cand
                break
        else:
            d = None
        if d is None or not clears(d):
            raise ValueError(
                f"{inc_kind}|{inc_mat}: the flat run is at most {hi*1000:.0f} mm, and the arc of a pendulum with theta0={theta0_deg:.0f} deg, L={length:.3f} m must sweep the ramp at this run. Sliders decelerate 17 times faster than rolling bodies (run limit only 30 mm); this family needs a rolling incoming body")
    _place(w, "A", inc_kind, x=HIT_X - d, y=0.0,
           v=launch_speed(inc_kind, inc_mat, v_hit, d), mat=inc_mat, tint=0)
    w.motion_axis_deg = 0.0
    return w


def two_pendulums(w: World, length: float, theta0_deg: float, *, gap: float = 0.0,
                  mat_a="steel", mat_b="steel", theta_b_deg: float = 0.0):
    """Two pendulums: A released from theta0 swings into the hanging B (simplest Newton's cradle); pivots 2r + gap apart."""
    d = 2 * PEND_R + gap
    w.pendulum("A", HIT_X - d / 2, 0.0,
               length=length, theta0_deg=theta0_deg, r=PEND_R, mat=mat_a,
               pivot_h=length + PEND_R, tint=0)
    w.pendulum("B", HIT_X + d / 2, 0.0, length=length, theta0_deg=theta_b_deg,
               r=PEND_R, mat=mat_b, pivot_h=length + PEND_R, tint=1)
    w.motion_axis_deg = 0.0
    return w


def v_valley(w: World, inc_kind: str, tgt_kind: str, *, drop: float, run: float,
             tgt_at: float, inc_mat="steel", tgt_mat="wood", tgt_scale=1.0,
             rails: bool = True):
    """Shallow V valley: two opposite ramps meet in the middle. An object released on the left ramp rolls down, crosses the
        floor, climbs the right ramp and comes back (a bounded back-and-forth world that cannot leave the table).
        `rails`: low visible side rails.
    """
    w.ramp("valley_left", HIT_X - run / 2, 0.0, run=run, drop=drop, width=0.13, d=+1, mat="wood")
    w.ramp("valley_right", HIT_X + run / 2, 0.0, run=run, drop=drop, width=0.126, d=-1, mat="wood")
    ang = math.atan2(drop, run)
    x0 = HIT_X - run + 0.012
    z0 = w.ramp_z(cx=HIT_X - run / 2, run=run, drop=drop, d=+1, at_x=x0)
    _place(w, "A", inc_kind, x=x0, y=0.0, v=0.0, mat=inc_mat, tint=0,
           z=z0 + _half_of(inc_kind) / math.cos(ang), pitch_deg=math.degrees(ang))
    tx = HIT_X + tgt_at
    tz = w.ramp_z(cx=HIT_X + run / 2, run=run, drop=drop, d=-1, at_x=tx)
    _lift = tz - w.table_top_z
    target(w, "B", tgt_kind, x=tx, y=0.0, tint=1, scale=tgt_scale,
           mat=safe_tgt_mat(inc_kind, inc_mat, tgt_kind, tgt_mat, tgt_scale))
    b = w.bodies[-1]
    w.bodies[-1] = b.__class__(*[b.name, b.shape, (b.pos[0], b.pos[1], b.pos[2] + _lift),
                                 b.size, b.mat, b.e, b.vel, b.omega, b.quat, b.scored,
                                 b.tint, b.rho_override, b.mu_override])
    if False:
        for sgn in (+1, -1):
            w.props.append(type(w.props[0])(
                f"rail{'P' if sgn > 0 else 'M'}", "box",
                (HIT_X, sgn * 0.036, w.table_top_z + 0.030 / 2 - 0.001),
                (2 * run, 0.010, 0.030), (1.0, 0.0, 0.0, 0.0), "rail", "wood", "", None))
    w.motion_axis_deg = 0.0
    return w


def chain_of_three(w: World, inc_kind: str, kinds: list, *, v: float, pitch: float,
                   inc_mat="steel"):
    """Short collision chain A -> B -> C -> D with possibly different target kinds."""
    x = HIT_X + incident_radius(inc_kind)
    for i, k in enumerate(kinds):
        x += target_radius(k) + (0.004 if i == 0 else pitch)
        target(w, chr(ord("B") + i), k, x=x, tint=1 + i)
        x += target_radius(k)
    incident(w, "A", inc_kind, v=v, mat=inc_mat, tint=0)
    w.motion_axis_deg = 0.0
    return w
