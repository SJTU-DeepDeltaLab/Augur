"""Building blocks of the third mechanism series (free fall, short drops and vertical collisions): a visible drop chute
and falling objects hitting a hanging target.
"""
from __future__ import annotations

import math

from .mech_series2_lib import HIT_X, new_world
from .world import MATERIALS, Prop, World

ROD_R = 0.0028
CLEAR = 0.003
BOB_R = 0.032
DROP_R = 0.022


def half_width(kind: str) -> float:
    """Half width of the falling object in the swing plane (x), used to check whether it would graze the pendulum rod."""
    return {"ball": DROP_R, "block": 0.020, "cylinder": 0.020, "disc": 0.030}[kind]


PIVOT_HALF = 0.011
ARM_TOP = 0.011 + 0.010


def delta_min(kind: str, bob_r: float = BOB_R) -> float:
    """Lower bound of the offset (in units of R_sum), the larger of: the drop line must not cross the pendulum rod (visible
        but not colliding): half width + rod radius + 3 mm; and the clearance needed because the object falls from above the
        pivot.
    """
    hw = half_width(kind)
    return (hw + max(ROD_R, PIVOT_HALF) + CLEAR) / (hw + bob_r)


def drop_min(L: float, bob_r: float = BOB_R) -> float:
    """Lower bound of the drop: the lower edge of the falling object starts above the pivot arm, H >= L - bob_r + ARM_TOP."""
    return L - bob_r + ARM_TOP


def drop_chute(w: World, name: str, x: float, y: float, *, z_bottom: float, inner_half: float,
               height: float = 0.070, wall: float = 0.006) -> None:
    """Drop chute; `z_bottom` is the height of its lower edge above the table, `inner_half` its inner half width (object half width + 4 mm)."""
    top = w.table_top_z
    zc = top + z_bottom + height / 2
    ih = float(inner_half)
    w.props.append(Prop(f"chute:back:{name}", "box", (x, y + ih + wall / 2, zc),
                        (2 * ih + 2 * wall, wall, height), (1.0, 0.0, 0.0, 0.0), "stand", "wood", ""))
    for sgn, tag in ((-1, "left"), (+1, "right")):
        w.props.append(Prop(f"chute:{tag}:{name}", "box", (x + sgn * (ih + wall / 2), y, zc),
                            (wall, 2 * ih, height), (1.0, 0.0, 0.0, 0.0), "stand", "wood", ""))
    BACK, POST_W, SINK = 0.095, 0.020, 0.004
    h = z_bottom + height + SINK
    py = y + ih + wall + BACK
    w.props.append(Prop(f"chute:post:{name}", "box", (x, py, top - SINK + h / 2),
                        (POST_W, POST_W, h), (1.0, 0.0, 0.0, 0.0), "stand", "wood", ""))
    arm_len = BACK + POST_W / 2
    w.props.append(Prop(f"chute:arm:{name}", "box", (x, y + ih + wall + arm_len / 2, top + z_bottom + height - POST_W / 2),
                        (POST_W, arm_len, POST_W), (1.0, 0.0, 0.0, 0.0), "stand", "wood", ""))


def _drop_body(w: World, name: str, kind: str, x: float, y: float, z_center: float, mat: str, tint: int, s: float = 1.0) -> float:
    """Place a resting falling object at (x, y, z_center above the table); returns its vertical half height. `s` scales it."""
    z = w.table_top_z + z_center
    if kind == "ball":
        w.ball(name, x, y, r=DROP_R * s, mat=mat, z=z, tint=tint); return DROP_R * s
    if kind == "block":
        w.box(name, x, y, size=(0.040 * s, 0.040 * s, 0.040 * s), mat=mat, z=z, tint=tint); return 0.020 * s
    if kind == "cylinder":
        w.cylinder(name, x, y, r=0.020 * s, h=0.050 * s, mat=mat, lying=True, roll_axis="y", z=z, tint=tint); return 0.020 * s
    if kind == "disc":
        w.cylinder(name, x, y, r=0.030, h=0.012, mat=mat, lying=True, roll_axis="y", z=z, tint=tint); return 0.030
    raise ValueError(kind)


def _half_h(kind: str) -> float:
    return {"ball": DROP_R, "block": 0.020, "cylinder": 0.020, "disc": 0.030}[kind]


def drop_on_hanging(w: World, kind: str, *, L: float, dH: float, delta: float, bob_h: float = 0.100,
                    drop_mat: str = "steel", bob_mat: str = "steel", bob_r: float = BOB_R, side: int = +1) -> World:
    """Object A falls from rest out of the drop chute and hits the hanging target ball P off-centre; P starts swinging.
        The chute lies entirely above the pivot so that the swinging rod never passes through it (gate B9), which keeps the
        pendulums short.
    """
    hw = half_width(kind)
    if delta < delta_min(kind, bob_r) - 1e-9:
        raise ValueError(f"offset {delta:.2f} is below the lower bound {delta_min(kind, bob_r):.2f}: the falling object would graze the pivot arm or pass through the rod")
    H = drop_min(L, bob_r) + max(float(dH), 0.0)
    w.table_xy = (1.60, 0.80)
    w.table_mu_r = 0.030
    px = HIT_X
    w.pendulum("P", px, 0.0, length=L, theta0_deg=0.0, r=bob_r, mat=bob_mat, pivot_h=bob_h + L, tint=1)
    ax = px + side * delta * (hw + bob_r)
    hh = _half_h(kind)
    zc = bob_h + bob_r + H + hh
    _drop_body(w, "A", kind, ax, 0.0, zc, drop_mat, 0)
    drop_chute(w, "A", ax, 0.0, z_bottom=zc - hh - 0.004, inner_half=max(hw, 0.013) + 0.004)
    w.motion_axis_deg = 0.0
    return w


def body_mass(kind: str, mat: str) -> float:
    rho = MATERIALS[mat]["rho"]
    if kind == "ball":
        return 4 / 3 * math.pi * DROP_R ** 3 * rho
    if kind == "block":
        return 0.040 ** 3 * rho
    if kind == "cylinder":
        return math.pi * 0.020 ** 2 * 0.050 * rho
    if kind == "disc":
        return math.pi * 0.030 ** 2 * 0.012 * rho
    raise ValueError(kind)


def pick_bob(kind: str, drop_mat: str) -> tuple[str, float]:
    """Material and radius of the target ball: the target must not be heavier than the falling object (a heavy target barely
        swings and the falling ball bounces off sideways and leaves the table).
    """
    mA = body_mass(kind, drop_mat)
    for r in (BOB_R, 0.028, 0.024):
        for mat in ("steel", "glass", "rubber", "nylon", "wood"):
            if 4 / 3 * math.pi * r ** 3 * MATERIALS[mat]["rho"] <= 0.7 * mA:
                return mat, r
    return "wood", 0.024


def two_drops_on_hanging(w: World, *, L: float, dH: float, delta: float, gap: float,
                         bob_h: float = 0.100) -> World:
    """F388: two balls A (lower) and C (upper) are released together in one chute and hit the same hanging ball P one after
        the other; they fall with constant surface gap `gap`, so their arrival time difference is about gap / impact speed.
    """
    bob_mat, bob_r = pick_bob("ball", "steel")
    H = drop_min(L, bob_r) + max(float(dH), 0.0)
    w.table_xy = (1.60, 0.80); w.table_mu_r = 0.030
    w.pendulum("P", HIT_X, 0.0, length=L, theta0_deg=0.0, r=bob_r, mat=bob_mat, pivot_h=bob_h + L, tint=1)
    ax = HIT_X + delta * (DROP_R + bob_r)
    zA = bob_h + bob_r + H + DROP_R
    zC = zA + 2 * DROP_R + max(float(gap), 0.004)
    w.ball("A", ax, 0.0, r=DROP_R, mat="steel", z=w.table_top_z + zA, tint=0)
    w.ball("C", ax, 0.0, r=DROP_R, mat="steel", z=w.table_top_z + zC, tint=2)
    drop_chute(w, "AC", ax, 0.0, z_bottom=zA - DROP_R - 0.004, inner_half=DROP_R + 0.004,
               height=(zC + DROP_R + 0.010) - (zA - DROP_R - 0.004))
    w.motion_axis_deg = 0.0
    return w


def drop_between_two_hanging(w: World, *, L: float, dH: float, sep: float, off: float,
                             bob_h: float = 0.100) -> World:
    """F389: two hanging balls B (left) and C (right) side by side; the falling ball A drops between them and pushes them
        apart. sep = surface gap between the targets (less than the falling ball's diameter), off = offset from the centre.
    """
    bob_mat, bob_r = pick_bob("ball", "steel")
    H = drop_min(L, bob_r) + max(float(dH), 0.0)
    w.table_xy = (1.60, 0.80); w.table_mu_r = 0.030
    half = bob_r + max(float(sep), 0.002) / 2
    if half - PIVOT_HALF - DROP_R < CLEAR:
        raise ValueError("the two target balls are too close: the falling ball would graze the pivot arms")
    w.pendulum("B", HIT_X - half, 0.0, length=L, theta0_deg=0.0, r=bob_r, mat=bob_mat, pivot_h=bob_h + L, tint=1, stand_sign=-1)
    w.pendulum("C", HIT_X + half, 0.0, length=L, theta0_deg=0.0, r=bob_r, mat=bob_mat, pivot_h=bob_h + L, tint=2, stand_sign=+1)
    room = half - PIVOT_HALF - DROP_R - CLEAR
    ax = HIT_X + max(-1.0, min(1.0, float(off))) * room
    zA = bob_h + bob_r + H + DROP_R
    w.ball("A", ax, 0.0, r=DROP_R, mat="steel", z=w.table_top_z + zA, tint=0)
    drop_chute(w, "A", ax, 0.0, z_bottom=zA - DROP_R - 0.004, inner_half=DROP_R + 0.004)
    w.motion_axis_deg = 0.0
    return w


def drop_hanging_hits_ground(w: World, *, L: float, dH: float, delta: float, gap: float) -> World:
    """F390: the falling ball A hits the hanging ball P off-centre, P swings into the resting ball C on the table and C rolls
        away. P hangs low (4 mm above the table) and C sits next to P on its -x side (surface gap `gap`).
    """
    bob_mat, bob_r = pick_bob("ball", "steel")
    bob_h = bob_r + 0.004
    H = drop_min(L, bob_r) + max(float(dH), 0.0)
    w.table_xy = (1.80, 0.80); w.table_mu_r = 0.020
    w.pendulum("P", HIT_X, 0.0, length=L, theta0_deg=0.0, r=bob_r, mat=bob_mat, pivot_h=bob_h + L, tint=1)
    ax = HIT_X + delta * (DROP_R + bob_r)
    zA = bob_h + bob_r + H + DROP_R
    w.ball("A", ax, 0.0, r=DROP_R, mat="steel", z=w.table_top_z + zA, tint=0)
    drop_chute(w, "A", ax, 0.0, z_bottom=zA - DROP_R - 0.004, inner_half=DROP_R + 0.004)
    rc = 0.026
    w.ball("C", HIT_X - bob_r - max(float(gap), 0.003) - rc, 0.0, r=rc, mat="wood", tint=2)
    w.motion_axis_deg = 0.0
    return w



GROUND_A_SCALE = 1.3
TARGETS = {
    "ball":      {"hw": 0.036, "top": 0.072},
    "cyl_lying": {"hw": 0.030, "top": 0.060},
    "cyl_stand": {"hw": 0.026, "top": 0.108},
    "upright":   {"hw": 0.014, "top": 0.120},
}


def ground_target(w: World, name: str, kind: str, x: float, y: float, mat: str, tint: int, k: float = 1.0) -> None:
    """`k` scales the target (0.8-1.2): changes mass ratio and contact geometry together (a physical axis, not only looks)."""
    if kind == "ball":
        w.ball(name, x, y, r=0.036 * k, mat=mat, tint=tint)
    elif kind == "cyl_lying":
        w.cylinder(name, x, y, r=0.030 * k, h=0.084 * k, mat=mat, lying=True, roll_axis="y", tint=tint)
    elif kind == "cyl_stand":
        w.cylinder(name, x, y, r=0.026 * k, h=0.108 * k, mat=mat, lying=False, tint=tint)
    elif kind == "upright":
        w.box(name, x, y, size=(0.028 * k, 0.072 * k, 0.120 * k), mat=mat, tint=tint)
    else:
        raise ValueError(kind)


def drop_on_ground(w: World, kind: str, target: str, *, H: float, delta: float, x0: float = 0.10, k: float = 1.0,
                   drop_mat: str = "steel", tgt_mat: str = "wood", side: int = +1) -> World:
    """Object A falls from rest out of the chute and hits target B resting on the table off-centre (A lands on B's +x side:
        B is pushed towards -x and A bounces towards +x with equal and opposite horizontal momenta).
    """
    tg = TARGETS[target]
    sa = GROUND_A_SCALE
    hw = half_width(kind) * sa
    ground_target(w, "B", target, x0, 0.0, tgt_mat, 1, k)
    ax = x0 + side * float(delta) * (hw + tg["hw"] * k)
    hh = _half_h(kind) * sa
    zc = tg["top"] * k + max(float(H), 0.0) + hh
    _drop_body(w, "A", kind, ax, 0.0, zc, drop_mat, 0, sa)
    drop_chute(w, "A", ax, 0.0, z_bottom=zc - hh - 0.004, inner_half=max(hw, 0.013) + 0.004, height=0.070 * sa)
    w.motion_axis_deg = 0.0
    return w


def impact_speed(H: float) -> float:
    return math.sqrt(2 * 9.81 * max(H, 0.0))
