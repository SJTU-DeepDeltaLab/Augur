"""Third-series building block: long shallow basin (two opposite gentle slopes of 2-5 deg with a flat floor between them)
and the families that use it.
"""
from __future__ import annotations

import math

import numpy as np

from .mech_series2_lib import HIT_X, new_world
from .spec import Axis, classifier, mechanism
from .world import MATERIALS, World

BASIN_W = 0.16


def basin(w: World, *, run: float, drop: float, flat: float, x0: float = HIT_X) -> dict:
    """Two slopes: the left descends along +x, the right along -x, feet at the two ends of the flat floor; returns the geometry."""
    xl, xr = x0 - flat / 2 - run / 2, x0 + flat / 2 + run / 2
    w.ramp("basin_left", xl, 0.0, run=run, drop=drop, width=BASIN_W, d=+1, mat="wood", kind="terrain")
    w.ramp("basin_right", xr, 0.0, run=run, drop=drop, width=BASIN_W, d=-1, mat="wood", kind="terrain")
    return {"run": run, "drop": drop, "flat": flat, "x0": x0, "xl": xl, "xr": xr, "ang": math.atan2(drop, run)}


def on_left_slope(w: World, g: dict, frac: float) -> tuple[float, float]:
    """Point on the left slope at height fraction frac of the drop: returns (x, surface z); frac=1 is the top."""
    run, drop = g["run"], g["drop"]
    x = g["xl"] - run / 2 + (1.0 - frac) * run
    return x, w.ramp_z(cx=g["xl"], run=run, drop=drop, d=+1, at_x=x)


def on_right_slope(w: World, g: dict, frac: float) -> tuple[float, float]:
    run, drop = g["run"], g["drop"]
    x = g["xr"] + run / 2 - (1.0 - frac) * run
    return x, w.ramp_z(cx=g["xr"], run=run, drop=drop, d=-1, at_x=x)


def put_ball_on_slope(w: World, name: str, x: float, z_surf: float, ang: float, *, r: float, mat: str, tint: int) -> None:
    """Ball centre = surface point + r / cos(theta) vertically (r alone sinks the ball 2 mm into the slope)."""
    w.ball(name, x, 0.0, r=r, mat=mat, z=z_surf + r / math.cos(ang), tint=tint)


def put_cyl_on_slope(w: World, name: str, x: float, z_surf: float, ang: float, *, r: float, h: float, mat: str, tint: int) -> None:
    w.cylinder(name, x, 0.0, r=r, h=h, mat=mat, lying=True, roll_axis="y", z=z_surf + r / math.cos(ang), tint=tint)


def ball_mass(r: float, mat: str) -> float:
    return 4 / 3 * math.pi * r ** 3 * MATERIALS[mat]["rho"]


#

R_A, R_B = 0.036, 0.036
G6_BASIN = {"G6_main_event_window": {"lo": 0.40}}


def _v1_axes(k: float):
    h_hi = min(0.95, 0.9 / (k * k))
    return {"h": Axis(0.40, round(max(h_hi, 0.5), 3), unit="x drop", decision=True,
                      why=f"release height of A on the left slope (fraction of the drop): higher means faster impacts and higher climbs of B; upper bound {h_hi:.2f} keeps B from leaving over the right slope top (momentum transfer ratio k={k:.2f})"),
            "drop": Axis(0.05, 0.11, unit="m", why="slope drop (slope length 0.36 m fixed): 7.9-17 deg; below 5 cm B does not climb the other slope"),
            "flat": Axis(0.12, 0.24, unit="m", why="floor length (B rests in the middle; longer floors make A roll longer on the flat)")}


def _mk_v1(a_kind: str, a_mat: str, b_kind: str, b_mat: str, b_scale: float = 1.0):
    def build(p, w):
        w = new_world()
        g = basin(w, run=0.36, drop=p["drop"], flat=p["flat"])
        x, z = on_left_slope(w, g, p["h"])
        if a_kind == "ball":
            put_ball_on_slope(w, "A", x, z, g["ang"], r=R_A, mat=a_mat, tint=0)
        else:
            put_cyl_on_slope(w, "A", x, z, g["ang"], r=0.030, h=0.070, mat=a_mat, tint=0)
        rb = R_B * b_scale
        if b_kind == "ball":
            w.ball("B", g["x0"], 0.0, r=rb, mat=b_mat, tint=1)
        else:
            w.cylinder("B", g["x0"], 0.0, r=0.030 * b_scale, h=0.070, mat=b_mat, lying=True, roll_axis="y", tint=1)
        w.motion_axis_deg = 0.0
        return w
    return build


def _rise(tr, who: str) -> float:
    names = [str(x) for x in tr["names"]]
    P = np.asarray(tr["positions"], float); k = names.index(who)
    return float(P[:, k, 2].max() - P[0, k, 2])


def _hit(tr, a="A", b="B") -> bool:
    for d in (tr.get("frame_contacts") or []):
        for key in d:
            ks = key.split("|")
            if a in ks and b in ks:
                return True
    return False


def _cls_v1(tr, ev):
    """Largest rise of B on the far slope (absolute, from the trajectory): 8-42 mm for drops of 5-11 cm; thresholds 25 / 10 mm
        give three classes.
    """
    if not _hit(tr):
        return "miss"
    r = _rise(tr, "B")
    return "B_climbs_high" if r >= 0.025 else ("B_climbs" if r >= 0.010 else "B_barely")


def _k(a_kind, a_mat, b_kind, b_mat, b_scale=1.0) -> float:
    """Momentum transfer ratio 2 mA / (mA + mB) (head-on, A hits the resting B)."""
    ma = ball_mass(R_A, a_mat) if a_kind == "ball" else math.pi * 0.030 ** 2 * 0.070 * MATERIALS[a_mat]["rho"]
    mb = ball_mass(R_B * b_scale, b_mat) if b_kind == "ball" else math.pi * (0.030 * b_scale) ** 2 * 0.070 * MATERIALS[b_mat]["rho"]
    return 2 * ma / (ma + mb)


_T1 = [("N010", "ball", "steel", "ball", "steel", 1.0, "a steel ball is released from the left slope of the basin and hits the steel ball resting at the bottom; the two balls shuttle and collide in the basin"),
       ("N011", "ball", "wood", "ball", "wood", 1.0, "a wooden ball is released from the left slope and hits the wooden ball at the bottom of the basin; the two balls shuttle and collide"),
       ("N012", "ball", "nylon", "ball", "nylon", 1.0, "a nylon ball is released from the left slope and hits the nylon ball at the bottom of the basin"),
       ("N013", "ball", "nylon", "ball", "wood", 1.0, "a nylon ball hits the lighter wooden ball at the bottom of the basin, which is knocked higher up the slope"),
       ("N014", "ball", "wood", "ball", "nylon", 1.0, "a wooden ball hits the heavier nylon ball at the bottom of the basin and bounces back up the left slope"),
       ("N015", "ball", "steel", "ball", "steel", 0.85, "a steel ball hits a smaller steel ball at the bottom of the basin (0.85 times the radius)"),
       ("N016", "ball", "wood", "ball", "wood", 1.15, "a wooden ball hits a larger wooden ball at the bottom of the basin (1.15 times the radius) and bounces back"),
       ("N017", "ball", "steel", "cylinder", "wood", 1.0, "a steel ball hits the lying wooden cylinder at the bottom of the basin; the cylinder rolls up the right slope and back"),
       ("N018", "cylinder", "wood", "ball", "wood", 1.0, "a lying wooden cylinder rolls down the left slope and hits the wooden ball at the bottom of the basin"),
       ("N019", "cylinder", "nylon", "cylinder", "nylon", 1.0, "a nylon cylinder rolls down and hits the nylon cylinder at the bottom of the basin; the two cylinders shuttle")]


def _register():
    for mid, ak, am, bk, bm, bs, description in _T1:
        k = _k(ak, am, bk, bm, bs)
        mechanism(mid=mid, bodies=2, group="v3-N1 two balls in a basin", description=description, observables=["C", "T", "P", "D"],
                  outcomes=["B_climbs_high", "B_climbs", "B_barely", "miss"], axes=_v1_axes(k),
                  claims=["touch A B"], gate_kwargs=G6_BASIN,
                  notes=f"basin: A={ak}({am}) B={bk}({bm} x{bs}); momentum transfer ratio k={k:.2f}")(_mk_v1(ak, am, bk, bm, bs))
        classifier(mid)(_cls_v1)


_register()


#

def _mk_v2(a_mat, b_mat, c_mat, gap):
    def build(p, w):
        w = new_world()
        g = basin(w, run=0.36, drop=p["drop"], flat=p["flat"])
        x, z = on_left_slope(w, g, p["h"])
        put_ball_on_slope(w, "A", x, z, g["ang"], r=R_A, mat=a_mat, tint=0)
        xb = g["x0"] - R_B - gap / 2
        w.ball("B", xb, 0.0, r=R_B, mat=b_mat, tint=1)
        w.ball("C", xb + 2 * R_B + gap, 0.0, r=R_B, mat=c_mat, tint=2)
        w.motion_axis_deg = 0.0
        return w
    return build


def _travel(tr, who):
    names = [str(x) for x in tr["names"]]
    P = np.asarray(tr["positions"], float); k = names.index(who)
    return float(np.abs(P[:, k, 0] - P[0, k, 0]).max())


def _cls_v2(tr, ev):
    if not _hit(tr, "A", "B"):
        return "miss"
    rc, dc = _rise(tr, "C"), _travel(tr, "C")
    return "C_climbs" if rc >= 0.010 else ("C_pushed" if dc >= 0.020 else "C_stays")


_T2 = [("N020", "steel", "steel", "steel", 0.015, "a steel ball rolls down and hits two steel balls side by side at the bottom of the basin: the impulse passes through the front ball and the last ball climbs the opposite slope"),
       ("N021", "wood", "wood", "wood", 0.015, "a wooden ball rolls down and hits two wooden balls side by side at the bottom of the basin"),
       ("N022", "steel", "wood", "steel", 0.015, "a steel ball hits a 'light wooden ball + heavy steel ball': the wooden ball bounces back and forth in between"),
       ("N023", "nylon", "steel", "wood", 0.015, "a nylon ball hits a 'heavy steel ball + light wooden ball': the steel ball hardly moves and the last wooden ball is knocked away"),
       ("N024", "nylon", "nylon", "wood", 0.015, "a nylon ball hits a 'nylon ball + wooden ball'"),
       ("N025", "steel", "steel", "steel", 0.025, "a steel ball hits two steel balls 2.5 cm apart at the bottom of the basin: the front ball travels a little before it hits the rear one"),
       ("N026", "wood", "wood", "wood", 0.035, "a wooden ball hits two wooden balls 3.5 cm apart at the bottom of the basin"),
       ("N027", "steel", "nylon", "nylon", 0.025, "a steel ball hits two nylon balls 2.5 cm apart"),
       ("N028", "nylon", "wood", "steel", 0.015, "a nylon ball hits a 'wooden ball + steel ball'"),
       ("N029", "steel", "wood", "wood", 0.035, "a steel ball hits two wooden balls 3.5 cm apart")]


def _register2():
    for mid, am, bm, cm, gap, description in _T2:
        mechanism(mid=mid, bodies=3, group="v3-N2 a row of balls at the bottom of a basin", description=description, observables=["C", "T", "O", "P"],
                  outcomes=["C_climbs", "C_pushed", "C_stays", "miss"],
                  axes={"h": Axis(0.40, 0.95, unit="x drop", decision=True, why="release height of A (more impulse reaches the end ball)"),
                        "drop": Axis(0.05, 0.11, unit="m", why="slope drop (7.9-17 deg)"),
                        "flat": Axis(0.14, 0.26, unit="m", why="floor length; the two resting balls sit in the middle")},
                  claims=["touch A B", "touch B C"], gate_kwargs=G6_BASIN,
                  notes=f"basin ball row: A={am} B={bm} C={cm} gap={gap}")(_mk_v2(am, bm, cm, gap))
        classifier(mid)(_cls_v2)


#

def ridge(w: World, x0: float, rise: float, run: float = 0.08, y: float = 0.0) -> None:
    w.ramp("ridge_left", x0 - run / 2, y, run=run, drop=rise, width=BASIN_W, d=-1, mat="wood", kind="terrain")
    w.ramp("ridge_right", x0 + run / 2, y, run=run, drop=rise, width=BASIN_W - 0.004, d=+1, mat="wood", kind="terrain")


def _mk_v3(a_kind, a_mat, b_kind, b_mat):
    def build(p, w):
        w = new_world()
        g = basin(w, run=0.34, drop=p["drop"], flat=0.36)
        ridge(w, g["x0"], p["ridge"])
        x, z = on_left_slope(w, g, p["h"])
        if a_kind == "ball":
            put_ball_on_slope(w, "A", x, z, g["ang"], r=R_A, mat=a_mat, tint=0)
        else:
            put_cyl_on_slope(w, "A", x, z, g["ang"], r=0.030, h=0.070, mat=a_mat, tint=0)
        xb = g["x0"] + 0.13
        if b_kind == "ball":
            w.ball("B", xb, 0.0, r=R_B, mat=b_mat, tint=1)
        elif b_kind == "block":
            w.box("B", xb, 0.0, size=(0.05, 0.06, 0.05), mat=b_mat, tint=1)
        else:
            w.box("B", xb, 0.0, size=(0.024, 0.06, 0.10), mat=b_mat, tint=1)
        w.motion_axis_deg = 0.0
        return w
    return build


def _cls_v3(tr, ev):
    names = [str(x) for x in tr["names"]]
    P = np.asarray(tr["positions"], float); ia = names.index("A")
    crossed = bool(P[:, ia, 0].max() > 0.05)
    if not crossed:
        return "stays_left"
    return "crosses_hits_B" if _hit(tr, "A", "B") else "crosses_misses"


_T3 = [("N030", "ball", "steel", "ball", "wood", "can a steel ball get over the ridge in the middle of the basin and hit the wooden ball on the right"),
       ("N031", "ball", "wood", "ball", "wood", "a wooden ball crosses a ridge and hits a wooden ball"),
       ("N032", "ball", "nylon", "ball", "nylon", "a nylon ball crosses a ridge and hits a nylon ball"),
       ("N033", "ball", "steel", "block", "wood", "a steel ball crosses a ridge and hits a low wooden block"),
       ("N034", "ball", "wood", "domino", "wood", "a wooden ball crosses a ridge and hits an upright thin wooden block (a domino)"),
       ("N035", "cylinder", "wood", "ball", "wood", "a wooden cylinder crosses a ridge and hits a wooden ball (the cylinder has a larger moment of inertia and crosses less easily)"),
       ("N036", "cylinder", "nylon", "block", "wood", "a nylon cylinder crosses a ridge and hits a low wooden block"),
       ("N037", "ball", "steel", "domino", "wood", "a steel ball crosses a ridge and hits a domino"),
       ("N038", "ball", "nylon", "block", "nylon", "a nylon ball crosses a ridge and hits a nylon block"),
       ("N039", "cylinder", "steel", "ball", "steel", "a steel cylinder crosses a ridge and hits a steel ball")]


def _register3():
    for mid, ak, am, bk, bm, description in _T3:
        mechanism(mid=mid, bodies=2, group="v3-N3 crossing a ridge", description=description, observables=["C", "T", "X", "P"],
                  outcomes=["crosses_hits_B", "crosses_misses", "stays_left"],
                  axes={"h": Axis(0.30, 0.95, unit="x drop", decision=True, why="release height relative to the drop; the ridge is 0.35-0.7 of the drop: high enough passes, too low rolls back; the outcome flips here"),
                        "drop": Axis(0.06, 0.11, unit="m", why="basin slope drop (10-18 deg)"),
                        "ridge": Axis(0.02, 0.05, unit="m", why="ridge height (ridge slopes 8 cm horizontal span)")},
                  claims=["move A"], gate_kwargs=G6_BASIN,
                  notes=f"over the ridge: A={ak}({am}) B={bk}({bm})")(_mk_v3(ak, am, bk, bm))
        classifier(mid)(_cls_v3)


#

def _mk_v4(a_mat, c_mat, a_kind="ball", c_kind="ball"):
    def build(p, w):
        w = new_world()
        g = basin(w, run=0.36, drop=p["drop"], flat=p["flat"])
        xa, za = on_left_slope(w, g, p["hA"])
        xc, zc = on_right_slope(w, g, p["hA"] * p["ratio"])
        if a_kind == "ball":
            put_ball_on_slope(w, "A", xa, za, g["ang"], r=R_A, mat=a_mat, tint=0)
        else:
            put_cyl_on_slope(w, "A", xa, za, g["ang"], r=0.030, h=0.070, mat=a_mat, tint=0)
        if c_kind == "ball":
            put_ball_on_slope(w, "C", xc, zc, g["ang"], r=R_B, mat=c_mat, tint=2)
        else:
            put_cyl_on_slope(w, "C", xc, zc, g["ang"], r=0.030, h=0.070, mat=c_mat, tint=2)
        w.motion_axis_deg = 0.0
        return w
    return build


def _cls_v4(tr, ev):
    """On which side of the basin floor the balls end up: the side with more momentum pushes everything to the other side;
        read as the net displacement direction of the two centres of mass after the first collision.
    """
    hits = [e for e in ev if set(e["pair"]) == {"A", "C"}]
    if not hits:
        return "miss"
    names = [str(x) for x in tr["names"]]; P = np.asarray(tr["positions"], float)
    ia, ic = names.index("A"), names.index("C")
    f = int(hits[0]["t0"] * float(tr["fps"]))
    x_hit = float((P[f, ia, 0] + P[f, ic, 0]) / 2); x_end = float((P[-1, ia, 0] + P[-1, ic, 0]) / 2)
    d = x_end - x_hit
    return "pair_drifts_right" if d > 0.03 else ("pair_drifts_left" if d < -0.03 else "pair_stays")


_T4 = [("N040", "steel", "steel", "ball", "ball", "two steel balls are released at the same time from both sides of the basin, collide head-on at the bottom, climb the slopes, come back and collide again"),
       ("N041", "wood", "wood", "ball", "ball", "two wooden balls collide head-on"),
       ("N042", "nylon", "nylon", "ball", "ball", "two nylon balls collide head-on"),
       ("N043", "steel", "wood", "ball", "ball", "a steel ball and a wooden ball collide head-on: the wooden ball is knocked back"),
       ("N044", "wood", "nylon", "ball", "ball", "a wooden ball and a nylon ball collide head-on"),
       ("N045", "steel", "nylon", "ball", "ball", "a steel ball and a nylon ball collide head-on"),
       ("N046", "wood", "wood", "cylinder", "ball", "a wooden cylinder and a wooden ball collide head-on"),
       ("N047", "nylon", "nylon", "cylinder", "cylinder", "two nylon cylinders collide head-on"),
       ("N048", "steel", "steel", "ball", "cylinder", "a steel ball and a steel cylinder collide head-on"),
       ("N049", "wood", "steel", "cylinder", "ball", "a wooden cylinder and a steel ball collide head-on")]


def _register4():
    for mid, am, cm, ak, ck, description in _T4:
        ka = _k(ak, am, ck, cm); kc = _k(ck, cm, ak, am)
        h_hi = round(min(0.95, 0.9 / max(ka, kc) ** 2), 3)
        mechanism(mid=mid, bodies=2, group="v3-N4 opposing basin", description=description, observables=["C", "T", "D", "P"],
                  outcomes=["pair_drifts_right", "pair_drifts_left", "pair_stays", "miss"],
                  axes={"ratio": Axis(0.35, 1.0, unit="x", decision=True, why="release height of C / release height of A: a higher A pushes everything to the right, near 1 they stay in the middle; the outcome flips here"),
                        "hA": Axis(0.35, min(h_hi, 0.70), unit="x drop", why=f"release height of A (fraction of the drop; upper bound from the mass ratio so that the lighter ball is not knocked out of the basin)"),
                        "drop": Axis(0.05, 0.09, unit="m", why="slope drop"),
                        "flat": Axis(0.12, 0.24, unit="m", why="floor length")},
                  claims=["touch A C"], gate_kwargs=G6_BASIN,
                  notes=f"opposed basin: A={ak}({am}) C={ck}({cm})")(_mk_v4(am, cm, ak, ck))
        classifier(mid)(_cls_v4)


_register2()
_register3()
_register4()


#

R_BOB = 0.024


def _mk_v5(bob_mat, b_kind, b_mat, shift_axis=False):
    def build(p, w):
        w = new_world()
        g = basin(w, run=0.34, drop=p["drop"], flat=0.24)
        rb = R_B if b_kind == "ball" else 0.030
        xb = g["x0"] + (p["xb"] if shift_axis else 0.0)
        if b_kind == "ball":
            w.ball("B", xb, 0.0, r=rb, mat=b_mat, tint=1)
        else:
            w.cylinder("B", xb, 0.0, r=0.030, h=0.070, mat=b_mat, lying=True, roll_axis="y", tint=1)
        L = p["L"]
        w.pendulum("P", xb - (R_BOB + rb), 0.0, length=L, theta0_deg=p["theta0"], r=R_BOB, mat=bob_mat,
                   pivot_h=L + R_BOB + 0.004, tint=2, stand_sign=-1)
        w.motion_axis_deg = 0.0
        return w
    return build


def _cls_v5(tr, ev):
    if not _hit(tr, "P", "B"):
        return "miss"
    r = _rise(tr, "B")
    return "B_climbs_high" if r >= 0.020 else ("B_climbs" if r >= 0.008 else "B_barely")


_T5 = [("N050", "steel", "ball", "wood", "a steel pendulum bob swings down and hits the wooden ball at the bottom of the basin; the ball shuttles in the basin and is hit by the bob again"),
       ("N051", "steel", "ball", "steel", "a steel pendulum bob hits the steel ball at the bottom of the basin"),
       ("N052", "wood", "ball", "wood", "a wooden pendulum bob hits the wooden ball at the bottom of the basin"),
       ("N053", "nylon", "ball", "wood", "a nylon pendulum bob hits the wooden ball at the bottom of the basin"),
       ("N054", "steel", "ball", "nylon", "a steel pendulum bob hits the nylon ball at the bottom of the basin"),
       ("N055", "glass", "ball", "wood", "a glass pendulum bob hits the wooden ball at the bottom of the basin"),
       ("N056", "steel", "cylinder", "wood", "a steel pendulum bob hits the lying wooden cylinder at the bottom of the basin"),
       ("N057", "wood", "cylinder", "nylon", "a wooden pendulum bob hits the nylon cylinder at the bottom of the basin"),
       ("N058", "nylon", "ball", "nylon", "a nylon pendulum bob hits the nylon ball at the bottom of the basin"),
       ("N059", "steel", "cylinder", "nylon", "a steel pendulum bob hits the nylon cylinder at the bottom of the basin")]


_SHIFT5 = {"N051", "N052", "N053", "N057", "N058"}


def _register5():
    for mid, pm, bk, bm, description in _T5:
        sh = mid in _SHIFT5
        ax = {"theta0": Axis(18.0, 60.0, unit="deg", decision=True, why="release angle of the pendulum: larger angles swing faster and B climbs higher; the outcome flips here"),
              "L": Axis(0.16, 0.26, unit="m", why="pendulum length"),
              "drop": Axis(0.05, 0.10, unit="m", why="basin slope drop")}
        if sh:
            ax["xb"] = Axis(0.0, 0.08, unit="m", why="how far B (with the pendulum) is moved towards the right slope on the floor: closer to the slope climbs more easily")
        mechanism(mid=mid, bodies=2, group="v3-N5 pendulum over a basin", description=description, observables=["C", "T", "P"],
                  outcomes=["B_climbs_high", "B_climbs", "B_barely", "miss"],
                  axes=ax,
                  claims=["touch P B"], gate_kwargs={"G6_main_event_window": {"lo": 0.12}},
                  notes=f"pendulum in a basin: P=ball({pm}) B={bk}({bm})")(_mk_v5(pm, bk, bm, shift_axis=sh))
        classifier(mid)(_cls_v5)


#
#

def _mk_v13(a_kind, a_mat, b_kind, b_mat):
    def build(p, w):
        w = new_world()
        run, drop, flat, x0 = 0.30, p["drop"], 0.20, 0.12
        H = p["f"] * drop
        drop_l = max(H - 0.02, 0.012); run_l = run * drop_l / drop
        x_fl, x_fr = x0 - flat / 2, x0 + flat / 2
        w.ramp("basin_right", x_fr + run / 2, 0.0, run=run, drop=drop, width=BASIN_W, d=-1, mat="wood", kind="terrain")
        w.ramp("basin_left", x_fl - run_l / 2, 0.0, run=run_l, drop=drop_l, width=BASIN_W, d=+1, mat="wood", kind="terrain")
        x_top = x_fl - run_l
        ln = 0.12
        w.step("high_step", x_top + 0.005 - ln / 2, 0.0, size=(ln, 0.16, H), mat="wood")
        run_a, h_a = 0.12, p["h"]
        cx = x_top + 0.005 - ln - run_a / 2
        w.ramp("ramp:A", cx, 0.0, run=run_a, drop=h_a, width=0.14, d=+1, mat="wood", base_z=w.table_top_z + H)
        ang = math.atan2(h_a, run_a)
        xa = cx - run_a / 2 + 0.02
        za = w.ramp_z(cx=cx, run=run_a, drop=h_a, d=+1, at_x=xa) + H
        if a_kind == "ball":
            w.ball("A", xa, 0.0, r=R_A, mat=a_mat, z=za + R_A / math.cos(ang), tint=0)
        else:
            w.cylinder("A", xa, 0.0, r=0.030, h=0.070, mat=a_mat, lying=True, roll_axis="y", z=za + 0.030 / math.cos(ang), tint=0)
        if b_kind == "ball":
            w.ball("B", x0, 0.0, r=R_B, mat=b_mat, tint=1)
        elif b_kind == "block":
            w.box("B", x0, 0.0, size=(0.05, 0.06, 0.05), mat=b_mat, tint=1)
        else:
            w.cylinder("B", x0, 0.0, r=0.030, h=0.070, mat=b_mat, lying=True, roll_axis="y", tint=1)
        w.motion_axis_deg = 0.0
        return w
    return build


def _mk_cls13(b_kind):
    def cls(tr, ev):
        if not _hit(tr, "A", "B"):
            return "miss"
        r, d = _rise(tr, "B"), _travel(tr, "B")
        if b_kind == "block":
            return "B_pushed" if d >= 0.04 else "B_stays"
        return "B_climbs" if r >= 0.010 else ("B_pushed" if d >= 0.08 else "B_stays")
    return cls


def _mass13(kind, mat):
    rho = MATERIALS[mat]["rho"]
    if kind == "ball":
        return 4 / 3 * math.pi * R_A ** 3 * rho
    if kind == "block":
        return 0.05 * 0.06 * 0.05 * rho
    return math.pi * 0.030 ** 2 * 0.070 * rho


_T13 = [("N130", "ball", "steel", "ball", "steel", "a steel ball rolls along a high step, drops over its edge into the basin and hits the steel ball at the bottom"),
        ("N131", "ball", "wood", "ball", "wood", "a wooden ball drops into the basin and hits a wooden ball"),
        ("N132", "ball", "nylon", "block", "wood", "a nylon ball drops into the basin and hits the wooden block at the bottom"),
        ("N133", "ball", "steel", "block", "steel", "a steel ball drops into the basin and hits a steel block"),
        ("N134", "ball", "steel", "cylinder", "steel", "a steel ball drops into the basin and hits a lying steel cylinder"),
        ("N135", "cylinder", "wood", "ball", "wood", "a wooden cylinder drops into the basin and hits a wooden ball"),
        ("N136", "ball", "glass", "ball", "glass", "a glass ball drops into the basin and hits a glass ball"),
        ("N137", "ball", "wood", "block", "nylon", "a wooden ball drops into the basin and hits a nylon block"),
        ("N138", "cylinder", "nylon", "cylinder", "nylon", "a nylon cylinder drops into the basin and hits a nylon cylinder"),
        ("N139", "ball", "nylon", "ball", "steel", "a nylon ball drops into the basin and hits a steel ball")]


def _register13():
    for mid, ak, am, bk, bm, description in _T13:
        assert bk == "block" or _mass13(bk, bm) >= 0.95 * _mass13(ak, am), (mid, "the target must not be lighter than the body that hits it")
        mechanism(mid=mid, bodies=2, group="v3-N13 step into a basin", description=description, observables=["C", "T", "P"],
                  outcomes=["B_climbs", "B_pushed", "B_stays", "miss"],
                  axes={"f": Axis(0.35, 0.62, unit="x basin depth", decision=True, why="height of the upper platform as a fraction of the basin depth: higher platforms drop the ball faster onto the slope; the outcome flips here"),
                        "h": Axis(0.010, 0.040, unit="m", why="drop of the launch ramp on the platform (0.12 m long, 4.8-18.4 deg)"),
                        "drop": Axis(0.06, 0.09, unit="m", why="drop of the basin's right slope (the left slope stops 2 cm below the platform)")},
                  claims=["touch A B"], gate_kwargs={"G6_main_event_window": {"lo": 0.4, "hi": 4.5}},
                  notes=f"step into basin: A={ak}({am}) B={bk}({bm})")(_mk_v13(ak, am, bk, bm))
        classifier(mid)(_mk_cls13(bk))


#

def _mk_v21(a_kind, a_mat, f1, f2):
    def build(p, w):
        w = new_world()
        g = basin(w, run=0.34, drop=p["drop"], flat=0.56)
        ridge(w, g["x0"] - 0.14, f1 * p["drop"])
        ridge(w, g["x0"] + 0.14, f2 * p["drop"])
        x, z = on_left_slope(w, g, p["h"])
        if a_kind == "ball":
            put_ball_on_slope(w, "A", x, z, g["ang"], r=R_A, mat=a_mat, tint=0)
        else:
            put_cyl_on_slope(w, "A", x, z, g["ang"], r=0.030, h=0.070, mat=a_mat, tint=0)
        w.motion_axis_deg = 0.0
        return w
    return build


def _cls_v21(tr, ev):
    names = [str(x) for x in tr["names"]]
    P = np.asarray(tr["positions"], float); ia = names.index("A")
    xm = float(P[:, ia, 0].max()) - HIT_X
    return "reaches_right" if xm > 0.16 else ("reaches_middle" if xm > -0.12 else "stays_left")


_T21 = [("N210", "ball", "steel", 0.30, 0.60, "a steel ball is released from the left slope: does it cross one ridge or both ridges at the bottom of the basin"),
        ("N211", "ball", "wood", 0.30, 0.60, "a wooden ball: one ridge or two"),
        ("N212", "ball", "nylon", 0.30, 0.60, "a nylon ball: one ridge or two"),
        ("N213", "ball", "glass", 0.25, 0.55, "a glass ball crosses two slightly lower ridges"),
        ("N214", "cylinder", "wood", 0.30, 0.60, "a lying wooden cylinder: one ridge or two (larger moment of inertia, crosses less easily)"),
        ("N215", "cylinder", "nylon", 0.25, 0.55, "a nylon cylinder crosses two low ridges"),
        ("N216", "cylinder", "steel", 0.30, 0.60, "a steel cylinder: one ridge or two"),
        ("N217", "ball", "steel", 0.35, 0.65, "a steel ball crosses two slightly higher ridges"),
        ("N218", "ball", "wood", 0.25, 0.55, "a wooden ball crosses two low ridges"),
        ("N219", "ball", "nylon", 0.35, 0.65, "a nylon ball crosses two high ridges")]


def _register21():
    for mid, ak, am, f1, f2, description in _T21:
        mechanism(mid=mid, bodies=1, group="v3-N21 double ridge", description=description, observables=["D", "T"],
                  outcomes=["stays_left", "reaches_middle", "reaches_right"],
                  axes={"h": Axis(0.30, 0.95, unit="x drop", decision=True, why=f"release height of A on the left slope (fraction of the drop); the first ridge is {f1:.2f} and the second {f2:.2f} times the drop: low releases do not pass the first ridge, medium pass one, high pass both; the outcome flips here"),
                        "drop": Axis(0.06, 0.10, unit="m", why="basin slope drop (slope 0.34 m, 10-16 deg)")},
                  claims=["move A"], gate_kwargs=G6_BASIN,
                  notes=f"double ridge: A={ak}({am}) ridges {f1}/{f2} x drop")(_mk_v21(ak, am, f1, f2))
        classifier(mid)(_cls_v21)


#

def _mk_v16(a_mat, c_kind, c_mat, n_dom):
    def build(p, w):
        w = new_world()
        g = basin(w, run=0.34, drop=p["drop"], flat=0.30)
        x, z = on_left_slope(w, g, p["h"])
        put_ball_on_slope(w, "A", x, z, g["ang"], r=R_A, mat=a_mat, tint=0)
        sz = (0.018, 0.050, 0.085)
        x_first = g["x0"] - 0.09
        names = ["D1", "D2", "D3"][:n_dom]
        for i, nm in enumerate(names):
            w.box(nm, x_first + i * p["pitch"], 0.0, size=sz, mat="wood", tint=1)
        x_last = x_first + (n_dom - 1) * p["pitch"]
        rc = 0.030
        xc = x_last + sz[0] / 2 + p["gap_c"] + rc
        if c_kind == "ball":
            w.ball("C", xc, 0.0, r=rc, mat=c_mat, tint=2)
        else:
            w.cylinder("C", xc, 0.0, r=0.028, h=0.070, mat=c_mat, lying=True, roll_axis="y", tint=2)
        w.motion_axis_deg = 0.0
        return w
    return build


def _cls_v16(tr, ev):
    names = [str(x) for x in tr["names"]]
    doms = [n for n in names if n.startswith("D")]
    fallen = [n for n in doms if _tilt(tr, n) >= 45.0]
    if not _hit(tr, "A", doms[0]):
        return "miss"
    if len(fallen) < len(doms):
        return "chain_breaks"
    return "C_released" if _travel(tr, "C") >= 0.04 else "chain_falls_C_stays"


def _tilt(tr, who):
    names = [str(x) for x in tr["names"]]
    q = np.asarray(tr["quaternions"], float)[-1, names.index(who)]
    return float(np.degrees(np.arccos(np.clip(1 - 2 * (q[1] * q[1] + q[2] * q[2]), -1.0, 1.0))))


_T16 = [("N160", "steel", "ball", "wood", 2, "a steel ball rolls into the basin and knocks over two dominoes; the last one pushes the wooden ball up the right slope"),
        ("N161", "wood", "ball", "wood", 2, "a wooden ball knocks over two dominoes, which push a wooden ball"),
        ("N162", "steel", "ball", "steel", 2, "a steel ball knocks over two dominoes, which push a steel ball (it hardly moves)"),
        ("N163", "nylon", "ball", "nylon", 2, "a nylon ball knocks over two dominoes, which push a nylon ball"),
        ("N164", "steel", "cylinder", "wood", 2, "a steel ball knocks over two dominoes, which push a lying wooden cylinder"),
        ("N165", "wood", "cylinder", "wood", 2, "a wooden ball knocks over two dominoes, which push a wooden cylinder"),
        ("N166", "steel", "ball", "nylon", 2, "a steel ball knocks over two dominoes, which push a nylon ball"),
        ("N167", "glass", "ball", "wood", 2, "a glass ball knocks over two dominoes, which push a wooden ball"),
        ("N168", "nylon", "cylinder", "nylon", 2, "a nylon ball knocks over two dominoes, which push a nylon cylinder"),
        ("N169", "glass", "cylinder", "wood", 2, "a glass ball knocks over two dominoes, which push a wooden cylinder")]


def _register16():
    for mid, am, ck, cm, nd, description in _T16:
        mechanism(mid=mid, bodies=2 + nd, group="v3-N16 dominoes push a ball into a basin", description=description, observables=["C", "O", "X", "T"],
                  outcomes=["C_released", "chain_falls_C_stays", "chain_breaks", "miss"],
                  axes={"pitch": Axis(0.06, 0.125, unit="m", decision=True, why="domino spacing (dominoes 85 mm high): small spacing falls to the end, large spacing stops at some block; the outcome flips here"),
                        "gap_c": Axis(0.012, 0.035, unit="m", why="gap between the last domino and ball C"),
                        "h": Axis(0.50, 0.95, unit="x drop", why="release height of A"),
                        "drop": Axis(0.05, 0.09, unit="m", why="basin slope drop")},
                  claims=["touch A D1"], gate_kwargs=G6_BASIN,
                  notes=f"dominoes push a ball into the basin: A=ball({am}) dominoes x{nd} C={ck}({cm})")(_mk_v16(am, ck, cm, nd))
        classifier(mid)(_cls_v16)


_register5()
_register13()
_register21()
_register16()


#

def _mk_v11(a_kind, a_mat, flap_mat, flap_len):
    def build(p, w):
        w = new_world()
        g = basin(w, run=0.34, drop=p["drop"], flat=0.26)
        x, z = on_left_slope(w, g, p["h"])
        if a_kind == "ball":
            put_ball_on_slope(w, "A", x, z, g["ang"], r=R_A, mat=a_mat, tint=0)
        else:
            put_cyl_on_slope(w, "A", x, z, g["ang"], r=0.030, h=0.070, mat=a_mat, tint=0)
        w.hanging_flap("F", g["x0"], 0.0, length=flap_len, width=0.11, thick=p["t"], clearance=0.006, mat=flap_mat, tint=3)
        w.motion_axis_deg = 0.0
        return w
    return build


def _cls_v11(tr, ev):
    names = [str(x) for x in tr["names"]]; P = np.asarray(tr["positions"], float); ia = names.index("A")
    x = P[:, ia, 0]
    crossings = int((np.diff(np.sign(x - HIT_X)) != 0).sum())
    if not _hit(tr, "A", "F"):
        return "miss"
    return "crosses_twice_plus" if crossings >= 2 else ("crosses_once" if crossings == 1 else "blocked")


_T11 = [("N110", "ball", "steel", "wood", 0.10, "a steel ball rolls down the left slope of the basin and pushes open the wooden plate hanging at the bottom, climbs the right slope, comes back and pushes it again"),
        ("N111", "ball", "wood", "wood", 0.10, "a wooden ball shuttles in the basin and pushes a wooden hinged plate"),
        ("N112", "ball", "nylon", "wood", 0.10, "a nylon ball shuttles in the basin and pushes a wooden hinged plate"),
        ("N113", "ball", "steel", "nylon", 0.10, "a steel ball shuttles in the basin and pushes a plastic hinged plate"),
        ("N114", "ball", "wood", "nylon", 0.10, "a wooden ball shuttles in the basin and pushes a plastic hinged plate"),
        ("N115", "ball", "glass", "wood", 0.10, "a glass ball shuttles in the basin and pushes a wooden hinged plate"),
        ("N116", "ball", "steel", "wood", 0.12, "a steel ball shuttles in the basin and pushes a longer wooden hinged plate"),
        ("N117", "ball", "nylon", "nylon", 0.09, "a nylon ball shuttles in the basin and pushes a small plastic hinged plate"),
        ("N118", "ball", "wood", "wood", 0.08, "a wooden ball shuttles in the basin and pushes a small wooden hinged plate"),
        ("N119", "ball", "glass", "nylon", 0.12, "a glass ball shuttles in the basin and pushes a large plastic hinged plate")]


_LIGHT11 = {"N111", "N112", "N114", "N117", "N118", "N119"}


def _register11():
    for mid, ak, am, fm, fl, description in _T11:
        light = mid in _LIGHT11
        mechanism(mid=mid, bodies=1, group="v3-N11 hinged plate in a basin", description=description, observables=["C", "X", "O", "T"],
                  outcomes=["crosses_twice_plus", "crosses_once", "blocked", "miss"],
                  axes={"h": Axis(0.45 if light else 0.35, 0.90 if light else 0.95, unit="x drop", decision=True,
                                  why="release height: more energy pushes the hanging plate open more times; the outcome flips here"),
                        "t": Axis(0.003 if light else 0.006, 0.006 if light else 0.012, unit="m", why="plate thickness"),
                        "drop": Axis(0.06, 0.10 if light else 0.11, unit="m", why="basin slope drop")},
                  claims=["move A"], gate_kwargs=G6_BASIN,
                  notes=f"hanging plate in a basin: A={ak}({am}) plate={fm} length {fl}")(_mk_v11(ak, am, fm, fl))
        classifier(mid)(_cls_v11)


_register11()

