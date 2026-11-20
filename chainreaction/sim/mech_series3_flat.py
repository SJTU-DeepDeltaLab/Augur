"""Third-series families built from existing blocks: posts deflecting a ball, passing between two posts, a slider
crossing a smooth plate, rolling down a step, oblique return ramp with a rear-end hit, blocks on a gentle slope.
"""
from __future__ import annotations

import math

import numpy as np

from .mech_series2_lib import HIT_X, SHARED_RUN, _half_of, _place, incident, new_world, target
from .spec import Axis, classifier, mechanism
from .world import World

R_POST = 0.012


def catch_ramp(w: World, x_foot: float, *, rise: float = 0.06, run: float = 0.25) -> None:
    """Far back-stop ramp (descends along -x, i.e. climbs towards +x): whatever rolls there climbs up and rolls back, keeping
        flat families on the table.
    """
    w.ramp("catch_ramp", x_foot + run / 2, 0.0, run=run, drop=rise, width=0.24, d=-1, mat="wood", kind="terrain")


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


def _tilt_end(tr, who) -> float:
    names = [str(x) for x in tr["names"]]
    q = np.asarray(tr["quaternions"], float)[-1, names.index(who)]
    return float(np.degrees(np.arccos(np.clip(1 - 2 * (q[1] * q[1] + q[2] * q[2]), -1.0, 1.0))))


#

def _mk_post(inc_kind, inc_mat, r_post):
    def build(p, w):
        w = new_world(wide=True)
        rs = _half_of(inc_kind) + r_post
        incident(w, "A", inc_kind, v=p["v"], y=p["off"] * rs, mat=inc_mat, tint=0)
        w.post("post", HIT_X, 0.0, r=r_post, h=0.07, mat="wood")
        catch_ramp(w, HIT_X + 0.30, rise=0.07)
        w.motion_axis_deg = 0.0
        return w
    return build


def _cls_post(tr, ev):
    names = [str(x) for x in tr["names"]]; P = np.asarray(tr["positions"], float); ia = names.index("A")
    if not any(k.endswith("prop:post") for d in tr["frame_contacts"] for k in d if k.startswith("A|")):
        return "misses_post"
    y = float(P[-1, ia, 1]); x = float(P[-1, ia, 0])
    if x < HIT_X + 0.02 and abs(y) < 0.05:
        return "stops_at_post"
    return "deflects_left" if y > 0 else "deflects_right"


_T8 = [("N080", "ball", "steel", 0.012, "a steel ball hits a thin post: a central hit stops it in front of the post, an off-center hit guides it away to one side"),
       ("N081", "ball", "wood", 0.012, "a wooden ball hits a thin post; an off-center hit guides it away"),
       ("N082", "ball", "nylon", 0.012, "a nylon ball hits a thin post"),
       ("N083", "ball", "steel", 0.020, "a steel ball hits a thick post (radius 20 mm)"),
       ("N084", "ball", "wood", 0.020, "a wooden ball hits a thick post"),
       ("N085", "ball", "glass", 0.012, "a glass ball hits a thin post"),
       ("N086", "ball", "nylon", 0.020, "a nylon ball hits a thick post"),
       ("N087", "ball", "steel", 0.030, "a steel ball hits an even thicker post (radius 30 mm)"),
       ("N088", "ball", "wood", 0.030, "a wooden ball hits an even thicker post"),
       ("N089", "ball", "glass", 0.020, "a glass ball hits a thick post")]


def _reg8():
    for mid, ik, im, rp, description in _T8:
        mechanism(mid=mid, bodies=1, group="v3-N8 deflection at a post", description=description, observables=["C", "D", "X"],
                  outcomes=["deflects_left", "stops_at_post", "deflects_right", "misses_post"],
                  axes={"off": Axis(-0.80, 0.80, unit="R_sum", decision=True, why="lateral offset of the ball from the post (ball radius + post radius = 1): negative offsets deflect left, positive right, near 0 the ball stops in front of the post; the outcome flips here"),
                        "v": Axis(0.40, 0.65, unit="m/s", why="speed on reaching the post")},
                  claims=["move A"], gate_kwargs={"G4_unexplained_turn": {"cum_deg": 40.0, "deg": 25.0}},
                  notes=f"post deflection: A={ik}({im}) post r={rp}")(_mk_post(ik, im, rp))
        classifier(mid)(_cls_post)


#

def _mk_gap(inc_kind, inc_mat, tgt_kind, tgt_mat):
    def build(p, w):
        w = new_world()
        r = _half_of(inc_kind)
        incident(w, "A", inc_kind, v=p["v"], y=p["off"] * r, mat=inc_mat, tint=0)
        half = p["gap"] * r + R_POST
        w.post("postL", HIT_X, +half, r=R_POST, h=0.06, mat="wood")
        w.post("postR", HIT_X, -half, r=R_POST, h=0.06, mat="wood")
        target(w, "B", tgt_kind, x=HIT_X + p["dx"], y=0.0, mat=tgt_mat, tint=1)
        catch_ramp(w, HIT_X + p["dx"] + 0.14, rise=0.07)
        w.motion_axis_deg = 0.0
        return w
    return build


def _cls_gap(tr, ev):
    if _hit(tr, "A", "B"):
        return "passes_hits_B"
    x = float(_final(tr, "A")[0])
    return "passes_misses" if x > HIT_X + 0.05 else "blocked"


_T9 = [("N090", "ball", "steel", "ball", "wood", "can a steel ball pass through the gap between two posts and hit the wooden ball"),
       ("N091", "ball", "wood", "low_block", "wood", "a wooden ball passes through a gap and hits a low wooden block"),
       ("N092", "ball", "nylon", "domino", "wood", "a nylon ball passes through a gap and hits a domino"),
       ("N093", "ball", "steel", "lying_cylinder", "wood", "a steel ball passes through a gap and hits a lying cylinder"),
       ("N094", "cylinder", "wood", "ball", "wood", "a wooden cylinder passes through a gap and hits a wooden ball (the cylinder is wider than the ball and passes less easily)"),
       ("N095", "ball", "glass", "ball", "nylon", "a glass ball passes through a gap and hits a nylon ball"),
       ("N096", "ball", "wood", "standing_cylinder", "wood", "a wooden ball passes through a gap and knocks over a standing cylinder"),
       ("N097", "ball", "steel", "domino", "wood", "a steel ball passes through a gap and knocks over a domino"),
       ("N098", "cylinder", "nylon", "low_block", "wood", "a nylon cylinder passes through a gap and hits a low wooden block"),
       ("N099", "ball", "nylon", "ball", "wood", "a nylon ball passes through a gap and hits a wooden ball")]


def _reg9():
    for mid, ik, im, tk, tm, description in _T9:
        wide = 1.30 if ik == "cylinder" else 1.0
        mechanism(mid=mid, bodies=2, group="v3-N9 gap between two posts", description=description, observables=["C", "X", "D"],
                  outcomes=["passes_hits_B", "passes_misses", "blocked"],
                  axes={"gap": Axis(0.70 * wide, 1.35 * wide, unit="x radius", decision=True, why="half width of the gap / ball radius: > 1 passes, < 1 gets stuck or bounces off; the outcome flips here"),
                        "v": Axis(0.40, 0.70, unit="m/s", why="speed at the gap entrance"),
                        "off": Axis(-0.15, 0.15, unit="x radius", why="small offset of the ball from the centre line"),
                        "dx": Axis(0.16, 0.26, unit="m", why="distance of the target behind the gap")},
                  claims=["move A"], notes=f"two-post gap: A={ik}({im}) B={tk}({tm})")(_mk_gap(ik, im, tk, tm))
        classifier(mid)(_cls_gap)


#

def _mk_slick(inc_mat, tgt_kind, tgt_mat):
    def build(p, w):
        w = new_world()
        incident(w, "A", "block", v=p["v"], mat=inc_mat, tint=0)
        L = p["L"]
        w.patch("smooth_plate", HIT_X + L / 2 - 0.03, 0.0, size_xy=(L, 0.16), mu=0.05, mat="glass")
        target(w, "B", tgt_kind, x=HIT_X + L - 0.03 + p["dx"], y=0.0, mat=tgt_mat, tint=1)
        catch_ramp(w, HIT_X + L + p["dx"] + 0.16, rise=0.06)
        w.motion_axis_deg = 0.0
        return w
    return build


def _cls_slick(tr, ev):
    if not _hit(tr, "A", "B"):
        return "stops_short"
    d = _travel(tr, "B")
    return "B_pushed_far" if d >= 0.10 else "B_nudged"


_T10 = [("N100", "nylon", "ball", "wood", "a nylon sliding block slides across a smooth plate; the longer the plate, the faster it reaches the wooden ball"),
        ("N101", "nylon", "low_block", "wood", "a nylon sliding block crosses a smooth plate and hits a low wooden block"),
        ("N102", "wood", "ball", "wood", "a wooden sliding block crosses a smooth plate and hits a wooden ball"),
        ("N103", "nylon", "domino", "wood", "a nylon sliding block crosses a smooth plate and hits a domino"),
        ("N104", "wood", "domino", "wood", "a wooden sliding block crosses a smooth plate and hits a domino"),
        ("N105", "nylon", "lying_cylinder", "wood", "a nylon sliding block crosses a smooth plate and hits a lying cylinder"),
        ("N106", "nylon", "ball", "nylon", "a nylon sliding block crosses a smooth plate and hits a nylon ball"),
        ("N107", "wood", "low_block", "nylon", "a wooden sliding block crosses a smooth plate and hits a nylon block"),
        ("N108", "nylon", "standing_cylinder", "wood", "a nylon sliding block crosses a smooth plate and knocks over a standing cylinder"),
        ("N109", "wood", "ball", "steel", "a wooden sliding block crosses a smooth plate and hits a steel ball")]


def _reg10():
    for mid, im, tk, tm, description in _T10:
        mechanism(mid=mid, bodies=2, group="v3-N10 sliding block across a smooth plate", description=description, observables=["C", "X", "P"],
                  outcomes=["B_pushed_far", "B_nudged", "stops_short"],
                  axes={"L": Axis(0.04, 0.24, unit="m", decision=True, why="length of the smooth plate: longer plates deliver the slider faster to the target; the outcome flips here"),
                        "v": Axis(0.30, 0.50, unit="m/s", why="speed of the slider entering the plate (the slider's launch ramp delivers at most 0.50 m/s)"),
                        "dx": Axis(0.02, 0.05, unit="m", why="distance of the target from the plate's rear edge (sliders stop within centimetres on the table)")},
                  claims=["move A"], notes=f"slider over a smooth plate: A=block({im}) B={tk}({tm})")(_mk_slick(im, tk, tm))
        classifier(mid)(_cls_slick)


#

def _mk_step(inc_kind, inc_mat, tgt_kind, tgt_mat):
    def build(p, w):
        w = new_world()
        H, run, ln = p["H"], 0.24, p["len"]
        top = w.table_top_z + H
        x_edge = HIT_X
        w.step("step", x_edge - ln / 2, 0.0, size=(ln, 0.16, H), mat="wood")
        cx = x_edge - ln - run / 2
        w.ramp("ramp:A", cx, 0.0, run=run, drop=p["h"], width=0.14, d=+1, mat="wood", base_z=top)
        ang = math.atan2(p["h"], run)
        x0 = cx - run / 2 + 0.02
        z0 = w.ramp_z(cx=cx, run=run, drop=p["h"], d=+1, at_x=x0) + H
        half = _half_of(inc_kind)
        _place(w, "A", inc_kind, x=x0, y=0.0, v=0.0, mat=inc_mat, tint=0, z=z0 + half / math.cos(ang), pitch_deg=math.degrees(ang))
        target(w, "B", tgt_kind, x=x_edge + p["dx"], y=0.0, mat=tgt_mat, tint=1)
        catch_ramp(w, x_edge + p["dx"] + 0.30, rise=0.06)
        w.motion_axis_deg = 0.0
        return w
    return build


def _cls_step(tr, ev):
    if not _hit(tr, "A", "B"):
        return "miss"
    d = _travel(tr, "B")
    return "B_far" if d >= 0.30 else ("B_short" if d >= 0.08 else "B_stays")


_T12 = [("N120", "ball", "steel", "ball", "wood", "a steel ball rolls along a high step, drops over its edge and hits the wooden ball below the step"),
        ("N121", "ball", "wood", "ball", "wood", "a wooden ball rolls down a step and hits a wooden ball"),
        ("N122", "ball", "nylon", "low_block", "wood", "a nylon ball rolls down a step and hits a low wooden block"),
        ("N123", "ball", "steel", "domino", "wood", "a steel ball rolls down a step and knocks over a domino"),
        ("N124", "ball", "steel", "lying_cylinder", "wood", "a steel ball rolls down a step and hits a lying cylinder"),
        ("N125", "cylinder", "wood", "ball", "wood", "a wooden cylinder rolls down a step and hits a wooden ball"),
        ("N126", "ball", "wood", "domino", "wood", "a wooden ball rolls down a step and hits a domino"),
        ("N127", "ball", "nylon", "ball", "nylon", "a nylon ball rolls down a step and hits a nylon ball"),
        ("N128", "ball", "glass", "low_block", "wood", "a glass ball rolls down a step and hits a low wooden block"),
        ("N129", "cylinder", "nylon", "lying_cylinder", "wood", "a nylon cylinder rolls down a step and hits a lying wooden cylinder")]


def _reg12():
    for mid, ik, im, tk, tm, description in _T12:
        mechanism(mid=mid, bodies=2, group="v3-N12 rolling down a step", description=description, observables=["C", "T", "P"],
                  outcomes=["B_far", "B_short", "B_stays", "miss"],
                  axes={"H": Axis(0.015, 0.05, unit="m", decision=True, why="step height: higher drops hit harder"),
                        "h": Axis(0.008, 0.025, unit="m", why="drop of the launch ramp on the platform"),
                        "len": Axis(0.12, 0.28, unit="m", why="length of the upper platform"),
                        "dx": Axis(0.06, 0.14, unit="m", why="distance of the target from the step edge")},
                  claims=["touch A B"], gate_kwargs={"G6_main_event_window": {"lo": 0.5}},
                  notes=f"down a step: A={ik}({im}) B={tk}({tm})")(_mk_step(ik, im, tk, tm))
        classifier(mid)(_cls_step)


#

def _mk_yawreturn(inc_kind, inc_mat, tgt_kind, tgt_mat, tgt_y):
    def build(p, w):
        w = new_world()
        incident(w, "A", inc_kind, v=p["v"], mat=inc_mat, tint=0)
        target(w, "B", tgt_kind, x=HIT_X + p["xb"], y=tgt_y, mat=tgt_mat, tint=1)
        w.ramp("return_ramp", HIT_X + p["dend"] + 0.15, 0.0, run=0.30, drop=p["rise"], width=0.30, d=-1, mat="wood", yaw_deg=p["yaw"], kind="terrain")
        w.motion_axis_deg = 0.0
        return w
    return build


def _cls_yawreturn(tr, ev):
    """Returns to hit B / passes B on the inner side / passes on the outer side, monotonic in the yaw angle."""
    hits = [e for e in ev if set(e["pair"]) == {"A", "B"}]
    names = [str(x) for x in tr["names"]]; P = np.asarray(tr["positions"], float); ia, ib = names.index("A"), names.index("B")
    if hits:
        return "hits_B"
    xb = float(P[0, ib, 0]); back = [f for f in range(len(P)) if f > 12 and P[f, ia, 0] <= xb and P[f - 1, ia, 0] > xb]
    if not back:
        return "no_return"
    y = float(P[back[0], ia, 1]); yb = float(P[0, ib, 1])
    return "passes_inside" if abs(y) < abs(yb) else "passes_outside"


_T14 = [("N140", "ball", "steel", "ball", "wood", -0.075, "a steel ball passes beside a wooden ball, climbs an obliquely placed return ramp and comes back on a shifted line to hit the wooden ball"),
        ("N141", "ball", "wood", "ball", "wood", -0.075, "a wooden ball passes a wooden ball, climbs an oblique return ramp and comes back to hit it"),
        ("N142", "ball", "nylon", "low_block", "wood", -0.080, "a nylon ball passes a low wooden block and comes back to hit it"),
        ("N143", "ball", "steel", "domino", "wood", -0.075, "a steel ball passes a domino and comes back to knock it over"),
        ("N144", "ball", "wood", "lying_cylinder", "wood", -0.085, "a wooden ball passes a lying cylinder and comes back to hit it"),
        ("N145", "ball", "glass", "ball", "nylon", -0.075, "a glass ball passes a nylon ball and comes back to hit it"),
        ("N146", "ball", "steel", "standing_cylinder", "wood", -0.075, "a steel ball passes a standing cylinder and comes back to knock it over"),
        ("N147", "ball", "nylon", "ball", "wood", -0.075, "a nylon ball passes a wooden ball and comes back to hit it"),
        ("N148", "ball", "wood", "domino", "wood", -0.075, "a wooden ball passes a domino and comes back to knock it over"),
        ("N149", "ball", "steel", "low_block", "nylon", -0.080, "a steel ball passes a nylon block and comes back to hit it")]


def _reg14():
    for mid, ik, im, tk, tm, ty, description in _T14:
        mechanism(mid=mid, bodies=2, group="v3-N14 oblique return ramp", description=description, observables=["C", "T", "D"],
                  outcomes=["passes_inside", "hits_B", "passes_outside", "no_return"],
                  axes={"yaw": Axis(1.0, 12.0, unit="deg", decision=True, why="yaw of the return ramp (the return line turns about 1.5 times as much): too little passes inside the target, just right hits it, too much passes outside; the outcome flips here"),
                        "v": Axis(0.55, 0.75, unit="m/s", why="speed when passing the target"),
                        "xb": Axis(0.0, 0.06, unit="m", why="distance of the target from the collision point"),
                        "dend": Axis(0.20, 0.30, unit="m", why="distance of the return ramp from the collision point"),
                        "rise": Axis(0.07, 0.10, unit="m", why="height of the return ramp")},
                  claims=["move A"], gate_kwargs={"G6_main_event_window": {"hi": 5.0}},
                  notes=f"oblique return ramp: A={ik}({im}) B={tk}({tm}) y={ty}")(_mk_yawreturn(ik, im, tk, tm, ty))
        classifier(mid)(_cls_yawreturn)


#

def _mk_slope(inc_kind, inc_mat, blk_kind, blk_mat):
    def build(p, w):
        w = new_world()
        run, drop = 0.60, p["drop"]
        cx = HIT_X - run / 2 + 0.15
        w.ramp("gentle_ramp", cx, 0.0, run=run, drop=drop, width=0.16, d=+1, mat="wood")
        ang = math.atan2(drop, run)
        xa = cx - run / 2 + 0.02
        za = w.ramp_z(cx=cx, run=run, drop=drop, d=+1, at_x=xa)
        half = _half_of(inc_kind)
        _place(w, "A", inc_kind, x=xa, y=0.0, v=0.0, mat=inc_mat, tint=0, z=za + half / math.cos(ang), pitch_deg=math.degrees(ang))
        xb = cx - run / 2 + p["fb"] * run
        zb = w.ramp_z(cx=cx, run=run, drop=drop, d=+1, at_x=xb)
        sz = {"tall": (0.030, 0.050, 0.070), "t2": (0.028, 0.050, 0.072), "t3": (0.030, 0.050, 0.078), "t4": (0.026, 0.050, 0.065), "t5": (0.029, 0.050, 0.075)}[blk_kind]
        w.box("B", xb, 0.0, size=sz, mat=blk_mat, z=zb + sz[2] / 2 / math.cos(ang), pitch_deg=math.degrees(ang), tint=1)
        w.ramp("return_ramp", cx + run / 2 + 0.12 + 0.15, 0.0, run=0.30, drop=p["rise"], width=0.16, d=-1, mat="wood", kind="terrain")
        w.motion_axis_deg = 0.0
        return w
    return build


def _cls_slope(tr, ev):
    if not _hit(tr, "A", "B"):
        return "miss"
    if _tilt_end(tr, "B") >= 45.0:
        return "B_topples"
    return "B_slides" if _travel(tr, "B") >= 0.02 else "B_stays"


_T18 = [("N180", "ball", "steel", "tall", "wood", "a steel ball rolls down a gentle ramp and hits a tall wooden block standing on it: does the block fall, or slide a little and stop"),
        ("N181", "ball", "wood", "tall", "wood", "a wooden ball rolls down a gentle ramp and hits a tall wooden block"),
        ("N182", "ball", "nylon", "t2", "wood", "a nylon ball rolls down a gentle ramp and hits a tall wooden block"),
        ("N183", "ball", "steel", "t3", "wood", "a steel ball rolls down a gentle ramp and hits a wider and taller wooden block"),
        ("N184", "ball", "wood", "t4", "wood", "a wooden ball rolls down a gentle ramp and hits a slightly narrower wooden block"),
        ("N185", "ball", "steel", "t5", "nylon", "a steel ball rolls down a gentle ramp and hits a tall nylon block"),
        ("N186", "cylinder", "wood", "tall", "wood", "a wooden cylinder rolls down a gentle ramp and hits a tall wooden block"),
        ("N187", "cylinder", "nylon", "t2", "wood", "a nylon cylinder rolls down a gentle ramp and hits a tall wooden block"),
        ("N188", "ball", "glass", "t4", "wood", "a glass ball rolls down a gentle ramp and hits a narrow wooden block"),
        ("N189", "ball", "nylon", "t5", "nylon", "a nylon ball rolls down a gentle ramp and hits a tall nylon block")]


def _reg18():
    for mid, ik, im, bk, bm, description in _T18:
        mechanism(mid=mid, bodies=2, group="v3-N18 blocks on a gentle ramp", description=description, observables=["C", "X", "A"],
                  outcomes=["B_topples", "B_slides", "B_stays", "miss"],
                  axes={"fb": Axis(0.25, 0.85, unit="x ramp length", decision=True, why="how far down the ramp the block sits: lower positions are hit faster and toppled or pushed more easily; the outcome flips here"),
                        "drop": Axis(0.03, 0.06, unit="m", why="drop of the gentle ramp (0.6 m long, 2.9-5.7 deg; friction holds the block)"),
                        "rise": Axis(0.05, 0.10, unit="m", why="height of the return ramp beyond the foot")},
                  claims=["touch A B"], gate_kwargs={"G6_main_event_window": {"lo": 0.4, "hi": 5.0}},
                  notes=f"block on a gentle ramp: A={ik}({im}) B={bk}({bm})")(_mk_slope(ik, im, bk, bm))
        classifier(mid)(_cls_slope)


_reg8(); _reg9(); _reg10(); _reg12(); _reg14(); _reg18()
