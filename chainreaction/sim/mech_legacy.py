"""The 8 "launch ramp" mechanisms (L101-L108) ported from an earlier 288-clip dataset.

Changes with respect to the earlier versions:

1. At most 4 dynamic bodies (the earlier graded_pitch_chain had 5, branching_chain 7, separated_cascade 5); the
   mechanism identity is kept (a 1-in-2-out branching chain is still a branching chain).
2. The pendulum strike is replaced by a ball rolling out of a raised track exit: what matters physically is that the
   impact point lies above the block's centre of mass (positive lever arm), which the raised exit reproduces without a
   joint (see notes).
3. The track is a ramp with two side rails.

Impact height: the impact point must lie above the centre of mass of the block (lever arm z - h/2 > 0). At a flat exit
the ball centre (45 mm) is below the block's centre of mass (55 mm) and the block only slides; with the raised exit the
impact height is 75 mm (lever arm +20 mm). All ball-hits-block-chain mechanisms therefore start from a raised exit.
"""

from __future__ import annotations

import math

import numpy as np

from .spec import Axis, classifier, mechanism
from .world import World

GRP = "Legacy 288 dataset"

BLOCK = (0.028, 0.050, 0.070)
BALL_R = 0.0225
PITCH = 0.075


def _track(w: World, *, x0=-0.42, x1=-0.06, exit_h=0.030, drop=0.022):
    """Raised-exit ball track with two side rails. Returns (exit x, exit surface height, theoretical exit speed).

        The exit is physically raised: a platform of height exit_h runs from x0 to just before the first block and the ramp
        sits on it, so the ball rolls at exit_h with its centre at exit_h + r = 52.5 mm, above the block's centre of mass
        (35 mm): lever arm +17.5 mm. Without the platform the ball centre would be 22.5 mm and the block would slide without
        rotating.
    """
    run = x1 - x0
    w.step("deliv", (x0 + x1) / 2, 0.0, size=(run + 0.02, 0.108, exit_h))
    top = w.table_top_z + exit_h
    ang = math.atan2(drop, run)
    h = ang / 2
    #
    thick = max(0.012, drop + 0.020)
    w.props.append(type(w.props[0])(
        "track", "ramp", (float((x0 + x1) / 2), 0.0,
                          float(top + drop / 2 - thick / 2 / max(math.cos(ang), 1e-6))),
        (float(run), 0.10, thick),
        (float(math.cos(h)), 0.0, float(math.sin(h)), 0.0), "ramp", "wood", "", None))
    v0 = math.sqrt(max(0.0, 2 * 9.81 * drop / 1.4))
    return x1, exit_h, v0


def _blocks(w: World, xs, *, size=BLOCK, tint0=1):
    for i, x in enumerate(xs):
        w.box(f"blk{i}", x, 0.0, size=size, mat="wood", e=0.30, tint=(tint0 + i) % 4)


def _topple_count(tr, thresh_deg=45.0):
    """Number of fallen blocks: local vertical axis more than the threshold away from the world vertical."""
    Q = np.asarray(tr["quaternions"], float)
    names = list(tr["names"])
    n = 0
    for k, nm in enumerate(names):
        if not nm.startswith("blk"):
            continue
        q = Q[-1, k]
        wq, x, y, z = q
        up = np.array([2 * (x * z + y * wq), 2 * (y * z - x * wq), 1 - 2 * (x * x + y * y)])
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(up[2])))))
        if ang > thresh_deg:
            n += 1
    return n


@mechanism(
    mid="L101_marble_topple_run", bodies=4, group=GRP,
    claims=["touch ball blk0", "topple_n blk 60 1", "roll ball 8"],
    description="a marble rolls down a gentle ramp -> hits the first block from a raised exit -> the wooden blocks topple one after another",
    observables=["C", "T", "O"],
    outcomes=["topple_0", "topple_1", "topple_2", "topple_3"],
    notes="port of marble_topple_run from the earlier 288-clip dataset; the track is a ramp with side rails",
    axes={
        "slope_deg": Axis(5.34375, 7.68542, unit="deg", decision=True,
                          why="ramp slope, sets the exit speed v = sqrt(2 g h / 1.4): too gentle and the chain stops at the first block, steep enough and the whole chain falls (range re-measured so that both outcomes occur)"),
        "pitch": Axis(0.055, 0.095, unit="m",
                      why="block spacing; beyond the block height (70 mm) a falling block cannot reach the next one and the chain breaks"),
        "e_pair": Axis(0.21, 0.45,
                       why="block-block restitution (production range)"),
        "block_thick": Axis(0.022, 0.036, unit="m",
                            why="block thickness sets the toppling barrier (3.0 mJ at 28 mm, 9.9 mJ at 42 mm)"),
    },
)
def l101(p, w: World):
    drop = (0.42 - 0.06) * math.tan(math.radians(p["slope_deg"]))
    xe, he, _ = _track(w, drop=drop)
    sz = (p["block_thick"], 0.050, 0.070)
    _blocks(w, [xe + 0.055 + i * p["pitch"] for i in range(3)], size=sz)
    w.ball("ball", -0.40, 0.0, r=BALL_R, mat="steel", e=p["e_pair"],
           z=w.table_top_z + he + drop + BALL_R, tint=0)
    w.motion_axis_deg = 0.0
    return w


@classifier("L101_marble_topple_run")
def _(tr, events):
    return f"topple_{_topple_count(tr)}"


@mechanism(
    mid="L102_high_strike", bodies=4, group=GRP,
    claims=["touch ball blk0", "topple_n blk 60 1"],
    description="the ball rolls out of a raised exit -> hits the first block with a lever arm above its center of mass -> the wooden blocks topple one after another",
    observables=["C", "T", "O"],
    outcomes=["topple_0", "topple_1", "topple_2", "topple_3"],
    notes="replacement of pendulum_strike from the earlier dataset: not a pendulum (no joints); a raised track exit reproduces the condition that matters, an impact point above the centre of mass",
    axes={
        "exit_h": Axis(0.018, 0.062, unit="m", decision=True,
                       why="exit height sets the impact lever arm (ball centre = exit_h + 22.5 mm vs. block centre of mass 35 mm); this is the axis on which the outcome flips"),
        "v_exit": Axis(0.34, 0.62, unit="m/s", why="exit speed, sets the impulse (lower bound limited by the launch-ramp calibration, 0.333-0.878 m/s for a steel ball)"),
        "pitch": Axis(0.058, 0.092, unit="m", why="block spacing; beyond the block height the chain breaks"),
        "e_pair": Axis(0.21, 0.45, why="restitution"),
    },
)
def l102(p, w: World):
    xe, he, _ = _track(w, exit_h=p["exit_h"], drop=0.014)
    _blocks(w, [xe + 0.055 + i * p["pitch"] for i in range(3)])
    w.ball("ball", -0.40, 0.0, r=BALL_R, mat="steel", e=p["e_pair"],
           v=(p["v_exit"], 0, 0),
           z=w.table_top_z + p["exit_h"] + 0.014 + BALL_R, tint=0)
    w.motion_axis_deg = 0.0
    return w


@classifier("L102_high_strike")
def _(tr, events):
    return f"topple_{_topple_count(tr)}"


@mechanism(
    mid="L103_ball_chain_impulse", bodies=4, group=GRP,
    claims=["touch hit chain0", "move chain2 30"],
    description="the incoming ball hits a row of touching balls -> the impulse passes through the middle balls -> the last ball flies off alone",
    observables=["C", "T", "O", "V"],
    outcomes=["last_only", "several_move", "all_together", "no_transfer"],
    notes="port of ball_chain_impulse from the earlier dataset (contact version of a Newton's cradle, no strings)",
    axes={
        "gap": Axis(0.012, 0.080, unit="m", decision=True,
                    why="surface gap between neighbouring balls of the chain (>= 12 mm for the first-frame gap gate); touching balls push the whole row, larger gaps turn the transfer into separate collisions, so the end ball's share of the motion falls from 0.72 (15 mm) to 0.36 (80 mm)"),
        "v_in": Axis(0.34, 0.44, unit="m/s",
                     why="incoming ball speed (lower bound from the launch-ramp calibration; upper bound from the table length, since the end ball takes about 79% of the momentum and its travel grows with v^2)"),
        "e_pair": Axis(0.30, 0.45, why="upper bound set by the travel limit as well"),
        "m_ratio": Axis(0.5, 1.2, scale="log",
                        why="mass ratio of incoming to chain balls (upper bound 1.2 keeps the end ball on the table)"),
    },
)
def l103(p, w: World):
    r = 0.026
    x0 = -0.02
    for i in range(3):
        w.ball(f"chain{i}", x0 + i * (2 * r + p["gap"]), 0.0, r=r, mat="steel",
               e=p["e_pair"], tint=(i + 1) % 4)
    w.ball("hit", x0 - 0.30, 0.0, r=r, mat="steel", e=p["e_pair"],
           v=(p["v_in"], 0, 0), rho=7850.0 * p["m_ratio"], tint=0)
    w.motion_axis_deg = 0.0
    return w


@classifier("L103_ball_chain_impulse")
def _(tr, events):
    if not events:
        return "no_transfer"
    P = np.asarray(tr["positions"], float)
    names = list(tr["names"])
    disp = {nm: float(np.linalg.norm(P[-1, k, :2] - P[0, k, :2]))
            for k, nm in enumerate(names) if nm.startswith("chain")}
    _mx = max(disp.values()) if disp else 0.0
    moved = [nm for nm, d in disp.items() if d > max(0.015, 0.4 * _mx)]
    if not moved:
        return "no_transfer"
    if moved == ["chain2"]:
        return "last_only"
    return "all_together" if len(moved) == 3 else "several_move"


@mechanism(
    mid="L104_offset_billiard", bodies=3, group=GRP,
    claims=["touch cue B1", "move B1 20", "move B2 6"],
    description="the incoming ball hits the first ball off-center -> the two balls split to both sides -> one of them then hits a third ball",
    observables=["C", "T", "O", "D"],
    outcomes=["hits_third", "misses_third", "no_first_contact"],
    notes="port of offset_billiard from the earlier dataset",
    axes={
        "offset": Axis(0.0, 0.048, unit="m", decision=True,
                       why="lateral offset of the incoming ball relative to the first ball: small offsets send the first ball straight into the third one, large offsets send it off at an angle and it misses; the outcome flips on this axis"),
        "v_in": Axis(0.35, 0.80, unit="m/s", why="incoming ball speed"),
        "third_y": Axis(-0.05, 0.05, unit="m", why="lateral position of the third ball"),
        "e_pair": Axis(0.25, 0.52, why="restitution"),
    },
)
def l104(p, w: World):
    r = 0.028
    w.ball("B1", 0.0, 0.0, r=r, mat="steel", e=p["e_pair"], tint=1)
    w.ball("B2", 0.24, p["third_y"], r=r, mat="steel", e=p["e_pair"], tint=2)
    w.ball("cue", -0.28, p["offset"], r=r, mat="steel", e=p["e_pair"],
           v=(p["v_in"], 0, 0), tint=0)
    w.motion_axis_deg = 0.0
    return w


@classifier("L104_offset_billiard")
def _(tr, events):
    if not events:
        return "no_first_contact"
    pairs = [tuple(sorted(e["pair"])) for e in events]
    return "hits_third" if ("B1", "B2") in pairs or ("B2", "cue") in pairs else "misses_third"


@mechanism(
    mid="L105_graded_pitch_chain", bodies=4, group=GRP,
    claims=["touch ball blk0", "topple_n blk 60 1"],
    description="a marble hits a chain of wooden blocks whose spacing grows step by step -> the chain breaks at some step",
    observables=["C", "T", "O"],
    outcomes=["topple_0", "topple_1", "topple_2", "topple_3"],
    notes="port of graded_pitch_chain from the earlier dataset; 4 bodies instead of 5",
    axes={
        "grade": Axis(0.0, 0.030, unit="m", decision=True,
                      why="extra spacing added at every step; 0 = equal spacing (whole chain falls), larger values break the chain earlier; where it breaks is decided by this axis"),
        "pitch0": Axis(0.052, 0.070, unit="m", why="first spacing"),
        "slope_deg": Axis(0.8, 2.6, unit="deg", why="ramp slope, sets the incoming impulse"),
        "e_pair": Axis(0.21, 0.45, why="restitution"),
    },
)
def l105(p, w: World):
    drop = (0.42 - 0.06) * math.tan(math.radians(p["slope_deg"]))
    xe, he, _ = _track(w, drop=drop)
    xs, x = [], xe + 0.055
    for i in range(3):
        xs.append(x)
        x += p["pitch0"] + i * p["grade"]
    _blocks(w, xs)
    w.ball("ball", -0.40, 0.0, r=BALL_R, mat="steel", e=p["e_pair"],
           z=w.table_top_z + he + drop + BALL_R, tint=0)
    w.motion_axis_deg = 0.0
    return w


@classifier("L105_graded_pitch_chain")
def _(tr, events):
    return f"topple_{_topple_count(tr)}"


@mechanism(
    mid="L106_branching_chain", bodies=4, group=GRP,
    claims=["touch ball blk0", "topple_n blk 60 1"],
    description="a marble hits the central block -> it falls and knocks over the blocks on both sides at once (one in, two out)",
    observables=["C", "T", "O"],
    outcomes=["both_branches", "one_branch", "no_branch", "topple_0"],
    notes="port of branching_chain from the earlier dataset; 4 bodies instead of 7, keeping the 1-in-2-out branching",
    axes={
        "spread": Axis(0.040, 0.056, unit="m", decision=True,
                       why="lateral offset of the two branches from the central block: the branch blocks fall only if they lie within the sweep of the falling central block (outcome flips near 50 mm, the sum of the half widths); below 40 mm they prop the central block up"),
        "pitch": Axis(0.052, 0.058, unit="m",
                      why="longitudinal centre distance from the central block to the branch blocks (surface gap = minus the 28 mm block thickness); the falling block reaches only about 70 mm and must hit above the branch blocks' centre of mass"),
        "slope_deg": Axis(6.5, 7.5, unit="deg",
                          why="ramp slope, i.e. ball speed: the effective knob of this mechanism (gentle slopes only push the central block along without toppling it)"),
        "e_pair": Axis(0.21, 0.45, why="restitution"),
    },
)
def l106(p, w: World):
    drop = (0.42 - 0.06) * math.tan(math.radians(p["slope_deg"]))
    xe, he, _ = _track(w, drop=drop)
    xc = xe + 0.060
    w.box("blk0", xc, 0.0, size=BLOCK, mat="wood", e=p["e_pair"], tint=1)
    for i, sgn in enumerate((+1, -1)):
        w.box(f"blk{i+1}", xc + p["pitch"], sgn * p["spread"],
              size=BLOCK, mat="wood", e=p["e_pair"], tint=2 + i)
    w.ball("ball", -0.40, 0.0, r=BALL_R, mat="steel", e=p["e_pair"],
           z=w.table_top_z + he + drop + BALL_R, tint=0)
    w.motion_axis_deg = 0.0
    return w


@classifier("L106_branching_chain")
def _(tr, events):
    Q = np.asarray(tr["quaternions"], float)
    names = list(tr["names"])

    def fell(nm):
        k = names.index(nm)
        wq, x, y, z = Q[-1, k]
        up_z = 1 - 2 * (x * x + y * y)
        return math.degrees(math.acos(max(-1.0, min(1.0, float(up_z))))) > 45.0

    if not fell("blk0"):
        return "topple_0"
    n = sum(fell(f"blk{i}") for i in (1, 2))
    return {0: "no_branch", 1: "one_branch", 2: "both_branches"}[n]


@mechanism(
    mid="L107_size_amplifier", bodies=4, group=GRP,
    claims=["touch ball blk0", "topple_n blk 60 1"],
    description="a marble hits a chain of wooden blocks, each larger than the one before -> at some step it can no longer push",
    observables=["C", "T", "O"],
    outcomes=["topple_0", "topple_1", "topple_2", "topple_3"],
    notes="port of size_amplifier from the earlier dataset",
    axes={
        "amp": Axis(1.00, 1.55, decision=True,
                    why="size growth per step; the toppling barrier grows with thickness^2, so a large growth stops the chain early; 1.00 = equal sizes (whole chain falls)"),
        "base_thick": Axis(0.020, 0.030, unit="m", why="thickness of the first block"),
        "pitch": Axis(0.058, 0.086, unit="m", why="block spacing"),
        "slope_deg": Axis(1.0, 3.0, unit="deg", why="ramp slope, sets the incoming impulse"),
    },
)
def l107(p, w: World):
    drop = (0.42 - 0.06) * math.tan(math.radians(p["slope_deg"]))
    xe, he, _ = _track(w, drop=drop)
    x = xe + 0.055
    for i in range(3):
        s = p["amp"] ** i
        w.box(f"blk{i}", x, 0.0,
              size=(p["base_thick"] * s, 0.050 * s, 0.070 * s),
              mat="wood", e=0.30, tint=(1 + i) % 4)
        x += p["pitch"] * s
    w.ball("ball", -0.40, 0.0, r=BALL_R, mat="steel", e=0.35,
           z=w.table_top_z + he + drop + BALL_R, tint=0)
    w.motion_axis_deg = 0.0
    return w


@classifier("L107_size_amplifier")
def _(tr, events):
    return f"topple_{_topple_count(tr)}"


@mechanism(
    mid="L108_separated_cascade", bodies=4, group=GRP,
    claims=["touch ball blk0", "topple_n blk 60 1"],
    description="a marble hits the first block -> it falls across a gap and knocks over the next group",
    observables=["C", "T", "O"],
    outcomes=["topple_0", "topple_1", "topple_2", "topple_3"],
    notes="port of separated_cascade from the earlier dataset; 4 bodies instead of 5",
    axes={
        "gap": Axis(0.032, 0.075, unit="m", decision=True,
                    why="surface gap between the two groups: at 32/45 mm all three blocks fall, at 60/75 mm the chain breaks at the gap; the flip lies near the reach of a falling block (block height minus half its thickness)"),
        "pitch": Axis(0.078, 0.095, unit="m",
                      why="centre distance within a group; surface gaps below about 22 mm make the blocks prop each other up, so the lower bound keeps a 50 mm gap"),
        "slope_deg": Axis(1.0, 3.0, unit="deg", why="ramp slope, sets the incoming impulse"),
        "e_pair": Axis(0.21, 0.45, why="restitution"),
    },
)
def l108(p, w: World):
    drop = (0.42 - 0.06) * math.tan(math.radians(p["slope_deg"]))
    xe, he, _ = _track(w, drop=drop)
    x0 = xe + 0.055
    _blocks(w, [x0, x0 + p["pitch"], x0 + p["pitch"] + BLOCK[0] + p["gap"]])
    w.ball("ball", -0.40, 0.0, r=BALL_R, mat="steel", e=p["e_pair"],
           z=w.table_top_z + he + drop + BALL_R, tint=0)
    w.motion_axis_deg = 0.0
    return w


@classifier("L108_separated_cascade")
def _(tr, events):
    return f"topple_{_topple_count(tr)}"
