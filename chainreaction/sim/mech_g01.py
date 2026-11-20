"""Mechanism group G01: M001-M020.

I  two-body single collisions (M001-M010); II three- and four-body collision event graphs (M011-M020).

Notes:
1. Only rolling objects reach the 0.8 s event window: Genesis combines contact friction as the maximum of the two
   geoms, so sliding boxes stop within ~0.2 s; boxes and standing discs are therefore struck, never delivered.
2. Classifiers measure what the contact changed, not what the final state looks like (a large offset is a graze that
   leaves both balls on their paths, which looks like a head-on collision in the angle between final velocities). For
   initially resting targets the post-contact velocity is read directly.
3. Energy budgets of three-body chains are tight: rolling deceleration mu_r g = 0.059 m/s^2 for steel and each
   collision passes on ~0.68 of the speed, so segment lengths (0.09-0.26 m) follow from the range v^2 / (2a).

Fixed rules: restitution in [0.21, 0.52] (in-situ calibrated range), no walls, no drop-and-bounce, exactly one
decision axis per mechanism, action area <= 0.75 m wide, main event within 0.8-3.2 s.
"""

from __future__ import annotations

import math

import numpy as np

from .spec import Axis, classifier, mechanism
from .world import MATERIALS, World

G = 9.81
E_LO, E_HI = 0.21, 0.52


def _a_roll(mat: str = "steel") -> float:
    """Rolling deceleration: in the engine a = k_roll g / 1.4 with k_roll = 1.4 mu_r, i.e. mu_r g.

        steel 0.059 / glass 0.079 / wood 0.137 m/s^2; segment lengths of chains are computed per material.
    """
    return MATERIALS[mat]["mu_r"] * G


def _t_of_dist(d: float, v: float, a: float) -> float:
    """Time to cover distance d under rolling deceleration; inf if the object stops before."""
    disc = v * v - 2 * a * d
    if disc <= 1e-9:
        return float("inf")
    return (v - math.sqrt(disc)) / a


def _dist_in_t(v: float, t: float, a: float) -> float:
    """Distance covered in t seconds under rolling deceleration (no motion after stopping)."""
    ts = min(t, v / a)
    return v * ts - 0.5 * a * ts * ts


def _exit_after_offcenter(vA: float, delta: float, e: float, m_ratio: float):
    """Exit velocity of A after hitting the resting B with speed vA and offset delta (in units of the sum of radii).

        Normal impulse only (tangential friction changes the direction by a few degrees for mu <= 0.3).
        n is the unit vector from B's centre to A's centre = (-s, -delta), s = sqrt(1 - delta^2); m_ratio = m_B / m_A.
        Used to place C on A's exit line (M012).
    """
    s = math.sqrt(max(0.0, 1.0 - delta * delta))
    mu = m_ratio / (1.0 + m_ratio)
    vx = vA * (1.0 - (1.0 + e) * mu * s * s)
    vy = -vA * (1.0 + e) * mu * s * delta
    return vx, vy


def _idx(tr, name: str) -> int:
    return list(tr["names"]).index(name)


def _pair(events, a: str, b: str):
    """All contact segments of the pair a-b (pairs in contact_events are sorted)."""
    s = {a, b}
    return [e for e in events if set(e["pair"]) == s]


def _deflect_deg(V, k: int, i0: int, i1: int, lead: int = 1, lag: int = 3):
    """Rotation of object k's own velocity direction across one contact, in degrees.

        None if k barely moved before the contact; 180 if it is almost stopped afterwards (all momentum handed over).
    """
    a0 = V[max(0, i0 - lead), k, :2]
    a1 = V[min(len(V) - 1, i1 + lag), k, :2]
    n0 = float(np.linalg.norm(a0))
    n1 = float(np.linalg.norm(a1))
    if n0 < 1e-3:
        return None
    if n1 < 0.02:
        return 180.0
    c = float(a0 @ a1 / (n0 * n1))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _dir_deg(V, k: int, i1: int, lag: int = 2):
    """Velocity direction of object k after the contact ends (relative to +x, absolute degrees).

        Only for objects at rest before the contact, where the final direction is exactly what the contact caused.
    """
    v = V[min(len(V) - 1, i1 + lag), k, :2]
    if float(np.linalg.norm(v)) < 1e-3:
        return None
    return abs(math.degrees(math.atan2(v[1], v[0])))


@mechanism(
    mid="M001", bodies=2, group="I two-body single collisions",
    claims=["touch A B", "move A 50", "move B 30"],
    description="A and B approach head-on -> central collision -> they separate in opposite directions",
    observables=["C", "T", "D"],
    outcomes=["head_on", "oblique", "graze", "miss"],
    axes={
        "delta": Axis(0.0, 1.30, unit="R_sum", decision=True,
                      why="collision offset in units of the sum of radii: 0 = head-on, 0.3-0.9 = glancing (clear lateral scattering), > 1.0 = miss; the only axis that flips the outcome"),
        "m_ratio": Axis(0.30, 3.30, scale="log",
                        why="mass ratio (through density, not radius, so the visual size is unchanged); decides who recoils"),
        "v_ratio": Axis(0.25, 1.00,
                        why="initial speed of B relative to A: 1.0 = equal speeds, 0.25 = A runs into a slow B"),
        "e_pair": Axis(0.21, 0.52,
                       why="restitution (in-situ range 0.21-0.53)"),
        "vA": Axis(0.30, 0.55, unit="m/s",
                   why="initial speed of A (lower bound reaches the midpoint in time, upper bound keeps the collision after 0.8 s)"),
    },
)
def m001(p, w: World):
    rA = 0.030
    rB = 0.030
    rho = 7850.0
    w.ball("A", -0.26, 0.0, r=rA, mat="steel", e=p["e_pair"],
           v=(p["vA"], 0.0, 0.0), rho=rho, tint=0)
    w.ball("B", +0.26, p["delta"] * (rA + rB), r=rB, mat="steel", e=p["e_pair"],
           v=(-p["vA"] * p["v_ratio"], 0.0, 0.0), rho=rho * p["m_ratio"], tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M001")
def _m001_classify(tr, events):
    """Classifies by the deflection angle of A, not by the angle between the final velocities.

        With a large offset the balls barely exchange momentum and keep their paths, so the angle between the final
        velocities is close to 180 degrees just as in a head-on collision and is not monotonic on the decision axis. The
        deflection of A is: offset 0 -> A bounces back or stops (180 deg), large offset -> A barely turns (towards 0 deg).
    """
    if not events:
        return "miss"
    V = np.asarray(tr["lin_vel"], float)
    i0, i1 = events[0]["frames"]
    a0 = V[max(0, i0 - 1), 0, :2]
    a1 = V[min(len(V) - 1, i1 + 3), 0, :2]
    n0, n1 = np.linalg.norm(a0), np.linalg.norm(a1)
    if n0 < 1e-3:
        return "miss"
    if n1 < 0.02:
        return "head_on"
    cos = float(a0 @ a1 / (n0 * n1))
    deg = math.degrees(math.acos(max(-1.0, min(1.0, cos))))
    if deg > 120.0:
        return "head_on"
    if deg > 25.0:
        return "oblique"
    return "graze"


@mechanism(
    mid="M002", bodies=2, group="I two-body single collisions",
    claims=["touch A B", "move A 50", "move B 30"],
    description="A and B move in the same direction, A catches up with B from behind -> rear-end collision",
    observables=["C", "T", "O"],
    outcomes=["catch", "no_catch"],
    axes={
        "dv": Axis(-0.10, 0.45, unit="m/s", decision=True,
                   why="how much faster A is than B: negative never catches up, positive catches up; the flip depends on spacing and rolling resistance"),
        "gap": Axis(0.10, 0.34, unit="m",
                    why="initial spacing (too small collides before 0.8 s, too large never catches up within the clip)"),
        "vB": Axis(0.15, 0.45, unit="m/s", why="initial speed of the leading object"),
        "e_pair": Axis(0.21, 0.52, why="restitution, decides whether the pair sticks together or separates after the rear-end collision"),
        "m_ratio": Axis(0.40, 2.50, scale="log", why="mass ratio decides who is faster after the collision"),
    },
)
def m002(p, w: World):
    r = 0.030
    rho = 7850.0
    xB = -0.10 + p["gap"] / 2
    w.ball("B", xB, 0.0, r=r, mat="steel", e=p["e_pair"],
           v=(p["vB"], 0, 0), rho=rho * p["m_ratio"], tint=1)
    w.ball("A", xB - p["gap"], 0.0, r=r, mat="steel", e=p["e_pair"],
           v=(p["vB"] + p["dv"], 0, 0), rho=rho, tint=0)
    w.motion_axis_deg = 0.0
    return w


@classifier("M002")
def _m002_classify(tr, events):
    return "catch" if events else "no_catch"


@mechanism(
    mid="M003", bodies=2, group="I two-body single collisions",
    claims=["touch A B"],
    description="A and B enter a crossing on nearly perpendicular paths -> collision or miss",
    observables=["C", "T", "D", "X"],
    outcomes=["cross_hit", "clip", "graze", "miss"],
    axes={
        "lag": Axis(0.0, 1.35, unit="R_sum", decision=True,
                    why="how far A has passed the crossing point when B arrives (in units of the sum of radii): 0 = B hits A's side, 1.0 = B only grazes A's tail, > 1.0 = A has already passed"),
        "vA": Axis(0.28, 0.44, unit="m/s",
                   why="initial speed of A (lower bound keeps A's range above the 0.38 m path, upper bound keeps the crossing after 0.9 s)"),
        "run_B": Axis(0.20, 0.30, unit="m",
                      why="run-up distance of B; B's speed is solved from it and the arrival time, which keeps B's start on the table"),
        "m_ratio": Axis(0.80, 3.00, scale="log",
                        why="m_B/m_A: a heavier B deflects A more, needed for the cross_hit outcome"),
        "e_pair": Axis(E_LO, E_HI, why="restitution (in-situ range)"),
    },
)
def m003(p, w: World):
    """A runs straight along +x, B from the -y side along +y; the lines cross at (0, +0.04).

        The crossing is moved to y=+0.04 so that B's 0.20-0.30 m run-up stays on the table (half width 0.375 m in y).
    """
    r = 0.030
    a = _a_roll("steel")
    y_cross = 0.04
    xA0 = -0.34
    T = _t_of_dist(xA0 * -1 + p["lag"] * 2 * r, p["vA"], a)
    if not math.isfinite(T):
        T = 2.5
    vB = (p["run_B"] + 0.5 * a * T * T) / T
    w.ball("A", xA0, y_cross, r=r, mat="steel", e=p["e_pair"],
           v=(p["vA"], 0.0, 0.0), rho=7850.0, tint=0)
    w.ball("B", 0.0, y_cross - p["run_B"], r=r, mat="steel", e=p["e_pair"],
           v=(0.0, vB, 0.0), rho=7850.0 * p["m_ratio"], tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M003")
def _m003_classify(tr, events):
    """Reads how much A itself is deflected, not where objects end up: A moves purely along +x before the contact, so the
        deflection is everything the contact did; it decreases monotonically with the lag and is 0 for a miss.
    """
    if not events:
        return "miss"
    V = np.asarray(tr["lin_vel"], float)
    i0, i1 = events[0]["frames"]
    deg = _deflect_deg(V, _idx(tr, "A"), i0, i1)
    if deg is None:
        return "miss"
    if deg > 18.0:
        return "cross_hit"
    if deg > 5.0:
        return "clip"
    return "graze"


@mechanism(
    mid="M004", bodies=2, group="I two-body single collisions",
    claims=["touch A B"],
    description="two smooth rigid bodies graze each other -> mainly sideways scattering, almost no spin",
    observables=["C", "D", "P"],
    outcomes=["forward", "wide", "sideways", "miss"],
    axes={
        "b_impact": Axis(0.20, 1.30, unit="R_sum", decision=True,
                         why="impact parameter b: the resting ball B leaves along the line of centres at exactly asin(b) (b=0.5 -> 30 deg, b=0.87 -> 60 deg, b > 1 -> miss); strictly monotonic by geometry"),
        "vA": Axis(0.22, 0.40, unit="m/s",
                   why="initial speed of A (glass ball; range covers the path, contact after 0.85 s)"),
        "mu_pair": Axis(0.02, 0.10,
                        why="ball-ball friction (measured range 0.03-0.08 for smooth rigid balls with little spin); it only affects ball-ball contacts because the engine takes the maximum with the table"),
        "m_ratio": Axis(0.60, 2.00, scale="log", why="m_B/m_A, sets how the speed is shared after the scattering"),
        "e_pair": Axis(E_LO, E_HI, why="restitution (in-situ range)"),
    },
)
def m004(p, w: World):
    """A grazes the resting B from -x; glass and low ball-ball friction suppress spin effects."""
    r = 0.030
    w.ball("A", -0.38, 0.0, r=r, mat="glass", e=p["e_pair"],
           v=(p["vA"], 0.0, 0.0), mu=p["mu_pair"], tint=0)
    w.ball("B", 0.0, p["b_impact"] * 2 * r, r=r, mat="glass", e=p["e_pair"],
           rho=2500.0 * p["m_ratio"], mu=p["mu_pair"], tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M004")
def _m004_classify(tr, events):
    """Reads the exit direction of B: B is at rest before, so its direction is entirely produced by the contact, and the
        normal impulse along the line of centres makes it asin(b), analytically tied to the decision axis.
    """
    if not events:
        return "miss"
    V = np.asarray(tr["lin_vel"], float)
    i1 = events[0]["frames"][1]
    deg = _dir_deg(V, _idx(tr, "B"), i1)
    if deg is None:
        return "miss"
    if deg < 30.0:
        return "forward"
    if deg < 65.0:
        return "wide"
    return "sideways"


_M005_BOX = (0.045, 0.110, 0.065)
_M005_IM = (_M005_BOX[0] ** 2 + _M005_BOX[1] ** 2) / 12.0


@mechanism(
    mid="M005", bodies=2, group="I two-body single collisions",
    claims=["touch A B", "spin B 3"],
    description="A hits resting B off-center -> B goes from not rotating to rotating",
    observables=["A", "T", "S"],
    outcomes=["push", "spin_slight", "spin_strong", "miss"],
    axes={
        "delta": Axis(0.0, 1.10, unit="half length + ball radius", decision=True,
                      why="offset of the impact point along B's long side: 0 = through the centre of mass (push without rotation), near 1 = at the corner (largest lever arm), > 1 = misses past the end; the rotational/translational energy ratio m d^2 / I_z depends only on d, so the axis is strictly monotonic"),
        "vA": Axis(0.24, 0.40, unit="m/s",
                   why="initial speed of the steel ball (keeps the impact within the event window)"),
        "m_ratio": Axis(0.67, 2.00, scale="log",
                        why="density factor of the wooden block (heavier blocks no longer move)"),
        "e_pair": Axis(E_LO, E_HI, why="restitution (in-situ range)"),
        "mu_box": Axis(0.30, 0.45,
                       why="friction of the block itself (values below the table friction have no effect, the engine takes the maximum)"),
    },
)
def m005(p, w: World):
    """A steel ball hits the -x face of a wooden bar; the closer to the end, the more the bar rotates and the less it moves.

        The bar is flat and long (0.045 x 0.110 x 0.065): the long side gives a visible lever arm, and the ball centre
        (0.030 above the table) is below half the bar height, so the bar is not tipped over (which would trigger G2).
    """
    r = 0.030
    sx, sy, sz = _M005_BOX
    y_hit = p["delta"] * (sy / 2 + r)
    w.ball("A", -0.36, y_hit, r=r, mat="steel", e=p["e_pair"],
           v=(p["vA"], 0.0, 0.0), tint=0)
    w.box("B", 0.0, 0.0, size=(sx, sy, sz), mat="wood", e=p["e_pair"],
          rho=700.0 * p["m_ratio"], mu=p["mu_box"], tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M005")
def _m005_classify(tr, events):
    """Reads the fraction of B's energy that went into rotation: f = I w^2 / (I w^2 + m v^2).

        |w| itself is not monotonic (larger offsets give longer lever arms but smaller normal impulses). In the energy
        fraction the impulse cancels: for an impulse at distance d from the centre of mass E_rot / E_trans = m d^2 / I_z,
        pure geometry, independent of mass, restitution and ball speed. Read at frame i1+1 (table friction removes
        0.12 m/s per frame).
    """
    if not events:
        return "miss"
    V = np.asarray(tr["lin_vel"], float)
    W = np.asarray(tr["ang_vel"], float)
    k = _idx(tr, "B")
    j = min(len(V) - 1, events[0]["frames"][1] + 1)
    v2 = float(V[j, k, 0] ** 2 + V[j, k, 1] ** 2)
    rot = _M005_IM * float(W[j, k, 2]) ** 2
    if v2 + rot < 1e-6:
        return "miss"
    f = rot / (rot + v2)
    if f < 0.25:
        return "push"
    if f < 0.60:
        return "spin_slight"
    return "spin_strong"


@mechanism(
    mid="M006", bodies=2, group="I two-body single collisions",
    claims=["touch A B", "move B 20"],
    description="spinning A hits resting B -> A's tangential angular momentum turns into B's sideways velocity",
    observables=["D", "A", "T"],
    outcomes=["straight", "throw_slight", "throw_strong"],
    axes={
        "mu_pair": Axis(0.02, 0.30, decision=True,
                        why="ball-ball friction: the tangential impulse saturates at mu J_n, so B's launch angle is about atan(mu) (0.02 -> 1.1 deg, 0.30 -> 16.7 deg), monotonic over the axis (the spin of A saturates quickly and would be a flat axis)"),
        "omega_A": Axis(20.0, 60.0, unit="rad/s",
                        why="initial spin of A about the vertical axis (large enough that the tangential impulse saturates despite spin damping)"),
        "vA": Axis(0.24, 0.40, unit="m/s", why="initial speed of A, sets the time for the 0.30 m path"),
        "m_ratio": Axis(0.70, 1.80, scale="log", why="m_B/m_A"),
        "e_pair": Axis(E_LO, E_HI, why="restitution (in-situ range)"),
    },
)
def m006(p, w: World):
    """A spins about the vertical axis while rolling towards the resting B and hits it head-on.

        The offset is fixed at 0: an offset alone sends B along the line of centres (measured by M004) and would mix with
        the spin effect; this mechanism keeps only the spin cause.
    """
    r = 0.030
    w.ball("A", -0.36, 0.0, r=r, mat="steel", e=p["e_pair"],
           v=(p["vA"], 0.0, 0.0), omega=(0.0, p["vA"] / r, p["omega_A"]),
           mu=p["mu_pair"], tint=0)
    w.ball("B", 0.0, 0.0, r=r, mat="steel", e=p["e_pair"],
           rho=7850.0 * p["m_ratio"], mu=p["mu_pair"], tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M006")
def _m006_classify(tr, events):
    """Reads how many degrees B's exit direction deviates from +x: B is at rest and the collision is central, so every degree
        comes from A's spin through tangential friction.
    """
    if not events:
        return "straight"
    V = np.asarray(tr["lin_vel"], float)
    deg = _dir_deg(V, _idx(tr, "B"), events[0]["frames"][1])
    if deg is None:
        return "straight"
    if deg < 2.0:
        return "straight"
    if deg < 8.0:
        return "throw_slight"
    return "throw_strong"


@mechanism(
    mid="M007", bodies=2, group="I two-body single collisions",
    claims=["touch A B", "spin B 3"],
    description="non-spinning A hits spinning B -> B's surface velocity changes A's rebound direction",
    observables=["D", "A", "T"],
    outcomes=["normal_rebound", "skew_slight", "skew_strong"],
    axes={
        "omega_B": Axis(0.0, 40.0, unit="rad/s", decision=True,
                        why="initial spin of B about the vertical axis; the tangential impulse grows with surface slip until it saturates (about 11 rad/s here), so 0-40 rad/s covers no deflection / linear / saturated"),
        "mu_pair": Axis(0.12, 0.30,
                        why="ball-ball friction, sets the saturated deflection atan(mu) = 6.8-16.7 deg"),
        "vA": Axis(0.24, 0.38, unit="m/s", why="initial speed of A, sets the time for the 0.30 m path"),
        "m_ratio": Axis(3.00, 6.80, scale="log",
                        why="m_B/m_A: B must be clearly heavier so that A bounces back (A's density 1150-2600, real material densities)"),
        "e_pair": Axis(E_LO, E_HI, why="restitution (in-situ range)"),
    },
)
def m007(p, w: World):
    """A light ball A hits a heavy ball B spinning in place head-on and is deflected by B's surface speed as it bounces back."""
    r = 0.030
    w.ball("A", -0.36, 0.0, r=r, mat="glass", e=p["e_pair"],
           v=(p["vA"], 0.0, 0.0), omega=(0.0, p["vA"] / r, 0.0),
           rho=7850.0 / p["m_ratio"], mu=p["mu_pair"], tint=0)
    w.ball("B", 0.0, 0.0, r=r, mat="steel", e=p["e_pair"],
           omega=(0.0, 0.0, p["omega_B"]), mu=p["mu_pair"], tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M007")
def _m007_classify(tr, events):
    """Reads how far A's exit direction deviates from a pure normal rebound (-x): without spin it is exactly 0, so every
        degree comes from B's surface speed.
    """
    if not events:
        return "normal_rebound"
    V = np.asarray(tr["lin_vel"], float)
    k = _idx(tr, "A")
    j = min(len(V) - 1, events[0]["frames"][1] + 2)
    vx, vy = float(V[j, k, 0]), float(V[j, k, 1])
    if math.hypot(vx, vy) < 0.01 or vx > 0:
        return "normal_rebound"
    deg = abs(math.degrees(math.atan2(vy, -vx)))
    if deg < 2.5:
        return "normal_rebound"
    if deg < 8.0:
        return "skew_slight"
    return "skew_strong"


@mechanism(
    mid="M008", bodies=2, group="I two-body single collisions",
    claims=["touch A B"],
    description="edge contact of two bodies spinning in opposite directions -> angular momentum is exchanged",
    observables=["A", "D", "C"],
    outcomes=["meshed", "exchange_slight", "exchange_strong"],
    axes={
        "omega_ratio": Axis(-1.00, 1.00, decision=True,
                            why="w_B/w_A: the slip at the contact is (w_A + w_B) r; at -1 the surface speeds match (like meshing gears) and nothing is exchanged, at +1 the slip is largest; |1 + ratio| is monotonic on [-1, 1]"),
        "omega_A": Axis(18.0, 50.0, unit="rad/s",
                        why="initial spin of A about the vertical axis (both spins decay equally, so the ratio stays constant in flight)"),
        "mu_pair": Axis(0.12, 0.30, why="ball-ball friction, sets the saturated ratio of tangential to normal impulse"),
        "vA": Axis(0.24, 0.38, unit="m/s", why="initial speed of A"),
        "e_pair": Axis(E_LO, E_HI, why="restitution (in-situ range)"),
    },
)
def m008(p, w: World):
    """Two balls spinning about the vertical axis touch at their rims and exchange angular momentum through tangential slip.

        Spinning balls instead of discs: a disc on its rim slips vertically and would be lifted (forbidden take-off), and a
        flat disc slides and stops long before the event window. Spinning balls keep the contact topology with horizontal
        slip and a rolling carrier.
    """
    r = 0.030
    w.ball("A", -0.34, 0.0, r=r, mat="steel", e=p["e_pair"],
           v=(p["vA"], 0.0, 0.0), omega=(0.0, p["vA"] / r, p["omega_A"]),
           mu=p["mu_pair"], tint=0)
    w.ball("B", 0.0, 0.0, r=r, mat="steel", e=p["e_pair"],
           omega=(0.0, 0.0, p["omega_ratio"] * p["omega_A"]),
           mu=p["mu_pair"], tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M008")
def _m008_classify(tr, events):
    """Reads how many degrees B's exit direction deviates from +x (equivalent to the tangential/normal impulse ratio); the
        change of spin itself is too noisy at 24 fps.
    """
    if not events:
        return "meshed"
    V = np.asarray(tr["lin_vel"], float)
    deg = _dir_deg(V, _idx(tr, "B"), events[0]["frames"][1])
    if deg is None:
        return "meshed"
    if deg < 2.0:
        return "meshed"
    if deg < 8.0:
        return "exchange_slight"
    return "exchange_strong"


@mechanism(
    mid="M009", bodies=2, group="I two-body single collisions",
    claims=["touch A B", "move B 10", "roll A 8"],
    description="purely rolling A hits a resting cylinder B -> B starts to translate and then rolls",
    observables=["S", "T", "D"],
    outcomes=["roll", "roll_skid", "skid"],
    axes={
        "phi_deg": Axis(0.0, 85.0, unit="deg", decision=True,
                        why="angle between A's approach and the cylinder axis: at 0 the impulse is perpendicular to the axis and B starts rolling at once, at 90 deg it is along the axis and B only slides along its axis and stops; the rolling ratio falls like cos^2"),
        "vA": Axis(0.24, 0.36, unit="m/s",
                   why="initial speed of the glass ball (keeps the event within the window)"),
        "m_ratio": Axis(0.60, 2.20, scale="log",
                        why="density factor of the cylinder (same order of mass as the ball)"),
        "e_pair": Axis(E_LO, E_HI, why="restitution (in-situ range)"),
        "mu_cyl": Axis(0.30, 0.45,
                       why="cylinder friction, decides how fast slipping turns into rolling (values below the table friction have no effect)"),
    },
)
def m009(p, w: World):
    """A rolls along direction phi towards the resting lying cylinder B (axis along y), aiming at its centre of mass.

        phi changes A's approach direction rather than B's orientation (equivalent physically: only the angle between the
        impulse and the cylinder axis matters).
    """
    r = 0.030
    rc, hc = 0.030, 0.16
    yB = 0.05
    phi = math.radians(p["phi_deg"])
    ux, uy = math.cos(phi), math.sin(phi)
    L = 0.34
    w.ball("A", -L * ux, yB - L * uy, r=r, mat="glass", e=p["e_pair"],
           v=(p["vA"] * ux, p["vA"] * uy, 0.0),
           omega=(-p["vA"] / r * uy, p["vA"] / r * ux, 0.0), tint=0)
    w.cylinder("B", 0.0, yB, r=rc, h=hc, mat="wood", e=p["e_pair"],
               lying=True, rho=700.0 * p["m_ratio"], mu=p["mu_cyl"], tint=1)
    w.motion_axis_deg = 0.0 if p["phi_deg"] < 45.0 else 90.0
    return w


@classifier("M009")
def _m009_classify(tr, events):
    """Reads B's rolling ratio rho = w_roll R / |v| (w_roll about z x v): 1 = pure rolling, 0 = pure skidding, read at frame
        i1+3 (125 ms); a cylinder pushed along its axis has already been stopped by friction, which counts as skid.
    """
    if not events:
        return "skid"
    V = np.asarray(tr["lin_vel"], float)
    W = np.asarray(tr["ang_vel"], float)
    k = _idx(tr, "B")
    j = min(len(V) - 1, events[0]["frames"][1] + 3)
    vx, vy = float(V[j, k, 0]), float(V[j, k, 1])
    sp = math.hypot(vx, vy)
    if sp < 0.025:
        return "skid"
    ax, ay = -vy / sp, vx / sp                    # ẑ × v̂
    w_roll = float(W[j, k, 0]) * ax + float(W[j, k, 1]) * ay
    rho = w_roll * 0.030 / sp
    if rho > 0.65:
        return "roll"
    if rho > 0.25:
        return "roll_skid"
    return "skid"


@mechanism(
    mid="M010", bodies=2, group="I two-body single collisions",
    claims=["touch A B", "move B 10", "spin B 1"],
    description="corner-edge collision between the conveyed body and a cuboid -> both gain clear translation and rotation",
    observables=["A", "D", "C"],
    outcomes=["square_hit", "oblique_hit", "corner_slip"],
    axes={
        "yaw_B": Axis(0.0, 42.0, unit="deg", decision=True,
                      why="yaw of the box, i.e. the normal of the struck face: at 0 a face-on hit through the centre (little rotation), larger yaw turns the impulse so that A leaves at about yaw and B gets a sideways push and spin (above 42 deg A would hit the other face)"),
        "vA": Axis(0.25, 0.33, unit="m/s",
                   why="initial speed of the cylinder (narrow range between the 0.8 s lower bound and stopping on the way)"),
        "delta": Axis(0.0, 0.50, unit="half width",
                      why="offset of the impact point along the struck face; with yaw it sets B's lever arm but does not change A's exit direction"),
        "m_ratio": Axis(0.55, 1.80, scale="log",
                        why="density factor of the wooden block"),
        "e_pair": Axis(E_LO, E_HI, why="restitution (in-situ range)"),
    },
)
def m010(p, w: World):
    """The carrier A is a lying cylinder, not a second box: a sliding box stops within ~60 mm on this table, so a box carrier
        would need 2.7 m/s over 1.29 m. A lying cylinder rolls, and its curved side still makes a corner-edge contact, so
        both bodies still gain translation and rotation.
    """
    rc, hc = 0.030, 0.070
    sx = sy = 0.060
    w.cylinder("A", -0.32, p["delta"] * sy / 2, r=rc, h=hc, mat="glass",
               e=p["e_pair"], lying=True,
               v=(p["vA"], 0.0, 0.0), omega=(0.0, p["vA"] / rc, 0.0), tint=0)
    w.box("B", 0.0, 0.0, size=(sx, sy, 0.070), mat="wood", e=p["e_pair"],
          yaw_deg=p["yaw_B"], rho=700.0 * p["m_ratio"], tint=1)
    w.motion_axis_deg = 0.0
    return w


@classifier("M010")
def _m010_classify(tr, events):
    """Reads the deflection angle of A itself (straight pure rolling along +x before the contact), set by the struck face's
        normal, i.e. the decision axis.
    """
    if not events:
        return "square_hit"
    V = np.asarray(tr["lin_vel"], float)
    i0, i1 = events[0]["frames"]
    deg = _deflect_deg(V, _idx(tr, "A"), i0, i1, lag=2)
    if deg is None:
        return "square_hit"
    if deg < 6.0:
        return "square_hit"
    if deg < 22.0:
        return "oblique_hit"
    return "corner_slip"


@mechanism(
    mid="M011", bodies=3, group="II three- and four-body collision event graphs",
    claims=["touch A B", "touch B C"],
    description="A-B -> B-C, B passes the impulse on to C along a line",
    observables=["C", "T", "O"],
    outcomes=["relay", "relay_late", "break"],
    axes={
        "gap_BC": Axis(0.04, 0.14, unit="m", decision=True,
                       why="centre distance of the second segment: B leaves with about 0.68 of A's speed and its rolling range is about 0.13 m; beyond that B stops halfway and the relay breaks (flip near 0.19 m)"),
        "vA": Axis(0.20, 0.28, unit="m/s",
                   why="initial speed of A (keeps the first contact after 0.8 s)"),
        "m_ratio": Axis(0.80, 2.50, scale="log",
                        why="m_A/m_B: a heavier A gives B more speed, its range grows quadratically and the flip moves out"),
        "mC_ratio": Axis(0.60, 2.00, scale="log", why="m_C/m_B, sets how far C is pushed"),
        "e_pair": Axis(E_LO, E_HI, why="restitution, sets how much speed is passed on at each step"),
    },
)
def m011(p, w: World):
    """Three balls in a row relay the impulse; segment lengths come from the range v^2 / (2 mu_r g)."""
    r = 0.030
    xA, xB = -0.34, -0.06
    w.ball("A", xA, 0.0, r=r, mat="steel", e=p["e_pair"],
           v=(p["vA"], 0.0, 0.0), rho=7850.0 * p["m_ratio"], tint=0)
    w.ball("B", xB, 0.0, r=r, mat="steel", e=p["e_pair"], tint=1)
    w.ball("C", xB + p["gap_BC"], 0.0, r=r, mat="steel", e=p["e_pair"],
           rho=7850.0 * p["mC_ratio"], tint=2)
    w.motion_axis_deg = 0.0
    return w


@classifier("M011")
def _m011_classify(tr, events):
    """Reads whether the impulse reaches the second segment and how late (event-graph reading: AB < BC and the two contact
        times), not where B stops.
    """
    if not _pair(events, "A", "B"):
        return "break"
    bc = _pair(events, "B", "C")
    if not bc:
        return "break"
    return "relay_late" if bc[0]["t0"] > 3.6 else "relay"


@mechanism(
    mid="M012", bodies=3, group="II three- and four-body collision event graphs",
    claims=["touch A B", "touch A C", "order A B A C"],
    description="A keeps moving after A-B -> A-C",
    observables=["C", "T", "O", "D"],
    outcomes=["relay", "relay_late", "no_reach"],
    axes={
        "d_C": Axis(0.10, 0.38, unit="m", decision=True,
                    why="distance of C along A's exit line after the graze: A keeps about 0.74 of its speed, so this range spans reaching C and stopping halfway"),
        "delta_AB": Axis(0.55, 0.85, unit="R_sum",
                         why="offset of A on B: large enough that A keeps its speed (0.74 at offset 0.7; at 0.2 it keeps only 0.34 and never reaches C)"),
        "vA": Axis(0.30, 0.46, unit="m/s",
                   why="initial speed of A (two contacts to feed)"),
        "m_ratio": Axis(0.80, 2.50, scale="log",
                        why="m_B/m_A via densities 7850/sqrt(r) and 7850 sqrt(r) (4965-12412, real metals); it also changes A's exit angle, so C is placed accordingly"),
        "e_pair": Axis(E_LO, E_HI, why="restitution, also enters A's exit angle"),
    },
)
def m012(p, w: World):
    """A grazes B, keeps most of its speed and continues along its exit line into C.

        C is placed on A's analytic exit line (normal impulse along the line of centres, see _exit_after_offcenter), so
        whether A reaches C depends on d_C only. C's radius is 0.040 to tolerate a few degrees of friction-induced error.
    """
    r, rC = 0.030, 0.040
    d = p["delta_AB"]
    s = math.sqrt(max(0.0, 1.0 - d * d))
    mr = p["m_ratio"]
    vx, vy = _exit_after_offcenter(1.0, d, p["e_pair"], mr)
    n = math.hypot(vx, vy) or 1.0
    ux, uy = vx / n, vy / n
    cx, cy = -s * 2 * r, 0.0
    w.ball("A", -0.30, 0.0, r=r, mat="steel", e=p["e_pair"],
           v=(p["vA"], 0.0, 0.0), rho=7850.0 / math.sqrt(mr), tint=0)
    w.ball("B", 0.0, d * 2 * r, r=r, mat="steel", e=p["e_pair"],
           rho=7850.0 * math.sqrt(mr), tint=1)
    w.ball("C", cx + p["d_C"] * ux, cy + p["d_C"] * uy, r=rC, mat="steel",
           e=p["e_pair"], tint=2)
    w.motion_axis_deg = 0.0
    return w


@classifier("M012")
def _m012_classify(tr, events):
    """Reads whether A still reaches C after hitting B (second change of A's velocity; AB < AC), not where A stops."""
    if not _pair(events, "A", "B"):
        return "no_reach"
    ac = _pair(events, "A", "C")
    if not ac:
        return "no_reach"
    return "relay_late" if ac[0]["t0"] > 3.6 else "relay"


@mechanism(
    mid="M013", bodies=3, group="II three- and four-body collision event graphs",
    claims=["touch A B", "touch C B", "order A B C B"],
    description="A hits B first, then C hits B from the other side",
    observables=["O", "T", "D"],
    outcomes=["C_first", "near_simultaneous", "A_first"],
    axes={
        "d_C": Axis(0.015, 0.12, unit="m", decision=True,
                    why="start distance of C: it alone sets when C reaches B and therefore the order CB < AB or AB < CB (flip near 0.30 m within the axis)"),
        "vA": Axis(0.18, 0.26, unit="m/s",
                   why="initial speed of A (keeps the first contact after 0.8 s)"),
        "vC": Axis(0.16, 0.34, unit="m/s", why="initial speed of C, with d_C sets C's arrival time"),
        "m_ratio": Axis(0.60, 2.00, scale="log", why="m_C/m_A, sets the relative size of B's two changes of direction"),
        "e_pair": Axis(E_LO, E_HI, why="restitution (in-situ range)"),
    },
)
def m013(p, w: World):
    """B rests in the middle, A comes from -x and C from +x; which one arrives first is the outcome."""
    r = 0.030
    w.ball("A", -0.27, 0.0, r=r, mat="steel", e=p["e_pair"],
           v=(p["vA"], 0.0, 0.0), tint=0)
    w.ball("B", 0.0, 0.0, r=r, mat="steel", e=p["e_pair"], tint=1)
    w.ball("C", p["d_C"], 0.0, r=r, mat="steel", e=p["e_pair"],
           v=(-p["vC"], 0.0, 0.0), rho=7850.0 * p["m_ratio"], tint=2)
    w.motion_axis_deg = 0.0
    return w


@classifier("M013")
def _m013_classify(tr, events):
    """Reads the order of the two contacts (AB < CB). B is at rest before, each contact pushes it the opposite way; a time
        difference below 0.15 s is its own class (both sides squeeze in at once).
    """
    ab = _pair(events, "A", "B")
    cb = _pair(events, "B", "C")
    if not ab:
        return "C_first"
    if not cb:
        return "A_first"
    dt = cb[0]["t0"] - ab[0]["t0"]
    if abs(dt) < 0.15:
        return "near_simultaneous"
    return "A_first" if dt > 0 else "C_first"


@mechanism(
    mid="M014", bodies=3, group="II three- and four-body collision event graphs",
    claims=["touch A B", "touch A C"],
    description="A hits in between B and C -> the momentum splits into two branches, B and C",
    observables=["C", "T", "O", "D"],
    outcomes=["simultaneous", "skewed", "sequential"],
    axes={
        "delta": Axis(0.0, 1.00, unit="half spacing", decision=True,
                      why="lateral offset of A's approach from the symmetry axis of B and C: 0 = symmetric (both contacts in the same frame), 1.0 = aimed at B's centre (A hits B first, then C); the time difference grows monotonically"),
        "sep": Axis(0.070, 0.105, unit="m",
                    why="centre distance of B and C (both gaps smaller than A's diameter, so A wedges in)"),
        "vA": Axis(0.20, 0.32, unit="m/s",
                   why="initial speed of A"),
        "m_ratio": Axis(0.60, 2.00, scale="log", why="mass ratio of B = C to A, sets the speeds of the two branches"),
        "e_pair": Axis(E_LO, E_HI, why="restitution (in-situ range)"),
    },
)
def m014(p, w: World):
    """A wedges from -x into the gate formed by B and C; the momentum splits in two."""
    r = 0.030
    half = p["sep"] / 2
    w.ball("A", -0.32, p["delta"] * half, r=r, mat="steel", e=p["e_pair"],
           v=(p["vA"], 0.0, 0.0), tint=0)
    w.ball("B", 0.0, +half, r=r, mat="steel", e=p["e_pair"],
           rho=7850.0 * p["m_ratio"], tint=1)
    w.ball("C", 0.0, -half, r=r, mat="steel", e=p["e_pair"],
           rho=7850.0 * p["m_ratio"], tint=2)
    w.motion_axis_deg = 0.0
    return w


@classifier("M014")
def _m014_classify(tr, events):
    """Reads the time difference between the A-B and A-C contacts; B and C are at rest before and the time difference is
        the only quantity monotonic in the offset (final separation mixes in mass ratio and restitution).
    """
    ab = _pair(events, "A", "B")
    ac = _pair(events, "A", "C")
    if not ab or not ac:
        return "sequential"
    dt = abs(ac[0]["t0"] - ab[0]["t0"])
    if dt < 0.03:
        return "simultaneous"
    if dt < 0.14:
        return "skewed"
    return "sequential"


@mechanism(
    mid="M015", bodies=3, group="II three- and four-body collision event graphs",
    claims=["touch A B", "touch C B"],
    description="A and C converge on B from both sides -> B moves left, right or stays almost still",
    observables=["D", "P", "T"],
    outcomes=["right", "balanced", "left"],
    axes={
        "p_ratio": Axis(0.13257, 0.41637, scale="log", decision=True,
                        why="momentum ratio m_C v_C : m_A v_A: below 1 B is pushed to +x, above 1 to -x, near 1 B stays almost in place (three monotonic outcome classes); implemented with densities 5291-11644 (real metals), speeds unchanged"),
        "v_in": Axis(0.20, 0.28, unit="m/s",
                     why="common initial speed of both sides (arrival at 0.95 s; the upper bound keeps the action area within 750 mm)"),
        "dt_skew": Axis(-0.10, 0.10, unit="s",
                        why="arrival time difference of C relative to A (+-0.1 s jitter for diversity; larger values become M013's sequential hits)"),
        "e_pair": Axis(E_LO, E_HI, why="restitution, sets how much of each impulse is passed on"),
        "delta": Axis(0.0, 0.25, unit="R_sum",
                      why="small offsets of both sides (within 0.25 B's lateral scatter stays below 15 deg)"),
    },
)
def m015(p, w: World):
    """A and C hit the resting B from both sides almost simultaneously; the net momentum decides where B goes."""
    r = 0.030
    a = _a_roll("steel")
    t_hit = 0.95
    sq = math.sqrt(p["p_ratio"])
    dA = _dist_in_t(p["v_in"], t_hit, a) + 2 * r
    dC = _dist_in_t(p["v_in"], t_hit + p["dt_skew"], a) + 2 * r
    w.ball("A", -dA, +p["delta"] * 2 * r, r=r, mat="steel", e=p["e_pair"],
           v=(p["v_in"], 0.0, 0.0), rho=7850.0 / sq, tint=0)
    w.ball("B", 0.0, 0.0, r=r, mat="steel", e=p["e_pair"], tint=1)
    w.ball("C", +dC, -p["delta"] * 2 * r, r=r, mat="steel", e=p["e_pair"],
           v=(-p["v_in"], 0.0, 0.0), rho=7850.0 * sq, tint=2)
    w.motion_axis_deg = 0.0
    return w


@classifier("M015")
def _m015_classify(tr, events):
    """Reads which way B moves after both contacts: its final velocity is the net result of the two impulses."""
    if not events:
        return "balanced"
    V = np.asarray(tr["lin_vel"], float)
    k = _idx(tr, "B")
    last = max(e["frames"][1] for e in events if "B" in e["pair"]) \
        if any("B" in e["pair"] for e in events) else events[-1]["frames"][1]
    vx = float(V[min(len(V) - 1, last + 2), k, 0])
    if abs(vx) < 0.03:
        return "balanced"
    return "right" if vx > 0 else "left"


@mechanism(
    mid="M016", bodies=4, group="II three- and four-body collision event graphs",
    claims=["touch A B", "touch C D"],
    description="two independent collisions A-B and C-D -> then B-D",
    observables=["O", "T", "C"],
    outcomes=["two_only", "chain3_late", "chain3"],
    axes={
        "phi_deg": Axis(3.0, 24.0, unit="deg", decision=True,
                        why="convergence angle of the two lanes: B and D must move 25 mm sideways to meet, a path of 0.025/sin(phi); 4 deg needs 0.36 m (beyond B's range, no third contact), 14 deg only 0.10 m (contact); flip near 8 deg"),
        "vin": Axis(0.20, 0.28, unit="m/s",
                    why="initial speeds of A and C"),
        "m_ratio": Axis(1.00, 2.20, scale="log",
                        why="m_A/m_B (= m_C/m_D): heavier strikers give B and D more speed and range, moving the flip"),
        "skew": Axis(-0.03, 0.03, unit="m",
                     why="start offset of C relative to A (+-30 mm for diversity of the event order)"),
        "e_pair": Axis(E_LO, E_HI, why="restitution (in-situ range)"),
    },
)
def m016(p, w: World):
    """Two converging lanes each produce one collision; the struck B and D then meet in the middle.

        Four dynamic bodies is the maximum, so there are no static props; the lanes are defined by the launch directions.
    """
    r = 0.030
    phi = math.radians(p["phi_deg"])
    cx, sx = math.cos(phi), math.sin(phi)
    L = 0.28
    xB, yB = -0.05, +0.055
    w.ball("B", xB, yB, r=r, mat="steel", e=p["e_pair"], tint=1)
    w.ball("D", xB, -yB, r=r, mat="steel", e=p["e_pair"], tint=3)
    w.ball("A", xB - L * cx, yB + L * sx, r=r, mat="steel", e=p["e_pair"],
           v=(p["vin"] * cx, -p["vin"] * sx, 0.0),
           rho=7850.0 * p["m_ratio"], tint=0)
    w.ball("C", xB - (L + p["skew"]) * cx, -yB - (L + p["skew"]) * sx, r=r,
           mat="steel", e=p["e_pair"],
           v=(p["vin"] * cx, +p["vin"] * sx, 0.0),
           rho=7850.0 * p["m_ratio"], tint=2)
    w.motion_axis_deg = 0.0
    return w


@classifier("M016")
def _m016_classify(tr, events):
    """Reads whether the three-event graph closes: the first two contacts always happen by design, only B-D can flip,
        depending on whether B and D keep enough speed to cover the 25 mm sideways.
    """
    if not _pair(events, "A", "B") or not _pair(events, "C", "D"):
        return "two_only"
    bd = _pair(events, "B", "D")
    if not bd:
        return "two_only"
    return "chain3_late" if bd[0]["t0"] > 3.6 else "chain3"


@mechanism(
    mid="M017", bodies=3, group="II three- and four-body collision event graphs",
    claims=["touch A B", "touch B C"],
    description="A-B -> B-C -> C-A, a closed three-body collision loop",
    observables=["O", "C", "T"],
    outcomes=["open_chain", "loop_closed", "no_BC"],
    axes={
        "off_C": Axis(0.015, 0.075, unit="m", decision=True,
                      why="perpendicular offset of C from B's exit line (towards A): it sets the offset of the B-C collision and where C goes: small -> C keeps moving outwards (no loop), 45-58 mm -> C is knocked back into A's lane and A completes the third contact, > 60 mm -> B misses C"),
        "m_ratio": Axis(2.00, 4.50, scale="log",
                        why="m_A/m_B (= m_A/m_C): A must be clearly heavier to keep about 70% of its speed and its direction after the graze (densities of B and C 1744-3925, real materials)"),
        "delta_AB": Axis(0.40, 0.60, unit="R_sum",
                         why="offset of A on B: enough to send B forward-sideways towards C (0.5 = 30 deg exit), not so much that B gets no speed"),
        "d_BC": Axis(0.10, 0.18, unit="m",
                     why="distance from B to C (small so that the second contact comes before 1.5 s)"),
        "vA": Axis(0.30, 0.40, unit="m/s",
                   why="initial speed of A (three contacts to feed; keeps the first contact after 0.8 s)"),
        "e_pair": Axis(E_LO, E_HI,
                       why="restitution: three linked impacts, e decides how much speed remains for the closing contact"),
    },
)
def m017(p, w: World):
    """Heavy A grazes B -> B hits C at an angle -> C is knocked into A's lane and A catches it, closing the loop.

        Impulses between convex bodies only travel forward (a struck body leaves along the line of centres, at most 90 deg
        from the incoming direction, with less speed the larger the angle), so C cannot bounce straight back into A. The
        only feasible loop keeps A fast and straight and pushes C into A's path, which requires A to be clearly heavier
        than B and C (lower bound 2.0 of m_ratio).
    """
    r = 0.030
    d = p["delta_AB"]
    s = math.sqrt(max(0.0, 1.0 - d * d))
    yB = d * 2 * r
    ux, uy = s, d
    nx, ny = d, -s
    cx = 0.0 + p["d_BC"] * ux + p["off_C"] * nx
    cy = yB + p["d_BC"] * uy + p["off_C"] * ny
    light = 7850.0 / p["m_ratio"]
    w.ball("A", -0.36, 0.0, r=r, mat="steel", e=p["e_pair"],
           v=(p["vA"], 0.0, 0.0), tint=0)
    w.ball("B", 0.0, yB, r=r, mat="steel", e=p["e_pair"], rho=light, tint=1)
    w.ball("C", cx, cy, r=r, mat="steel", e=p["e_pair"], rho=light, tint=2)
    w.motion_axis_deg = 0.0
    return w


@classifier("M017")
def _m017_classify(tr, events):
    """Reads whether the contact graph closes; the three classes are ordered by off_C: loop closed / chain only / second
        step misses.
    """
    if not _pair(events, "B", "C"):
        return "no_BC"
    return "loop_closed" if _pair(events, "A", "C") else "open_chain"


@mechanism(
    mid="M018", bodies=3, group="II three- and four-body collision event graphs",
    claims=["touch A B", "touch B C"],
    description="B and C start in contact, A hits them -> B and C go from touching to separated",
    observables=["C", "S", "D"],
    outcomes=["split_even", "split_uneven", "single_side"],
    axes={
        "delta": Axis(0.0, 2.20, unit="R_B", decision=True,
                      why="offset of A's approach from the seam between B and C (in radii of the struck balls): 0 = centre of the seam (equal speeds), 2.2 = past B's centre (almost all to B); the reading |v_C| / (|v_B| + |v_C|) is normalised, independent of mass ratio and restitution"),
        "vA": Axis(0.22, 0.36, unit="m/s",
                   why="initial speed of A"),
        "m_ratio": Axis(0.60, 2.00, scale="log", why="mass ratio of B = C to A"),
        "e_pair": Axis(E_LO, E_HI, why="restitution, sets the separation speed"),
        "mu_pair": Axis(0.05, 0.25,
                        why="ball-ball friction: B and C touch initially; friction decides whether they are pushed apart directly or rub first"),
    },
)
def m018(p, w: World):
    """B and C touch initially (centre distance exactly 2r); A wedges into the seam from -x and pushes them apart."""
    r = 0.030
    w.ball("A", -0.32, p["delta"] * r, r=r, mat="steel", e=p["e_pair"],
           v=(p["vA"], 0.0, 0.0), mu=p["mu_pair"], tint=0)
    w.ball("B", 0.0, +r, r=r, mat="steel", e=p["e_pair"],
           rho=7850.0 * p["m_ratio"], mu=p["mu_pair"], tint=1)
    w.ball("C", 0.0, -r, r=r, mat="steel", e=p["e_pair"],
           rho=7850.0 * p["m_ratio"], mu=p["mu_pair"], tint=2)
    w.motion_axis_deg = 0.0
    return w


@classifier("M018")
def _m018_classify(tr, events):
    """Reads C's share of the wedge: |v_C| / (|v_B| + |v_C|); B and C are at rest before, and the share removes ball speed,
        mass ratio and restitution, leaving only the geometric offset.
    """
    ab = _pair(events, "A", "B")
    ac = _pair(events, "A", "C")
    if not ab and not ac:
        return "single_side"
    V = np.asarray(tr["lin_vel"], float)
    last = max([e["frames"][1] for e in (ab + ac)])
    j = min(len(V) - 1, last + 2)
    sB = float(np.linalg.norm(V[j, _idx(tr, "B"), :2]))
    sC = float(np.linalg.norm(V[j, _idx(tr, "C"), :2]))
    if sB + sC < 1e-3:
        return "single_side"
    frac = sC / (sB + sC)
    if frac > 0.35:
        return "split_even"
    if frac > 0.10:
        return "split_uneven"
    return "single_side"


@mechanism(
    mid="M019", bodies=3, group="II three- and four-body collision event graphs",
    claims=["touch A B", "touch B C"],
    description="after A-B, A and B arrive near C together -> A-C and B-C happen almost at the same time",
    observables=["O", "T", "D"],
    outcomes=["A_only", "A_first", "near_simultaneous", "B_first", "B_only"],
    axes={
        "y_C": Axis(-0.05, 0.09, unit="m", decision=True,
                    why="lateral position of C: after the graze A and B travel on at about 16 deg to each other; C in the gap between them is reached first by whichever lane it is closer to; the time difference is monotonic on this axis"),
        "x_C": Axis(0.17, 0.24, unit="m",
                    why="longitudinal position of C (A and B must have separated, and the action area must stay within 0.75 m)"),
        "delta_AB": Axis(0.12, 0.30, unit="R_sum",
                         why="offset of A on B: small so that A and B travel on together (0.20 = 11.5 deg separation)"),
        "m_ratio": Axis(2.50, 5.00, scale="log",
                        why="m_A/m_B: A must be heavy to keep speed and direction after the graze (B's density 1570-3140)"),
        "vA": Axis(0.26, 0.40, unit="m/s",
                   why="initial speed of A (two contact stages to feed)"),
        "e_pair": Axis(E_LO, E_HI,
                       why="restitution: sets how much speed A keeps after the graze and hence the arrival time difference at C"),
    },
)
def m019(p, w: World):
    """Heavy A grazes B with a small offset; both travel on side by side and reach C together."""
    r = 0.030
    w.ball("A", -0.38, 0.0, r=r, mat="steel", e=p["e_pair"],
           v=(p["vA"], 0.0, 0.0), tint=0)
    w.ball("B", 0.0, p["delta_AB"] * 2 * r, r=r, mat="steel", e=p["e_pair"],
           rho=7850.0 / p["m_ratio"], tint=1)
    w.ball("C", p["x_C"], p["y_C"], r=r, mat="steel", e=p["e_pair"], tint=2)
    w.motion_axis_deg = 0.0
    return w


@classifier("M019")
def _m019_classify(tr, events):
    """Reads the time difference of the secondary double contact: C is at rest before, whoever touches it first pushes it."""
    ac = _pair(events, "A", "C")
    bc = _pair(events, "B", "C")
    if ac and not bc:
        return "A_only"
    if bc and not ac:
        return "B_only"
    if not ac and not bc:
        return "B_only"
    dt = bc[0]["t0"] - ac[0]["t0"]
    if abs(dt) <= 0.10:
        return "near_simultaneous"
    return "A_first" if dt > 0 else "B_first"


@mechanism(
    mid="M020", bodies=3, group="II three- and four-body collision event graphs",
    claims=["touch A B", "touch B C", "order A B B C"],
    description="A-B -> B-C -> B comes back and hits A again",
    observables=["O", "C", "D"],
    outcomes=["no_return", "rear_end", "bounce_back"],
    axes={
        "mC_ratio": Axis(0.30, 2.40, scale="log", decision=True,
                         why="m_C/m_B (mass gradient): after hitting C, B keeps v_B [1 - (1+e) m_C/(m_B+m_C)]: a small ratio lets B run on ahead of A (no third contact), a medium ratio slows B below A (A runs into it), above 1/e B bounces back into A head-on; C's density 2355-18840 (glass to tungsten)"),
        "gap_BC": Axis(0.09, 0.17, unit="m",
                       why="distance from B to C (keeps the third contact before the 4.5 s limit)"),
        "vA": Axis(0.24, 0.36, unit="m/s",
                   why="initial speed of A"),
        "e_pair": Axis(E_LO, E_HI,
                       why="restitution: sets the rebound threshold 1/e, i.e. where the decision axis flips"),
        "mA_ratio": Axis(0.80, 1.60, scale="log",
                         why="m_A/m_B: the speed A keeps decides whether it catches up with B (boundary between rear_end and no_return)"),
    },
)
def m020(p, w: World):
    """In a row: A hits B, B hits C, then: does B come back to A?"""
    r = 0.030
    w.ball("A", -0.34, 0.0, r=r, mat="steel", e=p["e_pair"],
           v=(p["vA"], 0.0, 0.0), rho=7850.0 * p["mA_ratio"], tint=0)
    w.ball("B", 0.0, 0.0, r=r, mat="steel", e=p["e_pair"], tint=1)
    w.ball("C", p["gap_BC"], 0.0, r=r, mat="steel", e=p["e_pair"],
           rho=7850.0 * p["mC_ratio"], tint=2)
    w.motion_axis_deg = 0.0
    return w


@classifier("M020")
def _m020_classify(tr, events):
    """First checks for a second A-B contact, then splits by the sign of B's velocity after B-C: "B turns back into A" and
        "B is slowed down and A catches up" have the same contact graph (AB-BC-AB) but different physics and look different.
    """
    ab = _pair(events, "A", "B")
    bc = _pair(events, "B", "C")
    if not ab or not bc or len(ab) < 2:
        return "no_return"
    V = np.asarray(tr["lin_vel"], float)
    j = min(len(V) - 1, bc[0]["frames"][1] + 2)
    return "bounce_back" if float(V[j, _idx(tr, "B"), 0]) < -0.01 else "rear_end"
