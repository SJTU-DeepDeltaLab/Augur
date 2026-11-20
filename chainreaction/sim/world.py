"""Scene world: an open table top without walls. Mechanism templates only talk to this API.

## Design

Objects start at rest. Instead of giving a body an initial velocity (invisible in a single frame, and a ball given a
linear velocity without the matching spin slides instead of rolling), every launched object is placed on a launch ramp
and set in motion by gravity (`World.launch_ramp()`, about 0.4-1.2 s of run-up).

Walls do not exist by default: there are no walls around the scene. `wall()` is disabled; motion is constrained by low,
always-rendered rails, U-channels and curved tracks.

The table is a finite solid table top (objects can fall off its edge) with its legs at the four corners.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

# Material constants. Sliding friction, rolling resistance and spin deceleration follow measurements of hard balls
# rolling on cloth (Dr. Dave's billiards data); restitution comes from the calibration curve below.
# ball-cloth sliding friction 0.15-0.4 (typ. 0.2), rolling resistance 0.005-0.015, spin deceleration 5-15 rad/s^2,
# ball-ball friction 0.03-0.08
MATERIALS = {
    # density   sliding mu   rolling mu_r   spin deceleration (rad/s^2)
    "steel": dict(rho=7850.0, mu=0.22, mu_r=0.006, spin=8.0),
    "glass": dict(rho=2500.0, mu=0.20, mu_r=0.008, spin=8.0),
    "wood":  dict(rho=700.0,  mu=0.35, mu_r=0.014, spin=12.0),
    "nylon": dict(rho=1150.0, mu=0.28, mu_r=0.011, spin=10.0),
    "rubber": dict(rho=1500.0, mu=0.80, mu_r=0.020, spin=15.0),
}

# table top: strongly dissipative, balls barely bounce (e_ground <= 0.03)
TABLE_SOL = [0.008, 2.00, 9.0e-01, 9.5e-01, 1.0e-03, 5.0e-01, 2.0]
SOL_TAIL = [9.0e-01, 9.5e-01, 1.0e-03, 5.0e-01, 2.0]

# restitution -> sol_params (dampratio), timeconst fixed at 0.030.
# This curve was calibrated in the production scenes (ball on the dissipative table top with rolling resistance and
# spin damping), where the same parameters give e = 0.21-0.53; labels must match what happens in the video, so the
# in-situ values are used (dt = 1/4800 s, sampled at 480 fps).
#
#
# Upper limit 0.53: covers wood (0.5) and most everyday materials, not billiard balls (0.92-0.98).
E_CURVE = [(0.206, 1.20), (0.277, 0.60), (0.300, 0.30), (0.305, 0.15),
           (0.352, 0.08), (0.402, 0.04), (0.459, 0.02), (0.525, 0.01)]
E_MIN, E_MAX = E_CURVE[0][0], E_CURVE[-1][0]


def sol_for_e(e: float) -> list[float]:
    """Look up sol_params for a target restitution (dampratio linearly interpolated between calibration points)."""
    e = min(E_MAX, max(E_MIN, float(e)))
    for i in range(len(E_CURVE) - 1):
        e0, d0 = E_CURVE[i]
        e1, d1 = E_CURVE[i + 1]
        if e0 <= e <= e1:
            t = 0.0 if e1 == e0 else (e - e0) / (e1 - e0)
            return [0.030, d0 + t * (d1 - d0)] + SOL_TAIL
    return [0.030, E_CURVE[-1][1]] + SOL_TAIL


@dataclass
class Body:
    name: str
    shape: str                       # sphere | box | cylinder | capsule
    pos: tuple[float, float, float]
    size: tuple[float, ...]          # sphere:(r,) box:(x,y,z) cylinder:(r,h)
    mat: str = "steel"
    e: float = 0.45
    vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
    omega: tuple[float, float, float] = (0.0, 0.0, 0.0)
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    scored: bool = True
    tint: int = 0
    rho_override: float | None = None
    mu_override: float | None = None

    def char_size(self) -> float:
        """Characteristic size D (used by criteria such as "unsupported height <= 1.0 D")."""
        if self.shape == "sphere":
            return 2 * self.size[0]
        if self.shape == "cylinder":
            return max(2 * self.size[0], self.size[1])
        return max(self.size)


@dataclass
class Prop:
    name: str
    shape: str
    pos: tuple[float, float, float]
    size: tuple[float, ...]
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    kind: str = "ramp"               # ramp | wall | step | post | rail
    mat: str = "wood"
    side: str = ""                   # walls only: "+y" / "-y" / "+x" / "-x"
    # friction override of a static prop; by default as low as the environment (see World.table_mu), raised only for
    # props that are meant to grip objects (rough patches).
    mu_override: float | None = None


@dataclass(frozen=True)
class Hinge:
    """A hinged plate (seesaw / flap door): rotates about one axis through the pivot and collides (unlike a pendulum rod).
        `axis`: "y" = horizontal axis (seesaw), "z" = vertical axis (door); `offset` = plate centre relative to the pivot in
        the body frame (0 for a seesaw, half the plate length for a door).
    """
    name: str
    pivot: tuple                     # (x, y)
    pivot_h: float                   # height of the pivot above the table top
    axis: str
    size: tuple                      # plate (length x, width y, thickness z), body frame
    offset: tuple
    mat: str
    tint: int
    theta0_deg: float
    e: float = 0.30


@dataclass(frozen=True)
class Pend:
    """A pendulum bob. `pivot` is the horizontal position of the pivot, `pivot_h` its height above the table top."""
    name: str
    pivot: tuple
    length: float
    theta0_deg: float
    r: float
    mat: str
    tint: int
    pivot_h: float
    e: float


@dataclass
class World:
    """One scene. Mechanism templates add bodies / props to it and never touch the engine."""
    table_xy: tuple[float, float] = (1.10, 0.75)
    table_top_z: float = 0.75
    table_center: tuple[float, float] = (0.0, 0.0)
    bodies: list[Body] = field(default_factory=list)
    props: list[Prop] = field(default_factory=list)
    motion_axis_deg: float = 0.0     # camera azimuth for frontal views: 0 or 90 only
    # Table friction. Must be lower than the mu of any object: the engine combines the two geoms' frictions with max,
    # so a high table value would override the objects' own friction.
    table_mu: float = 0.02
    # Rolling resistance of the table surface, same unit as MATERIALS mu_r (additive). Rolling resistance depends on the
    # pair ball + surface; the table material sets one of four tiers in production (0.004 / 0.010 / 0.024 / 0.038).
    # 0.0 = hard table (glass/marble, default), 0.010 ~ billiard cloth, 0.030 ~ coarse felt / short-pile carpet
    #
    table_mu_r: float = 0.0
    pendulums: list = field(default_factory=list)
    hinges: list = field(default_factory=list)
    # Automatic launch ramps: mechanisms still write `v=(...)` and the World replaces it by a run down a ramp.
    # Turned off only for calibration scripts and controlled experiments; always True in production.
    auto_launch: bool = True
    # Force the 300 mm long launch ramp (default: chosen automatically from the speed). Used against two gates: main event
    # too early (G6) and objects leaving the table (G8); a long ramp delivers the same speed later and over a longer path.
    force_long_ramp: bool = False
    meta: dict = field(default_factory=dict)

    # -- automatic launch ramps
    def _auto_launch(self, name, x, y, z, v, omega, *, shape, mat, half, mu,
                     half_len=None):
        """Replace an initial velocity by a run down a launch ramp.

                Returns `(x, y, z, v, omega, pitch_rad, yaw_rad)`; unchanged when the ramp is not used.

                The ramp is not used when:
                  * `auto_launch=False` (calibration scripts and controlled experiments);
                  * the horizontal speed is below 0.05 m/s (numerical noise, not a launch);
                  * there is a vertical initial velocity (projectiles are not launched from the ground).

                A given z only means the object sits on its own platform / bridge / step; the ramp is then built with its foot
                at the object's height and the plate thickened down to the table top.

                Spin: a deliberate spin about the vertical axis (omega_z) is kept; horizontal components are dropped because a
                body rolling off the ramp already rolls without slipping (measured omega R / v = 1.00).
        """
        if not self.auto_launch:
            return x, y, z, v, omega, 0.0, 0.0
        vx, vy, vz = (list(v) + [0.0, 0.0, 0.0])[:3]
        if abs(vz) > 1e-9 or math.hypot(vx, vy) < 0.05:
            return x, y, z, v, omega, 0.0, 0.0
        foot = None if z is None else (z - half)
        nx, ny, nz, _t, pitch = self.launch(
            f"ramp:{name}", x, y, vx=vx, vy=vy, ball_mat=mat, r=half,
            half_len=half_len, shape=shape, mu=mu, foot_z=foot)
        om = (0.0, 0.0, float(omega[2]) if len(omega) > 2 else 0.0)
        return nx, ny, nz, (0.0, 0.0, 0.0), om, pitch, math.atan2(vy, vx)

    # -- dynamic bodies
    def ball(self, name, x, y=0.0, *, r=0.030, mat="steel", e=0.45,
             v=(0.0, 0.0, 0.0), omega=(0.0, 0.0, 0.0), tint=0, scored=True,
             rho=None, mu=None, z=None):
        x, y, z, v, omega, _p, _yw = self._auto_launch(
            name, x, y, z, v, omega, shape="sphere", mat=mat, half=r, mu=mu,
            half_len=r)
        self.bodies.append(Body(name, "sphere", (x, y, (self.table_top_z + r) if z is None else z),
                                (r,), mat, e, tuple(v), tuple(omega),
                                scored=scored, tint=tint,
                                rho_override=rho, mu_override=mu))
        return self

    def box(self, name, x, y=0.0, *, size=(0.05, 0.05, 0.05), mat="wood", e=0.35,
            v=(0.0, 0.0, 0.0), omega=(0.0, 0.0, 0.0), yaw_deg=0.0, pitch_deg=0.0,
            tint=0, scored=True, rho=None, mu=None, z=None):
        """Box. `yaw_deg` about the vertical axis, `pitch_deg` about the y axis (needed on ramps).

                A block on a slope needs pitch; otherwise its lower uphill edge sinks into the ramp and the solver blows up
                in the first step.
        """
        x, y, z, v, omega, _pitch, _yaw = self._auto_launch(
            name, x, y, z, v, omega, shape="box", mat=mat, half=size[2] / 2, mu=mu,
            half_len=size[0] / 2)
        if _pitch:
            # the block must lie on the channel surface, otherwise its lower edge sinks into the channel
            pitch_deg = math.degrees(_pitch)
            yaw_deg = math.degrees(_yaw)
        hy = math.radians(yaw_deg) / 2
        hp = math.radians(pitch_deg) / 2
        # pitch (about y) first, then yaw (about z)
        qp = (math.cos(hp), 0.0, math.sin(hp), 0.0)
        qy = (math.cos(hy), 0.0, 0.0, math.sin(hy))
        w0, x0_, y0_, z0_ = qy
        w1, x1_, y1_, z1_ = qp
        q = (w0 * w1 - x0_ * x1_ - y0_ * y1_ - z0_ * z1_,
             w0 * x1_ + x0_ * w1 + y0_ * z1_ - z0_ * y1_,
             w0 * y1_ - x0_ * z1_ + y0_ * w1 + z0_ * x1_,
             w0 * z1_ + x0_ * y1_ - y0_ * x1_ + z0_ * w1)
        self.bodies.append(Body(name, "box",
                                (x, y, self.table_top_z + size[2] / 2 if z is None else z),
                                tuple(size), mat, e, tuple(v), tuple(omega),
                                q, scored, tint, rho, mu))
        return self

    def cylinder(self, name, x, y=0.0, *, r=0.030, h=0.06, mat="wood", e=0.35,
                 v=(0.0, 0.0, 0.0), omega=(0.0, 0.0, 0.0), lying=True, tint=0,
                 scored=True, rho=None, mu=None, z=None, roll_axis="y"):
        """Cylinder. `lying=True` lies on its side and can roll; `roll_axis` sets the rolling direction.

                roll_axis="y": axis along y, rolls along x (default)
                roll_axis="x": axis along x, rolls along y
                roll_axis=<radians>: axis along an arbitrary horizontal direction (oblique crossings)
        """
        x, y, z, v, omega, _pitch, _yaw = self._auto_launch(
            name, x, y, z, v, omega,
            shape=("cylinder" if lying else "box"),      # standing cylinders use the sliding-block table
            mat=mat, half=(r if lying else h / 2), mu=mu,
            half_len=r)
        # A standing cylinder (puck) slides down the ramp, it does not roll; it must not be laid down.
        if not lying:
            q = (1.0, 0.0, 0.0, 0.0)
        else:
            # A lying cylinder rolls only with its axis perpendicular to the direction of motion; the exact axis yaw + 90 deg is
            # used (snapping the axis to x or y made cylinders on oblique lanes skid sideways).
            #
            if _pitch:
                phi = float(_yaw) + math.pi / 2
            elif isinstance(roll_axis, (int, float)):
                phi = float(roll_axis)
            else:
                phi = 0.0 if roll_axis == "x" else math.pi / 2
            # rotate 90 deg about y to lay the local z axis along +x, then by phi about the vertical axis
            a = math.sqrt(0.5)
            c, sn = math.cos(phi / 2), math.sin(phi / 2)
            q = (a * c, -a * sn, a * c, a * sn)
        z = (self.table_top_z + (r if lying else h / 2)) if z is None else z
        self.bodies.append(Body(name, "cylinder", (x, y, z), (r, h), mat, e,
                                tuple(v), tuple(omega), q, scored, tint, rho, mu))
        return self

    # -- static props
    def ramp(self, name, x, y, *, run, drop, width=0.16, d=1, mat="wood", mu=None,
             thick=None, yaw_deg=0.0, base_z=None, kind="ramp"):
        """A straight ramp. `d=+1` means it descends along +x (high end on the -x side).

                `mu`: ramp-surface friction override. Genesis combines contact friction as max(mu_A, mu_B), so a fixed wooden
                surface (0.35) would mask any design that lets an object slip on the ramp.

                Returns the theoretical exit speed at the foot (pure rolling: v = sqrt(2 g drop / 1.4)).

                `thick`: plate thickness, by default `drop + 20 mm` so that the foot of the plate is buried in the table
                (a thin plate leaves a dark wedge-shaped cavity below its high end that renders black).

                Sign: rotating by theta about y changes the height of the +x end by -x sin(theta), so the +x end goes down
                for positive theta.
        """
        ang = math.atan2(drop, run)
        h = ang / 2 * d
        # the plate centre is lowered by half the thickness, otherwise the foot sits 6 mm above the table top and objects
        # drop off a step (which also triggers the "airborne after landing" gate).
        base = self.table_top_z if base_z is None else base_z
        if thick is None:
            # thick enough to reach the table: a ramp on a raised platform must fill the space below it (no dark gap).
            thick = max(0.012, drop + (base - self.table_top_z) + 0.020)
        # the plate length is the hypotenuse hypot(run, drop), not run, so that the horizontal span is exactly `run` and
        # `ramp_z()` matches the surface at both ends.
        slope_len = math.hypot(run, drop)
        z_c = base + drop / 2 - thick / 2 / max(math.cos(ang), 1e-6)
        # pitch (about y) first, then yaw (about z): q = q_z(psi) * q_y(theta/2 already halved)
        psi = math.radians(yaw_deg) / 2
        c1, s1 = math.cos(psi), math.sin(psi)
        c2, s2 = math.cos(h), math.sin(h)
        quat = (c1 * c2, -s1 * s2, c1 * s2, s1 * c2)
        self.props.append(Prop(name, "ramp", (x, y, z_c),
                               (slope_len, width, thick), quat, kind, mat, mu_override=mu))
        return math.sqrt(max(0.0, 2 * 9.81 * drop / 1.4))

    def ramp_z(self, *, cx, run, drop, d=1, at_x):
        """Height of the ramp's top surface at x=at_x. Use it to place balls and blocks on ramps.

                Ramp centre cx, horizontal span run, drop `drop`, `d=+1` descends along +x. The half thickness is included.
        """
        x0 = cx - run / 2
        f = min(1.0, max(0.0, (at_x - x0) / run))     # 0 = high end (for d=+1)
        # The top-surface height does not depend on the thickness (the plate centre is lowered by the same amount); this
        # relies on ramp() using the hypotenuse as plate length.
        top = self.table_top_z + drop / 2
        return top + (drop / 2 - f * drop) * d

    # ------------------------------------------------------- launch ramps (instead of initial velocities)
    #
    # Launch-ramp calibration table, read from chainreaction/frozen/ramp_calib.json (measured: drop -> speed at the foot).
    # The ramp angle is fixed at a clearly visible value and the run follows the drop:
    # rolling bodies 12 deg (well above the start threshold tan(theta) > (7/5) mu_r ~ 0.03)
    # nylon / wood sliders 22 / 26 deg (above arctan(mu) = 15.6 / 19.3 deg so that they slide)
    # Values outside the table raise an error and are never extrapolated (the formula v = sqrt(2 g h / 1.4) is 5-19% high).
    # Recalibrate with chainreaction/sim/calib_ramp.py.
    #
    #
    #
    _CALIB_PATH = Path(__file__).resolve().parents[1] / "frozen/ramp_calib.json"
    _CALIB = json.loads(_CALIB_PATH.read_text())
    RAMP_TAB = {tuple(k.split("|")): v for k, v in _CALIB["entries"].items()}

    @classmethod
    def ramp_speed_range(cls, mat: str, shape: str) -> tuple[float, float]:
        """Speed range that the launch ramp of this (shape, material) can deliver; ask it before choosing a travel distance."""
        e = cls.RAMP_TAB.get((shape, mat))
        if e is None:
            raise ValueError(
                f"launch-ramp calibration has no entry for ({shape}, {mat}); calibrated: {sorted(cls.RAMP_TAB)}. Measure new combinations with chainreaction/sim/calib_ramp.py instead of borrowing another one (ball and cylinder inertia differ by 25%, sliders by an order of magnitude)")
        vs = [r["v"] for r in e["rows"]]
        return min(vs), max(vs)

    @classmethod
    def drop_for_speed(cls, v: float, mat: str = "steel", shape: str = "sphere"):
        """Ramp needed to deliver an object at speed v at the foot. Returns `(drop m, run m, delivery time s, angle rad)`.

                Raises outside the calibrated range (no extrapolation).
        """
        e = cls.RAMP_TAB.get((shape, mat))
        if e is None:
            raise ValueError(
                f"launch-ramp calibration has no entry for ({shape}, {mat}); calibrated: {sorted(cls.RAMP_TAB)}")
        rows = e["rows"]
        lo, hi = rows[0]["v"], rows[-1]["v"]
        if not (lo - 1e-9 <= v <= hi + 1e-9):
            raise ValueError(
                f"the launch ramp for {mat} {shape} delivers only {lo:.3f}-{hi:.3f} m/s, {v:.3f} m/s requested. Change the mechanism's speed axis or the flat run (low arrival speeds come from a longer roll, not from a flatter ramp that no longer looks like a ramp)")
        for i in range(1, len(rows)):
            a, b = rows[i - 1], rows[i]
            if v <= b["v"] + 1e-9:
                k = 0.0 if b["v"] == a["v"] else (v - a["v"]) / (b["v"] - a["v"])
                drop = a["drop"] + k * (b["drop"] - a["drop"])
                run = a["run"] + k * (b["run"] - a["run"])
                t = a["t"] + k * (b["t"] - a["t"])
                return drop, run, t, math.atan2(drop, run)
        r = rows[-1]
        return r["drop"], r["run"], r["t"], math.atan2(r["drop"], r["run"])

    def launch(self, name, at_x, at_y=0.0, *, vx, vy=0.0, ball_mat="steel",
               r=0.030, half_len=None, width=0.12, mat="wood", mu=None,
               shape="sphere", foot_z=None):
        """Launch ramp in an arbitrary horizontal direction: replaces `v=(vx, vy, 0)` by a run down a ramp.

                Returns `(x, y, z, t_deliver, angle rad)`: where to place the object and how long the delivery takes.

                Placement differs between shapes:
                * balls / lying cylinders have one contact point and back off by r sin(theta); they keep at least
                  r sin(theta) + 6 mm from the top edge, otherwise the contact point hangs over the edge and the ball rolls back.
                * blocks / discs touch with their whole base, which must lie completely on the ramp (otherwise they tip over
                  the top edge).
                The object centre is placed half/cos(theta) above the ramp surface (along the vertical), not half.
        """
        v = math.hypot(vx, vy)
        psi = math.atan2(vy, vx)
        drop, run, t_deliver, ang = self.drop_for_speed(v, ball_mat, shape)
        cx = at_x - math.cos(psi) * run / 2
        cy = at_y - math.sin(psi) * run / 2
        foot = self.table_top_z if foot_z is None else foot_z
        self.ramp(name, cx, cy, run=run, drop=drop, width=width,
                  d=1, mat=mat, mu=mu, yaw_deg=math.degrees(psi), base_z=foot)
        if shape in ("sphere", "cylinder"):
            back = run - (r * math.sin(ang) + 0.006)
        else:
            hl = r if half_len is None else half_len
            back = run - (hl + 0.006) * math.cos(ang)
        return (at_x - math.cos(psi) * back,
                at_y - math.sin(psi) * back,
                foot + back * math.tan(ang) + r / math.cos(ang),
                t_deliver, ang)

    def wall(self, name, x, y, *, size, side: str, yaw_deg=0.0, mat="wood"):
        """A side wall; `side` must be given ("+y"/"-y"/"+x"/"-x"). Disabled: walls must never act as a background fence."""
        # Building walls is disabled: a ball bouncing off a wall that the renderer does not draw changes direction for no
        # visible reason. Motion is constrained by low (< 50 mm) visible rails, U-channels or curved tracks instead.
        raise RuntimeError(
            f"{name}: wall() is disabled. Bouncing off an invisible wall is the most frequent visual defect; constrain motion with low rails (height < 0.05 m, always rendered) or a U-channel, and let the decoration gate verify that they are actually touched")
        if side not in ("+x", "-x", "+y", "-y"):
            raise ValueError(f"{name}: wall() must declare side in +x/-x/+y/-y; walls are not background fences")
        h = math.radians(yaw_deg) / 2
        self.props.append(Prop(name, "box", (x, y, self.table_top_z + size[2] / 2),
                               tuple(size), (math.cos(h), 0.0, 0.0, math.sin(h)),
                               "wall", mat, side))
        return self

    def wedge(self, name, x, y, *, run, rise, width=0.10, d=1, mat="wood",
              e=0.35, rho=None, mu=None, scored=True, tint=0):
        """Free wedge: horizontal base, slope rising towards d.

                Approximated by a box pitched about y (Genesis has no triangular prism morph). A tilted plate rests on one edge
                with its centre of mass outside the support and would fall flat, so the thickness is half the rise.
        """
        pitch = math.atan2(rise, run) * d
        h = pitch / 2
        thick = max(0.012, rise * 0.5)
        self.bodies.append(Body(
            name, "box", (x, y, self.table_top_z + thick / 2 + rise / 4),
            (math.hypot(run, rise), width, thick), mat, e, (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (math.cos(h), 0.0, math.sin(h), 0.0), scored, tint, rho, mu))
        return self

    def patch(self, name, x, y, *, size_xy, mu, mat="wood"):
        """Rough patch: a static friction zone level with the table, not a step.

                Not a `w.step()` or a thin plate (a ball would climb a step and bounce, and G2 measures rest height against the
                table), nor a `w.box(scored=False)` (that would be a dynamic body and count as a body).
        """
        # The top surface must not be coplanar with the table (coplanar faces render as a black rectangle in Blender), so the
        # patch is lifted by LIFT and becomes a visible thin felt pad; 0.5 mm is a 1.7% step for a 30 mm ball and does not
        # make it bounce.
        LIFT = 0.0005
        thick = 0.010
        self.props.append(Prop(
            name, "box", (x, y, self.table_top_z + LIFT - thick / 2),
            (size_xy[0], size_xy[1], thick), (1.0, 0.0, 0.0, 0.0),
            "patch", mat, "", float(mu)))
        return self

    def step(self, name, x, y, *, size, mat="wood", mu=None):
        """An extra platform on the table; `size[2]` is the height above the table top.

                The box is sunk 1 mm into the table by making it thicker downwards (its bottom face coplanar with the table
                would render black); the top height is unchanged because callers use `table_top_z + size[2]` as exit height.
        """
        SINK = 0.001
        sz = (size[0], size[1], size[2] + SINK)
        pr = Prop(name, "box", (x, y, self.table_top_z + size[2] - sz[2] / 2),
                  sz, (1.0, 0, 0, 0), "step", mat)
        if mu is not None:
            pr.mu_override = float(mu)
        self.props.append(pr)
        return self

    def pendulum(self, name, x, y, *, length=0.20, theta0_deg=30.0, r=0.024,
                 mat="steel", tint=1, pivot_h=0.26, e=0.35, stand_sign=-1):
        """Pendulum: a ball hanging from a visible thin rod, released from rest at an angle and swinging down under gravity.

                Built as an MJCF body with a hinge (measured period 0.9034 s vs. 2 pi sqrt(L/g) (1 + theta0^2/16) = 0.9078 s).

                Genesis ignores `armature="0"` in MJCF and silently uses 0.1 kg m^2 (56 times the bob's inertia m L^2), which
                slows the swing 7.5 times; the engine therefore sets `set_dofs_armature(0)` / `set_dofs_damping(0)` after
                `sc.build()`.

                `pivot_h`: pivot height above the table. The lowest bob centre is pivot_h - length; it should equal the bob
                radius so that the bob grazes the table at the lowest point (collisions near the lowest point).
        """
        self.pendulums.append(Pend(name, (float(x), float(y)), float(length),
                                   float(theta0_deg), float(r), mat, int(tint),
                                   float(pivot_h), float(e)))
        # Visible pendulum stand: one post behind the bob with an arm reaching to the pivot (a ball hanging from nothing is a
        # support without a visible cause). A single post on the far side (+y; the camera looks from -y), 110 mm behind the
        # swing plane and to the left (-x, the free side), so that it never touches the bob and does not hide it; the arm runs at
        # pivot height above the bob. Both are real static bodies, not render-only decorations.
        #
        #
        BACK, SIDE, POST_W = 0.110, 0.200, 0.022
        # the post is sunk 4 mm into the table (a bottom face coplanar with the table renders black)
        SINK = 0.004
        h = float(pivot_h) + 0.028 + SINK
        # `stand_sign=-1` (default) puts the post at the back left; `+1` mirrors it to the back right (two pendulums side by
        # side with a vertical drop line between them).
        px, py = float(x) + float(stand_sign) * SIDE, float(y) + BACK
        self.props.append(Prop(
            f"pendulum_frame:post:{name}", "box", (px, py, self.table_top_z - SINK + h / 2),
            (POST_W, POST_W, h), (1.0, 0.0, 0.0, 0.0), "stand", "wood", ""))
        yaw = math.atan2(-BACK, -float(stand_sign) * SIDE)          # slanted arm: post top -> pivot
        hy = yaw / 2.0
        self.props.append(Prop(
            f"pendulum_frame:arm:{name}", "box",
            ((px + float(x)) / 2, (py + float(y)) / 2, self.table_top_z + float(pivot_h)),
            (math.hypot(SIDE, BACK) + POST_W, POST_W, POST_W),
            (math.cos(hy), 0.0, 0.0, math.sin(hy)), "stand", "wood", ""))
        return self

    def seesaw(self, name, x, y, *, length=0.30, width=0.06, thick=0.012, pivot_h=0.045,
               mat="wood", theta0_deg=0.0, tint=1, e=0.30):
        """Seesaw: the plate is centred on an axis (along y) between two posts and rotates about it; the plate ends can reach the
                table (asin(pivot_h / (L/2))). The posts are visible supports (kind="stand"); the plate is a dynamic, colliding
                body built by the engine as an MJCF hinge.
        """
        self.hinges.append(Hinge(name, (float(x), float(y)), float(pivot_h), "y",
                                 (float(length), float(width), float(thick)), (0.0, 0.0, 0.0),
                                 mat, int(tint), float(theta0_deg), float(e)))
        POST_W, SINK = 0.016, 0.001
        for sgn, tag in ((-1, "L"), (+1, "R")):
            py = float(y) + sgn * (float(width) / 2 + POST_W / 2 + 0.004)
            self.props.append(Prop(f"seesaw_frame:{tag}:{name}", "box", (float(x), py, self.table_top_z - SINK + (float(pivot_h) + SINK) / 2),
                                   (POST_W, POST_W, float(pivot_h) + SINK), (1.0, 0.0, 0.0, 0.0), "stand", "wood", ""))
        return self

    def hanging_flap(self, name, x, y, *, length=0.09, width=0.12, thick=0.008, clearance=0.006, mat="wood", tint=1, e=0.30):
        """Hanging gate: a plate hangs from a beam across the lane (axis along y), its lower edge `clearance` above the table.
                A ball pushes it, it swings up and back like a curtain. The beam rests on two posts (visible supports).
        """
        pivot_h = float(length) + float(clearance)
        self.hinges.append(Hinge(name, (float(x), float(y)), pivot_h, "y",
                                 (float(thick), float(width), float(length)), (0.0, 0.0, -float(length) / 2),
                                 mat, int(tint), 0.0, float(e)))
        POST_W, SINK = 0.016, 0.001
        h_post = pivot_h + 0.006 + POST_W / 2
        for sgn, tag in ((-1, "L"), (+1, "R")):
            py = float(y) + sgn * (float(width) / 2 + POST_W / 2 + 0.006)
            self.props.append(Prop(f"gate_frame:post{tag}:{name}", "box", (float(x), py, self.table_top_z - SINK + (h_post + SINK) / 2),
                                   (POST_W, POST_W, h_post + SINK), (1.0, 0.0, 0.0, 0.0), "stand", "wood", ""))
        span = float(width) + 2 * (POST_W + 0.006) - 0.004   # beam ends are recessed 2 mm from the outer post faces (flush faces would be coplanar overlaps)
        # the beam is 2 mm thicker than the posts front and back (otherwise the post tops inside the beam overlap coplanar)
        self.props.append(Prop(f"gate_frame:beam:{name}", "box", (float(x), float(y), self.table_top_z + pivot_h + 0.006 + POST_W / 2),
                               (POST_W + 0.004, span, POST_W), (1.0, 0.0, 0.0, 0.0), "stand", "wood", ""))
        return self

    def swing_door(self, name, x, y, *, length=0.14, height=0.07, thick=0.010, mat="wood", theta0_deg=0.0, tint=1, e=0.30):
        """Flap door: rotates about a vertical axis on a post at (x, y); closed, the door extends `length` from the hinge along -y.
        A ball pushes the door along +x, it swings open and back.
        """
        self.hinges.append(Hinge(name, (float(x), float(y)), float(height) / 2 + 0.003, "z",
                                 (float(thick), float(length), float(height)), (0.0, -float(length) / 2, 0.0),
                                 mat, int(tint), float(theta0_deg), float(e)))
        SINK = 0.001
        h = float(height) + 0.03 + SINK
        self.props.append(Prop(f"gate_post:{name}", "cylinder", (float(x), float(y) + 0.012, self.table_top_z - SINK + h / 2),
                               (0.008, h), (1.0, 0.0, 0.0, 0.0), "stand", "wood", ""))
        return self

    def post(self, name, x, y, *, r=0.012, h=0.05, mat="wood"):
        # bottom sunk 1 mm into the table (as in step()): a face coplanar with the table renders black (gate B2)
        SINK = 0.001
        self.props.append(Prop(name, "cylinder", (x, y, self.table_top_z + h / 2 - SINK / 2),
                               (r, h + SINK), (1.0, 0, 0, 0), "post", mat))
        return self

    # -- used by the gates and the framing
    @staticmethod
    def _half_extents(shape, size):
        """Per-axis half extents (body frame)."""
        if shape == "sphere":
            r = size[0]
            return (r, r, r)
        if shape == "cylinder":
            r, h = size[0], size[1]
            return (r, r, h / 2.0)          # body frame: axis along z, rotation carried by the quaternion
        # box / ramp / step / wall / patch ... all treated as boxes
        v = list(size) + [0.0, 0.0, 0.0]
        return (v[0] / 2.0, v[1] / 2.0, v[2] / 2.0)

    @staticmethod
    def _rotated_half(h, q):
        """Axis-aligned half extents of a box rotated by quaternion q: |R| times h."""
        w, x, y, z = q
        R = ((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
             (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
             (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)))
        return tuple(sum(abs(R[i][j]) * h[j] for j in range(3)) for i in range(3))

    def _pend_points(self):
        """Extent of a pendulum in the image: the pivot itself, both ends of the swing and the rest point.

                The pivot is included so that the rod is never cut off by the top of the frame.
        """
        pts = []
        for pd in getattr(self, "pendulums", []):
            px, py = pd.pivot
            pz = self.table_top_z + pd.pivot_h
            a = math.radians(abs(pd.theta0_deg))
            for sx in (-1.0, 1.0):
                pts.append(((px + sx * pd.length * math.sin(a), py,
                             pz - pd.length * math.cos(a)), (pd.r, pd.r, pd.r)))
            pts.append(((px, py, pz - pd.length), (pd.r, pd.r, pd.r)))
            pts.append(((px, py, pz), (0.012, 0.012, 0.012)))     # pivot / suspension point
        return pts

    def action_bbox(self, pad=0.02):
        """Bounding box of the action area; the framing covers it, not the whole table.

                Uses true per-axis half extents (rotated ramps use the axis-aligned extents after rotation); treating elongated
                props as spheres made the box many times too large and the objects tiny in the image.
        """
        xs, ys, zs = [], [], []
        for b in self.bodies:
            h = self._rotated_half(self._half_extents(b.shape, b.size), b.quat)
            xs += [b.pos[0] - h[0] - pad, b.pos[0] + h[0] + pad]
            ys += [b.pos[1] - h[1] - pad, b.pos[1] + h[1] + pad]
            zs += [b.pos[2] - h[2] - pad, b.pos[2] + h[2] + pad]
        for p in self.props:
            h = self._rotated_half(self._half_extents(p.shape, p.size), p.quat)
            xs += [p.pos[0] - h[0] - pad, p.pos[0] + h[0] + pad]
            ys += [p.pos[1] - h[1] - pad, p.pos[1] + h[1] + pad]
            # the lower edge of props is clamped to the table top: the part below the table is never visible (thick ramps reach
            # far below the table and would push the camera back).
            zs += [max(p.pos[2] - h[2], self.table_top_z - 0.005) - pad,
                   p.pos[2] + h[2] + pad]
        # hinged plates: the rotation envelope of the plate (every reachable pose lies in this box)
        for hg in getattr(self, "hinges", []):
            L = math.hypot(hg.size[0] / 2 + abs(hg.offset[0]), hg.size[1] / 2 + abs(hg.offset[1]))
            cx, cy, cz = hg.pivot[0], hg.pivot[1], self.table_top_z + hg.pivot_h
            if hg.axis == "y":
                xs += [cx - L - pad, cx + L + pad]; ys += [cy - hg.size[1] / 2 - pad, cy + hg.size[1] / 2 + pad]
                zs += [max(cz - L, self.table_top_z) - pad, cz + hg.size[2] + pad]
            else:
                xs += [cx - L - pad, cx + L + pad]; ys += [cy - L - pad, cy + L + pad]
                zs += [self.table_top_z - pad, cz + hg.size[2] / 2 + pad]
        # pendulums: the pivot and both swing ends must be in the image (the rod must be visible)
        for pos, h in self._pend_points():
            xs += [pos[0] - h[0] - pad, pos[0] + h[0] + pad]
            ys += [pos[1] - h[1] - pad, pos[1] + h[1] + pad]
            zs += [pos[2] - h[2] - pad, pos[2] + h[2] + pad]
        if not xs:
            raise ValueError("no visible object in the scene: the mechanism built no body, prop or pendulum")
        return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))
