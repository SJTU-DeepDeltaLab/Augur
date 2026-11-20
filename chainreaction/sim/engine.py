"""Engine layer: run a World with Genesis and record the trajectory.

Settings (all measured, do not change):

1. Time step 1/4800 s. With the same contact parameters, dt = 1/800 gives a ball-ball restitution of 1.202 (energy is
   created in every collision), 1/4800 gives 0.446 and 1/19200 converges to 0.455.
2. Restitution per contact pair. Genesis has no restitution parameter, only sol_params, which it averages over the two
   geoms; the table and the environment are therefore strongly dissipative and every object carries its own e.
3. Spin damping. Coulomb friction does not stop a ball spinning in place (the contact point is on the axis), so a
   spin deceleration of 5-15 rad/s^2 is applied about the vertical axis.
4. Rolling resistance a = k g / 1.4 with k = (7/5) mu_r, mu_r in the measured billiard range plus the table tier.

Backend: gs.cpu, precision 64, Euler integrator.

Output npz: positions / quaternions / lin_vel / ang_vel / names / fps / dt and per-frame contacts.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

from .world import MATERIALS, TABLE_SOL, World, sol_for_e

DT = 1.0 / 4800          # do not go back to 1/800: collisions create energy at that step size (measured e = 1.2-189)
FPS = 24
# base friction of the environment (table / floor / props); must be lower than any object's mu because the engine
# combines the two geoms' frictions with max.
BASE_MU = 0.02


def _init_gs():
    import genesis as gs
    if not getattr(gs, "_v6_inited", False):
        gs.init(backend=gs.cpu, precision="64", logging_level="warning")
        gs._v6_inited = True
    return gs


def release():
    """Release all Genesis scenes and the kernel memory; the next rollout re-initialises Genesis.

        Scenes are never destroyed by Genesis and each rollout keeps about 25 MB (CPU-backend fields only grow); long
        worker processes with heavy scenes then crash with a segmentation fault. Releasing and re-initialising costs 4-8 s
        (kernels are cached on disk) and does not change the results (bit-identical trajectories).
    """
    import genesis as gs
    if getattr(gs, "_v6_inited", False):
        gs.destroy()
        gs._v6_inited = False


def _quat_to_R(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def build_scene(w: World):
    gs = _init_gs()
    sc = gs.Scene(
        sim_options=gs.options.SimOptions(dt=DT, substeps=1),
        rigid_options=gs.options.RigidOptions(
            integrator=gs.integrator.Euler,
            constraint_solver=gs.constraint_solver.Newton),
        show_viewer=False,
    )
    # floor (objects that fall off the table land here)
    ground = sc.add_entity(gs.morphs.Plane())

    # table top: a finite solid body, not an infinite plane (objects can fall off)
    #
    # The table friction is kept very low (0.02): Genesis uses the maximum of the two geoms' frictions, so with 0.30 on
    # the table objects with mu = 0.02 / 0.10 / 0.30 all slid the same 58 mm. With 0.02, max(mu_object, 0.02) = mu_object.
    tw, th = w.table_xy
    table = sc.add_entity(
        gs.morphs.Box(size=(tw, th, 0.045),
                      pos=(w.table_center[0], w.table_center[1], w.table_top_z - 0.0225),
                      fixed=True),
        material=gs.materials.Rigid(rho=700.0, friction=float(
            getattr(w, "table_mu", None) or BASE_MU)))

    props = []
    for p in w.props:
        m = MATERIALS.get(p.mat, MATERIALS["wood"])
        if p.shape == "cylinder":
            morph = gs.morphs.Cylinder(radius=p.size[0], height=p.size[1],
                                       pos=p.pos, quat=p.quat, fixed=True)
        else:
            morph = gs.morphs.Box(size=tuple(p.size), pos=p.pos, quat=p.quat, fixed=True)
        # props likewise carry no high friction of their own; exception: props meant to grip objects (rough patches) raise it
        # with mu_override.
        _pmu = getattr(p, "mu_override", None)
        props.append(sc.add_entity(morph, material=gs.materials.Rigid(
            rho=m["rho"], friction=float(_pmu) if _pmu is not None else BASE_MU)))

    ents, rollers = [], []
    for b in w.bodies:
        m = MATERIALS.get(b.mat, MATERIALS["steel"])
        rho = b.rho_override if b.rho_override is not None else m["rho"]
        mu = b.mu_override if b.mu_override is not None else m["mu"]
        if b.shape == "sphere":
            morph = gs.morphs.Sphere(radius=b.size[0], pos=b.pos)
        elif b.shape == "cylinder":
            morph = gs.morphs.Cylinder(radius=b.size[0], height=b.size[1],
                                       pos=b.pos, quat=b.quat)
        elif b.shape == "box":
            morph = gs.morphs.Box(size=tuple(b.size), pos=b.pos, quat=b.quat)
        else:
            # unknown shapes must raise instead of silently being built as boxes
            raise ValueError(
                f"{b.name}: unsupported shape {b.shape!r}. Only sphere/box/cylinder are supported; approximate capsules/ellipsoids/cones with the closest convex body and say so in notes")
        ents.append(sc.add_entity(morph, material=gs.materials.Rigid(rho=rho, friction=mu)))

    # pendulums: MJCF hinge entities must be added before sc.build() (the scene is locked afterwards), while the armature
    # must be reset after build (see World.pendulum).
    pend_ents = []
    for pd in getattr(w, "pendulums", []):
        pend_ents.append(_add_pendulum(sc, gs, w, pd))
    for hg in getattr(w, "hinges", []):                      # hinged plates (seesaw / flap door) are recorded as "hg", pendulums as "pd"
        pend_ents.append(_add_hinge(sc, gs, w, hg))
    sc.build()

    # contact parameters: table / floor / props strongly dissipative; dynamic bodies use the calibration curve for their e
    for g in ground.geoms:
        g.set_sol_params(np.array(TABLE_SOL))
    for g in table.geoms:
        g.set_sol_params(np.array(TABLE_SOL))
    for pe in props:
        for g in pe.geoms:
            g.set_sol_params(np.array(TABLE_SOL))
    for e_, b in zip(ents, w.bodies):
        sol = np.array(sol_for_e(b.e))
        for g in e_.geoms:
            g.set_sol_params(sol)

    # initial linear / angular velocity
    for e_, b in zip(ents, w.bodies):
        v = list(b.vel) + list(b.omega)
        if any(abs(x) > 1e-9 for x in v):
            e_.set_dofs_velocity(np.array(v, dtype=float))

    for e_, b in zip(ents, w.bodies):
        m = MATERIALS.get(b.mat, MATERIALS["steel"])
        mass = float(np.asarray(e_.get_mass()).reshape(-1)[0])
        R = b.size[0] if b.shape in ("sphere", "cylinder") else b.char_size() / 2
        # Rolling resistance only for bodies that really roll: balls and lying cylinders. Whether a cylinder lies is
        # re-evaluated every step (a standing cylinder that falls over starts rolling). Boxes slide; their deceleration comes
        # from Coulomb friction in the engine.
        rollers.append({
            "ent": e_, "body": b, "mass": mass, "R": R,
            "shape": b.shape,
            "rolls": b.shape == "sphere",     # balls always; cylinders re-evaluated every step
            # rolling resistance a = k g / 1.4, k = (7/5) mu_r, with mu_r = ball material + table surface (a property of the pair)
            "k_roll": 1.4 * (m["mu_r"] + float(getattr(w, "table_mu_r", 0.0) or 0.0)),
            # spin damping: target angular deceleration in rad/s^2 (ball on cloth: 5-15)
            "spin": m["spin"],
            "I_spin": 0.4 * mass * R * R if b.shape == "sphere" else 0.5 * mass * R * R,
        })
    return sc, ents, rollers, table, props, pend_ents


def _pend_mjcf(w, pd) -> str:
    """MJCF of one pendulum: the rod is a visible capsule, the bob hangs at its end."""
    from .world import MATERIALS
    rho = MATERIALS[pd.mat]["rho"]
    px, py = pd.pivot
    pz = w.table_top_z + pd.pivot_h
    return f"""<mujoco model="pend_{pd.name}">
  <compiler angle="radian"/>
  <default><joint armature="0" damping="0" limited="false"/></default>
  <worldbody>
    <body name="anchor_{pd.name}" pos="{px} {py} {pz}">
      <geom name="anch_{pd.name}" type="box" size="0.010 0.010 0.010"
            contype="0" conaffinity="0" density="1"/>
      <body name="bob_{pd.name}" pos="0 0 0">
        <joint name="hinge_{pd.name}" type="hinge" axis="0 1 0" pos="0 0 0"/>
        <geom name="rod_{pd.name}" type="capsule"
              fromto="0 0 0 0 0 -{pd.length}" size="0.0028"
              contype="0" conaffinity="0" density="200"/>
        <geom name="bobg_{pd.name}" type="sphere" pos="0 0 -{pd.length}"
              size="{pd.r}" density="{rho}"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""


def _hinge_mjcf(w, hg) -> str:
    """MJCF of a hinged plate: body origin at the pivot, one hinge joint (axis y or z), one colliding box geom at `offset`."""
    from .world import MATERIALS
    rho = MATERIALS[hg.mat]["rho"]
    px, py = hg.pivot
    pz = w.table_top_z + hg.pivot_h
    ax = "0 1 0" if hg.axis == "y" else "0 0 1"
    hx, hy, hz = (v / 2 for v in hg.size)
    ox, oy, oz = hg.offset
    return f"""<mujoco model="hinge_{hg.name}">
  <compiler angle="radian"/>
  <default><joint armature="0" damping="0" limited="false"/></default>
  <worldbody>
    <body name="anchor_{hg.name}" pos="{px} {py} {pz}">
      <geom name="anch_{hg.name}" type="box" size="0.005 0.005 0.005"
            contype="0" conaffinity="0" density="1"/>
      <body name="plank_{hg.name}" pos="0 0 0">
        <joint name="hinge_{hg.name}" type="hinge" axis="{ax}" pos="0 0 0"/>
        <geom name="plankg_{hg.name}" type="box" pos="{ox} {oy} {oz}"
              size="{hx} {hy} {hz}" density="{rho}"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""


def _add_hinge(sc, gs, w, hg):
    import tempfile
    f = tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False)
    f.write(_hinge_mjcf(w, hg)); f.close()
    ent = sc.add_entity(gs.morphs.MJCF(file=f.name))
    return {"ent": ent, "hg": hg, "xml": f.name}


def _add_pendulum(sc, gs, w, pd):
    """Build one pendulum and return (entity, pendulum record). Armature/damping are reset after build."""
    import tempfile
    f = tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False)
    f.write(_pend_mjcf(w, pd)); f.close()
    ent = sc.add_entity(gs.morphs.MJCF(file=f.name))
    return {"ent": ent, "pd": pd, "xml": f.name}


def _apply_damping(rollers, dt=DT, gsub=9.81):
    """Rolling resistance + spin damping, applied by decaying the velocities directly (not with control_dofs_force).

        `control_dofs_force` on a free body is a persistent control input, not a one-step force: a torque computed from
        the current omega keeps acting after omega has changed and injects energy (more damping made balls spin and move
        faster). Instead the velocities are read every step, decayed with a Coulomb-type damping and written back, with a
        clamp that never crosses zero, so this cannot add energy.
    """
    for r in rollers:
        e_ = r["ent"]
        dv = np.asarray(e_.get_dofs_velocity()).reshape(-1).copy()
        if dv.size < 6:
            continue
        v, w = dv[0:3], dv[3:6]
        changed = False

        # rolling resistance: decay linear velocity and rolling angular velocity together (keeps the rolling constraint);
        # decaying only omega transfers just 2/7 of the change to the linear velocity once friction re-establishes rolling.
        #
        #     L = (2/5)mR²ω + mvR = (7/5)mRv
        sp = float(np.linalg.norm(v[:2]))
        a_roll = r["k_roll"] * gsub / 1.4          # a = k·g/1.4
        _rolls = r.get("rolls", True)
        if not _rolls and r.get("shape") == "cylinder":
            # a cylinder lies when its axis (local z) is more than 45 deg from the vertical; re-evaluated every step
            q = np.asarray(e_.get_quat()).reshape(-1)[:4]
            wq, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
            up_z = 1.0 - 2.0 * (qx * qx + qy * qy)
            _rolls = abs(up_z) < 0.707
        if _rolls and sp > 1e-6:
            dvv = min(sp, a_roll * dt)
            u = v[:2] / sp
            v[0] -= dvv * u[0]
            v[1] -= dvv * u[1]
            # rolling axis = z x u; reduce the matching omega component by dvv / R
            ax = np.array([-u[1], u[0]])           # horizontal component of z x u
            dw = dvv / max(r["R"], 1e-6)
            w[0] -= dw * ax[0]
            w[1] -= dw * ax[1]
            changed = True

        # spin damping: only the vertical component (the horizontal ones were handled above)
        wz = float(w[2])
        if abs(wz) > 1e-6:
            w[2] = math.copysign(max(0.0, abs(wz) - r["spin"] * dt), wz)
            changed = True

        if changed:
            dv[0:3], dv[3:6] = v, w
            e_.set_dofs_velocity(dv)


RELEASE_EVERY = int(os.environ.get("CHAINREACTION_RELEASE_EVERY", "8"))   # release Genesis every N rollouts (0 = never)
_since_release = 0


def rollout(w: World, seconds: float = 5.04, fps: int = FPS):
    """Run one trajectory; every RELEASE_EVERY rollouts the Genesis scenes are released (see release). Returns numpy copies
        that do not depend on the scene objects.
    """
    global _since_release
    try:
        return _rollout_impl(w, seconds, fps)
    finally:
        _since_release += 1
        if RELEASE_EVERY and _since_release >= RELEASE_EVERY:
            release(); _since_release = 0


def _rollout_impl(w: World, seconds: float, fps: int):
    """Run one trajectory.

        Contacts are taken from the simulator at every simulation step (collider.get_contacts()), not inferred from the
        24 fps positions, which miss fast contacts (a ball at 0.55 m/s moves 23 mm per frame).
    """
    sc, ents, rollers, table, prop_ents, pend_ents = build_scene(w)
    # after sc.build(): Genesis ignores the MJCF armature and uses 0.1, which makes the pendulum period 7.5 times too long
    for pe in pend_ents:
        if "hg" in pe:                                        # hinged plates: reset the armature as well; damping 2I/tau with I the plate's moment of inertia about the pivot
            e_, hg = pe["ent"], pe["hg"]
            e_.set_dofs_armature(np.zeros(e_.n_dofs))
            _m = float(np.asarray(e_.get_mass()).reshape(-1)[0])
            _L = math.hypot(hg.size[0] / 2 + abs(hg.offset[0]), hg.size[1] / 2 + abs(hg.offset[1]))
            _I = max(_m * _L * _L / 3.0, 1e-6)
            e_.set_dofs_damping(np.full(e_.n_dofs, 2.0 * _I / 3.0))
            e_.set_dofs_position(np.array([math.radians(hg.theta0_deg)]))
            continue
        e_, pd = pe["ent"], pe["pd"]
        e_.set_dofs_armature(np.zeros(e_.n_dofs))
        # Hinge damping so that the swing visibly decays (real pendulums lose amplitude to air drag and bearing friction):
        # c = 2I/tau with tau = 4 s (amplitude halves in about 3 s), I = m L^2 of the bob, so long or heavy pendulums decay alike.
        #
        _m = float(np.asarray(e_.get_mass()).reshape(-1)[0])
        _I = max(_m * pd.length ** 2, 1e-6)
        e_.set_dofs_damping(np.full(e_.n_dofs, 2.0 * _I / 4.0))
        e_.set_dofs_position(np.array([math.radians(pd.theta0_deg)]))
    n_steps = int(round(seconds / DT))
    every = int(round(1.0 / (fps * DT)))
    names = [b.name for b in w.bodies]
    # geom index -> name. Table / floor are "_env"; props get their own names so that gates (e.g. G4 "unexplained lane
    # change") can tell when an object rolls on a ramp or a rough patch. The table keeps "_env" because objects touch it all
    # the time. `contact_events` still filters prop contacts (`a not in scored`); only gates that need them read
    # frame_contacts directly.
    #
    #
    gid = {}
    for e_, b in zip(ents, w.bodies):
        for g in e_.geoms:
            gid[int(g.idx)] = b.name
    for e_, pr in zip(prop_ents, w.props):
        for g in e_.geoms:
            gid[int(g.idx)] = f"prop:{pr.name}"
    for pe in pend_ents:                       # pendulum bobs / hinged plates take part in contact detection
        for g in pe["ent"].geoms:
            gid[int(g.idx)] = (pe["hg"].name if "hg" in pe else pe["pd"].name)
    # Pendulum bobs are recorded as extra bodies in the npz. get_pos/get_quat of an MJCF entity return the base (constant),
    # so the bob's world position is computed from the link quaternion; all gates and contact criteria then work unchanged.
    for pe in pend_ents:
        names.append(pe["hg"].name if "hg" in pe else pe["pd"].name)

    def _hinge_state(pe):
        """Hinged plates: record the plate-centre world position + link quaternion; velocity = omega x (centre - pivot)."""
        e_, hg = pe["ent"], pe["hg"]
        lq = np.asarray(e_.get_links_quat()).reshape(-1, 4)[-1]
        lp = np.asarray(e_.get_links_pos()).reshape(-1, 3)[-1]
        wq, qx, qy, qz = [float(v) for v in lq]
        R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * wq), 2 * (qx * qz + qy * wq)],
                      [2 * (qx * qy + qz * wq), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * wq)],
                      [2 * (qx * qz - qy * wq), 2 * (qy * qz + qx * wq), 1 - 2 * (qx * qx + qy * qy)]])
        r = R @ np.asarray(hg.offset, float)
        pos = np.asarray(lp, float) + r
        dv = np.asarray(e_.get_dofs_velocity()).reshape(-1)
        om = float(dv[0]) if dv.size else 0.0
        axis = np.array([0.0, 1.0, 0.0]) if hg.axis == "y" else np.array([0.0, 0.0, 1.0])
        return pos, np.array([wq, qx, qy, qz], float), np.cross(om * axis, r), om * axis

    def _pend_state(pe):
        if "hg" in pe:
            return _hinge_state(pe)
        e_, pd = pe["ent"], pe["pd"]
        lq = np.asarray(e_.get_links_quat()).reshape(-1, 4)[-1]
        lp = np.asarray(e_.get_links_pos()).reshape(-1, 3)[-1]
        wq, qx, qy, qz = [float(v) for v in lq]
        # R(q)·(0,0,-L)
        vx = 2 * (qx * qz + wq * qy) * (-pd.length)
        vy = 2 * (qy * qz - wq * qx) * (-pd.length)
        vz = (1 - 2 * (qx * qx + qy * qy)) * (-pd.length)
        pos = np.array([lp[0] + vx, lp[1] + vy, lp[2] + vz], float)
        dv = np.asarray(e_.get_dofs_velocity()).reshape(-1)
        om = float(dv[0]) if dv.size else 0.0
        # ω ŷ × r,r=(vx,0,vz):(a×b)_x = a_y b_z = vz,(a×b)_z = -a_y b_x = -vx
        # (sign check: an earlier version had the direction reversed; energy-based gates do not notice, direction-based ones do)
        vel = np.array([om * vz, 0.0, -om * vx], float)
        return pos, np.array([wq, qx, qy, qz], float), vel, np.array([0.0, om, 0.0])

    P, Q, V, W = [], [], [], []
    frame_contacts, cur = [], {}
    solver = sc.sim.rigid_solver
    for i in range(n_steps):
        _apply_damping(rollers)
        sc.step()
        c = solver.collider.get_contacts()
        if c is not None:
            ga = np.atleast_1d(c["geom_a"]).ravel()
            gb = np.atleast_1d(c["geom_b"]).ravel()
            pen = np.atleast_1d(c["penetration"]).ravel()
            for x, y, pd in zip(ga, gb, pen):
                na, nb = gid.get(int(x), "_env"), gid.get(int(y), "_env")
                if na == "_env" and nb == "_env":
                    continue
                key = tuple(sorted((na, nb)))
                d = cur.get(key)
                cur[key] = float(pd) if d is None else max(d, float(pd))
        if i % every == 0:
            _p = [np.asarray(e.get_pos()).reshape(-1)[:3].copy() for e in ents]
            _q = [np.asarray(e.get_quat()).reshape(-1)[:4].copy() for e in ents]
            _v = [np.asarray(e.get_vel()).reshape(-1)[:3].copy() for e in ents]
            _w = [np.asarray(e.get_ang()).reshape(-1)[:3].copy() for e in ents]
            for pe in pend_ents:
                pp, qq, vv, ww = _pend_state(pe)
                _p.append(pp); _q.append(qq); _v.append(vv); _w.append(ww)
            P.append(_p); Q.append(_q); V.append(_v); W.append(_w)
            frame_contacts.append({"|".join(k): round(v, 6) for k, v in cur.items()})
            cur = {}
    return {
        "frame_contacts": frame_contacts,
        "mass": ([float(np.asarray(e.get_mass()).reshape(-1)[0]) for e in ents]
                 + [float(np.asarray(pe["ent"].get_mass()).reshape(-1)[0]) for pe in pend_ents]),
        "positions": np.asarray(P, dtype=float),
        "quaternions": np.asarray(Q, dtype=float),
        "lin_vel": np.asarray(V, dtype=float),
        "ang_vel": np.asarray(W, dtype=float),
        "names": names, "fps": fps, "dt": DT,
        "table_top_z": w.table_top_z,
        "table_xy": list(w.table_xy),
        "table_center": list(w.table_center),
        "char_size": ([b.char_size() for b in w.bodies]
                      + [(max(pe["hg"].size) if "hg" in pe else 2 * pe["pd"].r) for pe in pend_ents]),
        # per-axis half extents in the body frame + shape: G8 checks whether any part of an object (not just its centre)
        # sticks out over the table edge. Spheres are marked separately (|R| (r,r,r) would give sqrt(3) r).
        "half_local": ([list(World._half_extents(b.shape, b.size)) for b in w.bodies]
                       + [([v / 2 for v in pe["hg"].size] if "hg" in pe else [pe["pd"].r] * 3) for pe in pend_ents]),
        "shapes": [b.shape for b in w.bodies] + [("box" if "hg" in pe else "sphere") for pe in pend_ents],
        "scored": [b.scored for b in w.bodies] + [True] * len(pend_ents),
        # Which bodies are pendulum bobs or hinged plates: G2 (airborne after landing) and G4 (unexplained lane change) skip
        # them, since a hanging bob is off the ground and reverses every half period, and a plate rotates about a fixed axis.
        "pendulums": [(pe["hg"].name if "hg" in pe else pe["pd"].name) for pe in pend_ents],
    }


def save(tr: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, positions=tr["positions"], quaternions=tr["quaternions"],
        lin_vel=tr["lin_vel"], ang_vel=tr["ang_vel"],
        names=np.array(tr["names"]), fps=tr["fps"], dt=tr["dt"],
        char_size=np.array(tr["char_size"]), scored=np.array(tr["scored"]),
        half_local=np.array(tr["half_local"], dtype=float), shapes=np.array(tr["shapes"]),
        pendulums=np.array(tr.get("pendulums", []), dtype=object),
        table_top_z=tr["table_top_z"], table_xy=np.array(tr["table_xy"]),
        table_center=np.array(tr["table_center"]),
        mass=np.array(tr["mass"]),
        frame_contacts=np.array(json.dumps(tr["frame_contacts"], ensure_ascii=False)),
        **({"full_positions": np.asarray(tr["full_positions"]), "full_quaternions": np.asarray(tr["full_quaternions"])}
           if "full_positions" in tr else {}))
