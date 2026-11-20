"""Scene-construction gates (B1-B10). They check that a scene is built correctly, which no choice of parameters can fix
later, and need no simulation (except B5/B6/B8/B9, which read the trajectory):

  B1 no object's path is blocked by another object's launch ramp
  B2 no prop face coplanar with the table (coplanar faces render black)
  B3 visible causes: no initial velocity without a ramp, no prop that is never touched (pure decoration)
  B4 first-frame surface gap between dynamic bodies >= 12 mm (clearly separate in the image)
  B6 the main collision really transmits momentum (no grazing)
  B7 no start position embedded in a prop (including the initial pendulum bob position)
  B8 the clip keeps moving: limited still share and still tail
  B9 no object or prop passes through a pendulum rod
  B10 no prop extends beyond the table
"""
from __future__ import annotations

import numpy as np


def b1_no_blocking(tr: dict, props: list) -> tuple[bool, list]:
    """B1 blocked path: before hitting its target, an object may touch no prop other than the one it starts on.

        Props an object stands on in the first 3 frames are its own starting surface; props touched for the first time
        later and before the main collision block the path. This does not depend on naming (several objects can share one
        ramp).
    """
    fc = tr.get("frame_contacts") or []
    names = set(str(x) for x in tr["names"])
    # first pass: which props each object stands on at the start
    start_on = {nm: set() for nm in names}
    for t, d in enumerate(fc[:3]):
        for key in d:
            a, b = key.split("|")
            for x, y in ((a, b), (b, a)):
                if x in names and y.startswith("prop:"):
                    start_on[x].add(y)
    bad = []
    for nm in names:
        own = start_on[nm]
        # Only props that another object starts on can block (the case to catch: B's launch ramp lies across A's path), and
        # only automatically generated launch ramps; shared tracks built by the mechanism (valley slopes, side rails) are meant
        # to be ridden by several objects.
        others = set().union(*[start_on[o] for o in names if o != nm]) if len(names) > 1 else set()
        suspect = {x for x in (others - own) if x.startswith("prop:ramp:")}
        if not suspect:
            continue
        first_scored, hits = None, {}
        for t, d in enumerate(fc):
            for key in d:
                a, b = key.split("|")
                if nm not in (a, b):
                    continue
                other = b if a == nm else a
                if other in names:
                    first_scored = t if first_scored is None else first_scored
                elif other in suspect and t > 2:
                    hits.setdefault(other, t)
        for other, t in hits.items():
            if first_scored is None or t < first_scored:
                bad.append({"body": nm, "blocking_prop": other, "frame": t,
                            "frame_hitting_target": first_scored})
    return (not bad), bad


def b10_props_on_table(w, tol: float = 0.002) -> tuple[bool, list]:
    """B10 no prop may extend beyond the table (horizontal projection more than 2 mm outside).

        Props are static and ignore gravity, so a ramp partly hanging over the edge triggers no physics gate but looks
        unsupported. Footprint: props rotated only about the vertical axis use the rotated rectangle; pitched props (ramps)
        use the unrotated run x width (conservative); cylinders use their radius.
    """
    import math
    hx, hy = w.table_xy[0] / 2, w.table_xy[1] / 2
    cx0, cy0 = (w.table_center or (0.0, 0.0))
    bad = []
    for p in w.props:
        if p.name.startswith(("table", "floor", "_env")):
            continue
        if p.shape == "cylinder":
            ex = ey = float(p.size[0])
        else:
            q = p.quat
            yaw = 2 * math.atan2(q[3], q[0]) if abs(q[1]) < 1e-6 and abs(q[2]) < 1e-6 else 0.0
            sx, sy = float(p.size[0]) / 2, float(p.size[1]) / 2
            ex = abs(math.cos(yaw)) * sx + abs(math.sin(yaw)) * sy
            ey = abs(math.sin(yaw)) * sx + abs(math.cos(yaw)) * sy
        over = max(abs(p.pos[0] - cx0) + ex - hx, abs(p.pos[1] - cy0) + ey - hy)
        if over > tol:
            bad.append({"prop": p.name, "overhang_mm": round(over * 1000, 1)})
    return (not bad), bad


def b2_no_coplanar(w, eps: float = 3e-4) -> tuple[bool, list]:
    """B2 coplanar faces: no horizontal prop face at the table height (difference < 0.3 mm); Blender renders coplanar faces
        as a black rectangle. Rough patches are lifted 0.5 mm instead (a visible thin felt pad).
    """
    top = float(w.table_top_z)
    bad = []
    for p in w.props:
        hh = (p.size[1] if p.shape == "cylinder" else p.size[2]) / 2     # size of cylindrical props is (r, h)
        for face in (p.pos[2] + hh, p.pos[2] - hh):
            if abs(face - top) < eps:
                bad.append({"prop": p.name, "face_height": round(face, 5),
                            "table_top": top, "diff": round(abs(face - top) * 1000, 3)})
    return (not bad), bad


def b3_visible_cause(tr: dict, w) -> tuple[bool, list]:
    """B3 visible causes:
          (1) no object starts with an initial velocity (horizontal > 0.05 m/s) without a launch ramp;
          (2) no prop that is never touched: pure decorations only cause rendering artefacts and carry no information.
    """
    V = np.asarray(tr["lin_vel"], float)
    names = [str(x) for x in tr["names"]]
    fc = tr.get("frame_contacts") or []
    touched = set()
    for d in fc:
        for key in d:
            for x in key.split("|"):
                if x.startswith("prop:"):
                    touched.add(x[len("prop:"):])
    bad = []
    for k, nm in enumerate(names):
        if float(np.linalg.norm(V[0, k, :2])) > 0.05 and f"ramp:{nm}" not in {p.name for p in w.props}:
            bad.append({"issue": "unexplained_initial_speed", "object": nm,
                        "initial_speed": round(float(np.linalg.norm(V[0, k, :2])), 3)})
    # paired rails count as touched when either rail of the pair is touched (balls usually brush one side)
    rail_touched = any(p.name in touched for p in w.props if p.kind == "rail")
    for p in w.props:
        if p.name in touched:
            continue
        if p.kind == "rail" and rail_touched:
            continue
        # Pendulum stands (post + arm) are supports, not decorations: they are never meant to be touched (like table legs).
        if p.kind == "stand":
            continue
        # "terrain" (basins, ridges) is continuous ground: not reaching its far half is itself an outcome ("does not get over
        # the ridge"), so the far slope must be in the picture.
        if p.kind == "terrain":
            continue
        # "post": posts are outcome-deciding obstacles (deflection by a post, passing between two posts); passing cleanly between
        # two posts without touching them is an outcome, not a sign of decoration.
        if p.kind == "post":
            continue
        bad.append({"issue": "never_touched_decoration", "prop": p.name})
    return (not bad), bad


ALL_BUILD_GATES = {"B1_blocking": b1_no_blocking, "B2_coplanar": b2_no_coplanar,
                   "B3_visible_cause": b3_visible_cause}


def run_build_gates(tr: dict, w) -> dict:
    out = {}
    ok1, d1 = b1_no_blocking(tr, w.props)
    ok2, d2 = b2_no_coplanar(w)
    ok3, d3 = b3_visible_cause(tr, w)
    out["B1_blocking"] = {"pass": ok1, "detail": d1}
    out["B2_coplanar"] = {"pass": ok2, "detail": d2}
    out["B3_visible_cause"] = {"pass": ok3, "detail": d3}
    out["all_pass"] = ok1 and ok2 and ok3
    return out


def b4_initial_gap(w, min_gap=0.012):
    """B4: the first-frame surface gap between any two dynamic bodies must be >= 12 mm.

        12 mm is about 18 pixels at this camera distance, enough to see two separate objects; 3 mm (4-5 pixels) still looked
        merged. Interpenetration at the start makes the solver push objects apart, which looks as if they started moving by
        themselves. Mechanisms that need touching objects (ball rows) also keep a small gap; momentum still transfers.
    """
    bad = []
    bs = list(w.bodies)
    worst = None
    for i in range(len(bs)):
        for j in range(i + 1, len(bs)):
            a, b = bs[i], bs[j]
            g = _surface_gap(a, b)
            worst = g if worst is None else min(worst, g)
            if g < min_gap:
                bad.append(f"{a.name}-{b.name} gap {g * 1000:.1f}mm")
    # `min_mm` is the closest first-frame surface gap; the expansion stores it with every configuration as a distance label.
    return {"ok": not bad, "failed": bad,
            "min_mm": (round(worst * 1000, 2) if worst is not None else None)}


def _surface_gap(a, b):
    """Surface gap of two bodies along the line between their centres, from world AABBs (bodies are spheres or boxes
        rotated about the vertical / pitch axis; AABBs are tight enough and conservative).
    """
    import math
    (a0, a1), (b0, b1) = _aabb(a), _aabb(b)
    return max(max(b0[k] - a1[k], a0[k] - b1[k]) for k in range(3))


def _aabb(b):
    import math
    import numpy as np
    p = np.asarray(b.pos, float)
    if b.shape == "sphere":
        r = b.size[0]
        return p - r, p + r
    if b.shape == "cylinder":
        r, h = b.size[0], b.size[1]
        half = np.array([r, r, h / 2.0])
    else:
        half = np.asarray(b.size, float) / 2.0
    w_, x_, y_, z_ = b.quat
    R = np.array([
        [1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ - w_ * z_), 2 * (x_ * z_ + w_ * y_)],
        [2 * (x_ * y_ + w_ * z_), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ - w_ * x_)],
        [2 * (x_ * z_ - w_ * y_), 2 * (y_ * z_ + w_ * x_), 1 - 2 * (x_ * x_ + y_ * y_)]])
    ext = np.abs(R) @ half
    return p - ext, p + ext


def b6_solid_hit(tr: dict, min_ratio: float = 0.35) -> dict:
    """B6 real collision: the main collision must transmit momentum (no grazing).

        Dimensionless criterion independent of size and mass:

            r = max over both bodies (|dv|) / v_approach

        with v_approach the approach speed along the line of centres before the contact. In a head-on collision the
        lighter body gets |dv| ~ (1+e) (mu/m) v_approach, of the order of v_approach; a graze gives ~0.

        Returns {"ok","ratio","pair","frame","n_frames"}; ok=False if there is no object-object contact at all.
    """
    V = np.asarray(tr["lin_vel"], float)
    P = np.asarray(tr["positions"], float)
    names = [str(x) for x in tr["names"]]
    dyn = {x for x in names if not x.startswith(("prop", "table", "floor", "pendulum_frame", "_env"))}
    fc = tr.get("frame_contacts") or []
    # collected per pair and per contact segment (chain mechanisms push slowly over many frames; measuring only around
    # the first contact would mistake a steady push for a graze)
    ep = {}
    for i, fr in enumerate(fc):
        for k in fr:
            pr = tuple(sorted(k.split("|")))
            if not all(y in dyn for y in pr):
                continue
            runs = ep.setdefault(pr, [])
            if runs and i - runs[-1][1] <= 2:
                runs[-1][1] = i
            else:
                runs.append([i, i])
    n_touch = sum(f1 - f0 + 1 for runs in ep.values() for (f0, f1) in runs)
    if not ep:
        return {"ok": False, "ratio": 0.0, "pair": None, "frame": None,
                "n_frames": 0, "why": "no object-object contact at all"}
    best = None
    for pr, runs in ep.items():
        a, b = pr
        ia, ib = names.index(a), names.index(b)
        for (f0, f1) in runs:
            pre = max(0, f0 - 2)
            post = min(len(V) - 1, f1 + 2)
            u = P[f0, ib, :2] - P[f0, ia, :2]
            nu = float(np.linalg.norm(u))
            if nu < 1e-9:
                continue
            u = u / nu
            v_app = float(np.dot(V[pre, ia, :2] - V[pre, ib, :2], u))
            if v_app <= 1e-4:
                continue
            dva = float(np.linalg.norm(V[post, ia, :2] - V[pre, ia, :2]))
            dvb = float(np.linalg.norm(V[post, ib, :2] - V[pre, ib, :2]))
            r = max(dva, dvb) / v_app
            if best is None or r > best[0]:
                best = (r, pr, f0, f1 - f0 + 1)
    if best is None:
        # approach speed ~ 0: side-by-side contact after catching up (e.g. `caught_early`), not a graze; such contacts are
        # gentle by design.
        return {"ok": True, "ratio": None, "pair": None, "frame": None,
                "n_frames": int(n_touch), "why": "side-by-side contact (no relative approach before it); the solid-hit criterion does not apply"}
    r, pr, f0, nfr = best
    return {"ok": bool(r >= min_ratio), "ratio": round(r, 3), "pair": list(pr),
            "frame": int(f0), "n_frames": int(nfr),
            "why": "" if r >= min_ratio else f"the strongest contact transmitted only {r*100:.0f}% of the approach speed (required >= {min_ratio*100:.0f}%)"}


def b7_no_embedded_start(w, margin: float = 0.004) -> tuple[bool, list]:
    """B7 no start position inside a prop (including the pendulum bob position at t=0).

        A bob whose start point lies inside the incoming object's ramp cannot swing and is pushed up along the ramp.
        Criterion: the centre of an object lies inside the solid of a prop (with `margin` on all sides); the centre is used
        so that objects resting on a ramp or platform are not flagged.
    """
    import math as _m
    bad = []
    starts = []
    for b in w.bodies:
        starts.append((b.name, float(b.pos[0]), float(b.pos[1]), float(b.pos[2])))
    for pd in getattr(w, "pendulums", []):
        th = _m.radians(float(pd.theta0_deg))
        starts.append((pd.name,
                       float(pd.pivot[0]) - float(pd.length) * _m.sin(th),
                       float(pd.pivot[1]),
                       float(w.table_top_z) + float(pd.pivot_h)
                       - float(pd.length) * _m.cos(th)))
    for nm, x, y, z in starts:
        for p in w.props:
            if p.name.startswith("pendulum_frame"):
                continue
            if (abs(x - p.pos[0]) < p.size[0] / 2 - margin
                    and abs(y - p.pos[1]) < p.size[1] / 2 - margin
                    and abs(z - p.pos[2]) < p.size[2] / 2 - margin):
                bad.append({"body": nm, "prop": p.name,
                            "body_center": [round(x, 4), round(y, 4), round(z, 4)]})
                break
    return (not bad), bad


def b8_motion_fills(tr: dict, *, min_share: float = 0.70,
                    max_still_s: float = 0.5, trim_tail_s: float | None = None,
                    min_visible_s: float = 0.0, min_len_s: float = 1.2) -> dict:
    """B8 something keeps moving in the clip: not too many still frames and no long still tail.

        Measured in pixels, not metres: at the most conservative framing 1 m = 660 px, so "more than 1 pixel per frame"
        = more than 1.5 mm per frame in the world.

        Returns {"ok", "share" (fraction of frames with motion), "tail_s" (still seconds at the end)}.
    """
    P = np.asarray(tr["positions"], float)
    names = [str(x) for x in tr["names"]]
    fps = int(tr.get("fps", 24)) or 24
    dyn = [i for i, x in enumerate(names)
           if not x.startswith(("prop", "table", "floor", "pendulum_frame", "_env"))]
    if not dyn or len(P) < 4:
        return {"ok": False, "share": 0.0, "tail_s": 0.0, "why": "no dynamic bodies"}
    step = np.linalg.norm(np.diff(P[:, dyn], axis=0), axis=-1).max(axis=1)
    moving = step * 660.0 > 1.0          # 660 px/m measured at the most conservative framing
    visible_s = float(moving.sum()) / float(fps)
    # `trim_tail_s`: the share is computed on the clip after the tail cut (last visible motion + 0.3 s), i.e. on the
    # delivered clip, not on the full 7 s simulation.
    if trim_tail_s is not None and moving.any():
        last = int(np.nonzero(moving)[0][-1]) + 1
        cut = max(last + int(round(trim_tail_s * fps)), int(round(min_len_s * fps)))
        moving = moving[:min(cut, len(moving))]
    share = float(moving.mean())
    tail = 0
    for v in moving[::-1]:
        if v:
            break
        tail += 1
    tail_s = tail / float(fps)
    ok = bool(share >= min_share and tail_s <= max_still_s and visible_s >= min_visible_s)
    why = ""
    if not ok:
        why = (f"frames with motion only {share*100:.0f}% (required >= {min_share*100:.0f}%)"
               if share < min_share else
               (f"still tail {tail_s:.2f}s (required <= {max_still_s:.2f}s)" if tail_s > max_still_s else
                f"visible motion only {visible_s:.2f}s (required >= {min_visible_s:.2f}s)"))
    return {"ok": ok, "share": round(share, 3), "tail_s": round(tail_s, 2), "visible_s": round(visible_s, 2), "why": why}


def b9_rod_clearance(tr: dict, w, *, rod_r: float = 0.0028, margin: float = 0.002) -> tuple[bool, list]:
    """B9 nothing passes through a pendulum rod: the rod is visible but does not collide in the engine (MJCF contype=0), so
        an overlap shows an object passing through the rod without any physics gate noticing.

        Per frame, the rod is the segment pivot -> bob centre:
          * other dynamic bodies: centre-to-segment distance >= inscribed radius + rod radius + margin;
          * static props (except the pendulum's own stand): distance from the segment to the prop's oriented box
            >= rod radius + margin, computed in the prop's own frame (not with the world AABB, which is too large for
            tilted ramps). The segment starts 25 mm below the pivot, because the pivot end is embedded in the arm by design
            (two pendulums can hang from one beam).
    """
    pends = list(getattr(w, "pendulums", []) or [])
    if not pends:
        return True, []
    P = np.asarray(tr["positions"], float)
    names = [str(x) for x in tr["names"]]
    inr = {}
    for b in w.bodies:
        if b.shape == "sphere":
            inr[b.name] = float(b.size[0])
        elif b.shape == "cylinder":
            inr[b.name] = float(min(b.size[0], b.size[1] / 2))
        else:
            inr[b.name] = float(min(b.size) / 2)

    def seg_point_dist(a, b, q):
        ab = b - a; t = np.clip(((q - a) * ab).sum(-1) / max(float((ab * ab).sum()), 1e-12), 0.0, 1.0)
        return np.linalg.norm(q - (a + t[..., None] * ab), axis=-1)

    def seg_obb_dist(a, b, pos, quat, half, n=24):
        """Minimum distance from segment a->b to an oriented box (centre pos, quaternion quat, body half extents half): sample
        points are transformed into the box frame.
        """
        ts = np.linspace(0.0, 1.0, n)[:, None]
        pts = a[None] + ts * (b - a)[None] - np.asarray(pos, float)[None]
        qw, qx, qy, qz = [float(v) for v in quat]
        R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                      [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                      [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
        loc = pts @ R                                          # R^T p for every point
        d = np.maximum(np.abs(loc) - np.asarray(half, float)[None], 0.0)
        return float(np.linalg.norm(d, axis=1).min())

    bad = []
    for pd in pends:
        if pd.name not in names:
            continue
        kb = names.index(pd.name)
        piv = np.array([pd.pivot[0], pd.pivot[1], w.table_top_z + pd.pivot_h], float)
        for nm, r in inr.items():
            if nm not in names:
                continue
            k = names.index(nm)
            worst, fr = 1e9, -1
            for f in range(len(P)):
                d = float(seg_point_dist(piv, P[f, kb], P[f, k][None])[0]) - (r + rod_r + margin)
                if d < worst:
                    worst, fr = d, f
            if worst < 0:
                bad.append({"pendulums": pd.name, "penetrating_body": nm, "frame": fr, "overlap_mm": round(-worst * 1000, 1)})
        from .world import World
        for pr in w.props:
            if pr.name.startswith("pendulum_frame") and pr.name.endswith(f":{pd.name}"):
                continue
            half = World._half_extents(pr.shape, pr.size)     # body-frame half extents, not rotated
            worst, fr = 1e9, -1
            for f in range(0, len(P), 2):
                seg = P[f, kb] - piv
                L = float(np.linalg.norm(seg))
                a = piv + seg * (min(0.025, L * 0.5) / max(L, 1e-9))   # starting 25 mm below the pivot
                d = seg_obb_dist(a, P[f, kb], pr.pos, pr.quat, half) - (rod_r + margin)
                if d < worst:
                    worst, fr = d, f
            if worst < 0:
                bad.append({"pendulums": pd.name, "prop_swept_by_rod": pr.name, "frame": fr, "overlap_mm": round(-worst * 1000, 1)})
    return (not bad), bad


def World_half(pr) -> tuple:
    """World AABB half extents of a static prop (rotated props use the rotated envelope; conservative)."""
    from .world import World
    h = World._half_extents(pr.shape, pr.size)
    return World._rotated_half(h, pr.quat)
