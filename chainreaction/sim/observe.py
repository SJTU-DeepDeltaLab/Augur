"""Observation layer: measurements extracted from a trajectory, plus the per-clip gates.

## Measurements

    contact_pairs / contact_start_time / contact_end_time, event_sequence / arrival_order,
    sliding_or_rolling_state / support_state, final_direction / outcome

## Gates (all automatic)

    G1 no bounce off a background wall (side walls only)
    G2 no take-off after landing
    G3 a heavy object must not be knocked away by a light one (no energy created in a contact)
    G4 no unexplained lane change
    G5 a struck object must move
    G6 main event within 0.8-3.2 s
    G7 no explosion / interpenetration
    G8 scored objects stay on the table

Every gate was calibrated for false rejections on real data before use.

The dictionary keys of the gate results keep their original (escaped) identifiers; their meaning is given here.
"""

from __future__ import annotations

import math

import numpy as np


# ------------------------------------------------------- contacts and events
def contact_events(tr: dict, *, min_frames: int = 1, exclude_env: bool = True):
    """Contact segments between pairs, read from the `frame_contacts` recorded by the engine at every simulation step
        (contacts inferred from 24 fps positions miss fast collisions).
    """
    fc = tr.get("frame_contacts")
    if fc is None:
        raise ValueError("trajectory has no frame_contacts: it was produced by an old rollout, re-run it")
    fps = float(tr["fps"])
    scored = set(tr["names"])
    seq = []
    for t, d in enumerate(fc):
        for key, pen in d.items():
            a, b = key.split("|")
            if exclude_env and ("_env" in (a, b)):
                continue
            if a not in scored or b not in scored:
                continue
            seq.append((t, (a, b), pen))
    out, i = [], 0
    bykey = {}
    for t, pair, pen in seq:
        bykey.setdefault(pair, []).append((t, pen))
    for pair, ts in bykey.items():
        ts.sort()
        run = [ts[0]]
        for t, pen in ts[1:]:
            if t - run[-1][0] <= 1:
                run.append((t, pen))
            else:
                if len(run) >= min_frames:
                    out.append({"pair": list(pair), "t0": round(run[0][0] / fps, 4),
                                "t1": round(run[-1][0] / fps, 4),
                                "frames": [run[0][0], run[-1][0]],
                                "max_penetration_mm": round(max(x[1] for x in run) * 1000, 3)})
                run = [(t, pen)]
        if len(run) >= min_frames:
            out.append({"pair": list(pair), "t0": round(run[0][0] / fps, 4),
                        "t1": round(run[-1][0] / fps, 4),
                        "frames": [run[0][0], run[-1][0]],
                        "max_penetration_mm": round(max(x[1] for x in run) * 1000, 3)})
    out.sort(key=lambda e: e["t0"])
    return out


def wall_events(tr: dict, props: list, *, touch_mm: float = 6.0):
    """Events of objects hitting a static wall; props carry kind/side."""
    P = np.asarray(tr["positions"], float)
    names = list(tr["names"])
    cs = np.asarray(tr["char_size"], float)
    fps = float(tr["fps"])
    out = []
    for p in props:
        if p.kind != "wall":
            continue
        ax = 0 if p.side[-1] == "x" else 1
        face = p.pos[ax] - math.copysign(p.size[ax] / 2, 1.0 if p.side[0] == "+" else -1.0)
        for k, nm in enumerate(names):
            dist = np.abs(P[:, k, ax] - face) - cs[k] / 2
            hit = np.nonzero(dist <= touch_mm / 1000.0)[0]
            if hit.size:
                out.append({"body": nm, "wall": p.name, "side": p.side,
                            "t": round(float(hit[0]) / fps, 4)})
    return out


def motion_states(tr: dict):
    """Per object and frame: rolling or sliding (tangential velocity of the contact point).

        u_t < eps counts as no slip. Contact-point velocity of a ball = v + omega x (-R z).
    """
    V = np.asarray(tr["lin_vel"], float)
    W = np.asarray(tr["ang_vel"], float)
    cs = np.asarray(tr["char_size"], float)
    T, n, _ = V.shape
    st = np.empty((T, n), dtype=object)
    for k in range(n):
        R = cs[k] / 2
        # contact point straight below: r = (0,0,-R); u = v + omega x r
        cross = np.stack([W[:, k, 1] * (-R) * -1, W[:, k, 0] * (-R), np.zeros(T)], axis=1)
        u = V[:, k, :2] + np.stack([-W[:, k, 1] * R, W[:, k, 0] * R], axis=1)
        sp = np.linalg.norm(V[:, k, :2], axis=1)
        ut = np.linalg.norm(u, axis=1)
        for t in range(T):
            if sp[t] < 0.01 and abs(W[t, k]).max() < 0.5:
                st[t, k] = "rest"
            elif ut[t] < 0.02:
                st[t, k] = "roll"
            else:
                st[t, k] = "slide"
    return st


# ------------------------------------------------------- gates
def _airborne(tr: dict, k: int):
    """Whether object k has left its support in each frame (z clearly above its rest height)."""
    P = np.asarray(tr["positions"], float)
    cs = np.asarray(tr["char_size"], float)
    z_rest = float(tr["table_top_z"]) + cs[k] / 2
    return P[:, k, 2] - z_rest


def _pend_set(tr: dict) -> set:
    """Which bodies are pendulum bobs: they always hang in the air and reverse every half period, so G2/G4 skip them."""
    return {str(x) for x in (tr.get("pendulums") or [])}


def gate_no_reflight(tr: dict, *, tol_D: float = 0.03, contact_slack: float = 0.004):
    """G2 no take-off after landing: z_max_after - z_contact > 0.03 D fails.

        Tipping over an edge is not a take-off: the centre of a box rises when it rotates about its lower edge, but one edge
        stays on the table. Only frames without any contact with the environment (table, floor or props) count.
    """
    P = np.asarray(tr["positions"], float)
    cs = np.asarray(tr["char_size"], float)
    fc = tr.get("frame_contacts") or []
    names = list(tr["names"])
    pend = _pend_set(tr)
    bad = []
    for k, nm in enumerate(names):
        if nm in pend:          # a hanging pendulum bob is in its normal state, not airborne after landing
            continue
        dz = _airborne(tr, k)
        on = np.nonzero(dz <= 0.002)[0]
        if on.size == 0:
            continue
        i0 = int(on[0])
        # does the object touch the environment (table / floor / props) in this frame; both the "_env" and the prop-name
        # prefixes count (props are named separately since G4 needs them)
        #
        def touching_env(t):
            if t >= len(fc):
                return True
            for key in fc[t]:
                parts = key.split("|")
                if nm not in parts:
                    continue
                if any(x == "_env" or x.startswith("prop:") for x in parts):
                    return True
            return False
        worst = 0.0
        worst_t = None
        for t in range(i0, len(dz)):
            if dz[t] > tol_D * cs[k] and not touching_env(t):
                if dz[t] > worst:
                    worst, worst_t = float(dz[t]), t
        if worst_t is not None:
            bad.append({"body": nm, "frame": worst_t,
                        "rise_mm": round(worst * 1000, 2),
                        "limit_mm": round(tol_D * cs[k] * 1000, 2),
                        "note": "no contact with the environment in this frame: really airborne, not tipping over an edge"})
    return (not bad), bad


def gate_no_background_wall(tr: dict, props: list):
    """G1 only side walls may be hit.

        "Side" = wall normal perpendicular to the main motion axis (from the second moments of the displacements); a hit on
        a background wall (normal parallel to the motion, in front of or behind it) fails.
    """
    P = np.asarray(tr["positions"], float)
    D = P[-1, :, :2] - P[0, :, :2]
    step = np.abs(np.diff(P[:, :, :2], axis=0)).sum(0)
    Vm = np.vstack([D, step])
    Vm = Vm[np.linalg.norm(Vm, axis=1) > 0.004]
    if len(Vm) == 0:
        return True, []
    wv, vec = np.linalg.eigh(Vm.T @ Vm)
    axis = vec[:, -1] / (np.linalg.norm(vec[:, -1]) + 1e-12)
    bad = []
    for e in wall_events(tr, props):
        n = np.array([1.0, 0.0]) if e["side"][-1] == "x" else np.array([0.0, 1.0])
        # angle between the wall normal and the main motion axis: close to 0 = background wall facing the motion
        cosang = abs(float(n @ axis))
        if cosang > 0.75:
            bad.append({**e, "cos_to_motion_axis": round(cosang, 3)})
    return (not bad), bad


def gate_energy_not_created(tr: dict, *, tol: float = 1.06,
                            settle_frames: int = 6, ke_floor: float = 3e-3):
    """G3 the system energy must not increase across a contact.

        Being "knocked away" physically means the collision created energy (at dt = 1/800 one collision amplified the
        kinetic energy 18.96 times). Two kinds of contact are not collisions and are excluded:
          * settling at the start (sub-millimetre initial overlaps pushed apart in the first frames): the first
            settle_frames = 6 frames (0.25 s) are skipped;
          * resting contacts between nearly still objects: contacts with energy before below ke_floor = 3e-3 J are skipped
            (about 3% of a typical scene: a 0.9 kg ball at 0.5 m/s carries 0.11 J).
    """
    V = np.asarray(tr["lin_vel"], float)
    W = np.asarray(tr["ang_vel"], float)
    P = np.asarray(tr["positions"], float)
    cs = np.asarray(tr["char_size"], float)
    m = np.asarray(tr["mass"], float)
    I = 0.4 * m * (cs / 2) ** 2

    def ke(t):
        """Uses the total mechanical energy (kinetic + gravitational potential), not only the kinetic energy: an object coming
                down between two samples (a pendulum, a ball on a ramp) gains kinetic energy legitimately. With m g z included
                the work of gravity cancels and the gate only checks whether the collision injected energy.
        """
        return float((0.5 * m * (V[t] ** 2).sum(axis=1)
                      + 0.5 * I * (W[t] ** 2).sum(axis=1)
                      + m * 9.81 * P[t][:, 2]).sum())

    bad = []
    for ev in contact_events(tr):
        i0, i1 = ev["frames"]
        if i0 <= settle_frames:
            continue
        i = max(0, i0 - 1)
        j = min(len(V) - 1, i1 + 1)
        e0, e1 = ke(i), ke(j)
        # potential energy relative to the table height so that the baseline does not flatten the ratio
        base = float((np.asarray(tr["mass"], float) * 9.81
                      * float(tr["table_top_z"])).sum())
        e0, e1 = e0 - base, e1 - base
        if e0 < ke_floor:
            continue
        if e1 > e0 * tol:
            bad.append({"pair": ev["pair"], "t": ev["t0"],
                        "ke_before": round(e0, 5), "ke_after": round(e1, 5),
                        "ratio": round(e1 / e0, 3)})
    return (not bad), bad


def gate_no_ghost_turn(tr: dict, *, deg: float = 12.0, props=None,
                       settle_frames: int = 6, cum_deg: float = 12.0,
                       cum_from: int = 1, min_run: int = 5):
    """G4 no unexplained lane change: during contact-free periods the horizontal velocity direction must not turn noticeably.

        Two criteria: a sudden per-frame turn, and the accumulated turn over one contact-free stretch (a slow curve of 3 deg
        per frame over 20 frames is also visible). The accumulated criterion starts at frame `cum_from` (default 1): the
        opening frames are visible in the video, so they are not exempt.

        The per-frame criterion skips the first settle_frames frames, where the solver resolves initial overlaps at very low
        speed. Launching objects from ramps (rolling without slipping) instead of giving them velocities keeps this clean.
    """
    V = np.asarray(tr["lin_vel"], float)
    fps = float(tr["fps"])
    names = list(tr["names"])
    busy = np.zeros((V.shape[0], V.shape[1]), dtype=bool)
    for ev in contact_events(tr):
        i0, i1 = ev["frames"]
        for nm in ev["pair"]:
            busy[max(0, i0 - 2):i1 + 3, names.index(nm)] = True
    for e in wall_events(tr, props or []):
        k = names.index(e["body"])
        f = int(round(e["t"] * fps))
        busy[max(0, f - 3):f + 4, k] = True
    # contacts with static props count as contacts: rolling off a ramp, over a rough patch or against a step legitimately
    # changes direction (props have their own names; the table stays "_env", which would otherwise always count).
    fc = tr.get("frame_contacts") or []
    idx = {nm: i for i, nm in enumerate(names)}
    for t, d in enumerate(fc):
        if t >= busy.shape[0]:
            break
        for key in d:
            a, b = key.split("|")
            for x, y in ((a, b), (b, a)):
                if x in idx and y.startswith("prop:"):
                    busy[max(0, t - 2):t + 3, idx[x]] = True
    # Landing also counts as a contact: an object falling onto the table with spin converts rotation into translation and
    # changes direction. The criterion is narrow (previous frame without table contact and vertical speed > 0.2 m/s), so
    # planar mechanisms are unaffected.
    env_touch = np.zeros((V.shape[0], V.shape[1]), dtype=bool)
    for t, d in enumerate(fc):
        if t >= env_touch.shape[0]:
            break
        for key in d:
            a, b = key.split("|")
            for x, y in ((a, b), (b, a)):
                if x in idx and y == "_env":
                    env_touch[t, idx[x]] = True
    for k in range(V.shape[1]):
        for t in range(1, V.shape[0]):
            if env_touch[t, k] and not env_touch[t - 1, k] and abs(float(V[t - 1, k, 2])) > 0.2:
                busy[max(0, t - 2):t + 4, k] = True
    bad = []
    pend = _pend_set(tr)
    for k, nm in enumerate(names):
        if nm in pend:          # pendulum bobs reverse every half period because of the rod constraint, not without cause
            continue
        v = V[:, k, :2]
        sp = np.linalg.norm(v, axis=1)
        move = sp > 0.05
        ang = np.arctan2(v[:, 1], v[:, 0])
        # (1) sudden per-frame turn
        for t in range(max(1, settle_frames), len(ang)):
            if not (move[t] and move[t - 1]) or busy[t, k] or busy[t - 1, k]:
                continue
            d = abs((ang[t] - ang[t - 1] + math.pi) % (2 * math.pi) - math.pi)
            if math.degrees(d) > deg:
                bad.append({"body": nm, "frame": t, "kind": "per_frame_kink",
                            "turn_deg": round(math.degrees(d), 1),
                            "speed": round(float(sp[t]), 3)})
                break
        # (2) accumulated curve over one contact-free stretch (opening frames not exempt)
        t = max(1, cum_from)
        while t < len(ang):
            if busy[t, k] or not move[t]:
                t += 1
                continue
            t0, cum = t, 0.0
            while t < len(ang) and not busy[t, k] and move[t]:
                if t > t0:
                    cum += (ang[t] - ang[t - 1] + math.pi) % (2 * math.pi) - math.pi
                t += 1
            if t - t0 >= min_run and abs(math.degrees(cum)) > cum_deg:
                bad.append({"body": nm, "frame": t0, "kind": "cumulative_arc",
                            "turn_deg": round(abs(math.degrees(cum)), 1),
                            "frames": [t0, t - 1],
                            "speed": round(float(sp[t0:t].mean()), 3)})
                break
    return (not bad), bad


def gate_struck_moves(tr: dict, *, min_mm: float = 8.0, min_v: float = 0.06,
                      settle_frames: int = 3):
    """G5 a struck object must move.

        Only contacts that are real impacts count: contacts where both objects are nearly still (< min_v) are resting
        contacts, and contacts in the first settle_frames frames are initial placement. Motion is measured after the
        contact, and at least one object of the pair must move.
    """
    P = np.asarray(tr["positions"], float)
    V = np.asarray(tr["lin_vel"], float)
    names = list(tr["names"])
    # Aggregated per contact pair: the question is whether the pair ever transmitted motion. A later contact in which both
    # come to rest together (e.g. a pendulum swinging back into a slider) is not a failure; the pair passes if any contact
    # transmitted >= min_mm, and fails only if none did.
    #
    #
    by_pair: dict = {}
    for ev in contact_events(tr):
        i0 = ev["frames"][0]
        if i0 <= settle_frames or i0 >= len(P) - 3:
            continue
        ks = [names.index(nm) for nm in ev["pair"]]
        v_in = max(float(np.linalg.norm(V[max(0, i0 - 1), k, :2])) for k in ks)
        if v_in < min_v:
            continue                      # resting contact, not an impact
        moved = []
        for k, nm in zip(ks, ev["pair"]):
            after = P[i0:, k, :2]
            d = float(np.linalg.norm(after - after[0], axis=1).max()) * 1000
            moved.append((nm, d))
        key = tuple(sorted(ev["pair"]))
        rec = {"pair": ev["pair"], "t": ev["t0"], "v_in": round(v_in, 3),
               "disp_mm": {nm: round(d, 2) for nm, d in moved},
               "ok": any(d >= min_mm for _, d in moved)}
        prev = by_pair.get(key)
        if prev is None or (rec["ok"] and not prev["ok"]):
            by_pair[key] = rec
        elif prev["ok"]:
            continue
    bad = [r for r in by_pair.values() if not r["ok"]]
    for r in bad:
        r.pop("ok", None)
    return (not bad), bad


def primary_events(tr: dict, *, settle_frames: int = 6, min_v: float = 0.05, impact_v: float = 0.30):
    """Main-event candidates: a newly appearing contact pair, or a change of contact state on a persisting contact.

        For contacts that exist from the start (e.g. A resting on a moving support B), the event is the moment the relative
        velocity of the pair changes between clearly moving and nearly synchronous (or back). settle_frames = 6 (as in G3)
        so that contacts re-registered after the initial settling are not read as new pairs.
    """
    ev = contact_events(tr)
    V = np.asarray(tr["lin_vel"], float)
    names = list(tr["names"])
    fps = float(tr["fps"])
    out = []
    for e in ev:
        i0, i1 = e["frames"]
        if i0 > settle_frames:
            out.append(e)                     # newly appearing contact pairs
            continue
        a, b = [names.index(n) for n in e["pair"]]
        # A pair appearing inside the settling window counts as a real impact if the two objects approached each other with
        # a clear relative speed (> 0.3 m/s) in the frame before: falling objects (drops of 2-20 cm) hit within the first
        # 0.06-0.2 s. Settling re-registrations are below 0.05 m/s; no contact of the older mechanisms meets this condition.
        if i0 >= 1 and float(np.linalg.norm(V[i0 - 1, a] - V[i0 - 1, b])) >= impact_v:
            out.append(e)
            continue
        rel = np.linalg.norm(V[i0:i1 + 1, a, :2] - V[i0:i1 + 1, b, :2], axis=1)
        if rel.size < 4:
            continue
        state = rel > min_v
        # A state change must persist, not be a start-up jitter: (1) after the first `hold` frames and (2) the new state lasts
        # at least `hold` frames.
        hold = 4
        flips = []
        for f in np.nonzero(np.diff(state.astype(int)) != 0)[0]:
            f = int(f)
            if f <= max(settle_frames, hold):
                continue
            nxt = state[f + 1:f + 1 + hold]
            if nxt.size >= hold and bool(nxt.all()) == bool(state[f + 1]):
                flips.append(f)
        if flips:
            f = i0 + flips[0] + 1
            out.append({**e, "t0": round(f / fps, 4), "frames": [f, i1],
                        "kind": "contact_state_change",
                        "rel_v_before": round(float(rel[max(0, flips[0] - 1)]), 4),
                        "rel_v_after": round(float(rel[min(len(rel) - 1,
                                                           flips[0] + 2)]), 4)})
    out.sort(key=lambda e: e["t0"])
    return out


def gate_main_event_window(tr: dict, *, lo: float = 0.8, hi: float = 3.2,
                           second_hi: float = 4.5, min_moved: int = 1,
                           min_disp_mm: float = 40.0):
    """G6 main event within 0.8-3.2 s, secondary events <= 4.5 s.

        Main event = first newly appearing contact (see primary_events). No contact at all is not necessarily empty data:
        purely timing-based mechanisms legitimately end in a clear miss. So:
          * with a new contact, it must fall within 0.8-3.2 s;
          * without contact, at least min_moved objects must have moved (displacement >= min_disp_mm); a clean miss moves
            only one object, so min_moved = 1.
    """
    ev = primary_events(tr)
    P = np.asarray(tr["positions"], float)
    disp = np.linalg.norm(P[-1, :, :2] - P[0, :, :2], axis=1) * 1000
    n_moved = int((disp >= min_disp_mm).sum())
    if not ev:
        if n_moved >= min_moved:
            return True, []
        return False, [{"reason": f"no contact at all and only {n_moved} objects moved (displacement >= {min_disp_mm}mm): empty data, not a legitimate miss"}]
    t0 = ev[0]["t0"]
    bad = []
    if not (lo <= t0 <= hi):
        bad.append({"reason": f"main event at {t0:.2f}s, required {lo}-{hi}s",
                    "pair": ev[0]["pair"]})
    # Only the first occurrence of each contact pair counts; repeated contacts of the same pair are aftershocks (bounded
    # back-and-forth worlds such as swinging pendulums or balls in a valley still touch lightly at the end). Truncating such
    # trajectories at 4.5 s gave the same outcome label in all checked cases.
    #
    seen, first_new = set(), []
    for e in ev:
        key = tuple(sorted(e["pair"]))
        if key not in seen:
            seen.add(key)
            first_new.append(e)
    if len(first_new) > 1 and first_new[-1]["t0"] > second_hi:
        bad.append({"reason": f"last new event at {first_new[-1]['t0']:.2f}s, required <= {second_hi}s",
                    "pair": first_new[-1]["pair"]})
    return (not bad), bad


def gate_sane(tr: dict, *, max_speed: float = 6.0):
    """G7 no explosion / interpenetration: speed limit and nothing below the floor."""
    V = np.asarray(tr["lin_vel"], float)
    P = np.asarray(tr["positions"], float)
    bad = []
    sp = np.linalg.norm(V, axis=2)
    if sp.max() > max_speed:
        k = int(np.unravel_index(np.argmax(sp), sp.shape)[1])
        bad.append({"reason": f"{tr['names'][k]} reaches {sp.max():.2f} m/s, above {max_speed}"})
    if P[:, :, 2].min() < -0.05:
        bad.append({"reason": "an object fell below the floor (interpenetration)"})
    return (not bad), bad


def gate_stay_on_table(tr: dict, *, margin_mm: float = 0.0,
                       grace_frames: int = 0):
    """G8 scored objects must not leave the table.

        G7 does not catch this (the floor is at z ~ 0, so a ball that flew off the table and lies on the floor passes), and
        the framing is computed from the initial positions, so an object leaving the table leaves the picture. None of the
        mechanisms is meant to move objects off the table, so the gate is strict.
    """
    P = np.asarray(tr["positions"], float)
    names = list(tr["names"])
    half = np.asarray(tr["table_xy"], float) / 2.0 + margin_mm / 1000.0
    ctr = np.asarray(tr["table_center"], float)
    fps = float(tr["fps"])
    # Judged on the whole object, not its centre (objects hanging half over the edge look as if they are about to fall).
    # Per-frame horizontal half extent = |R(q)| times the body half extents (exact for boxes, slightly conservative for
    # cylinders); spheres use r.
    Q = np.asarray(tr["quaternions"], float)
    hl = np.asarray(tr["half_local"], float)
    qw, qx, qy, qz = Q[..., 0], Q[..., 1], Q[..., 2], Q[..., 3]
    Rx = np.stack([1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)], axis=-1)
    Ry = np.stack([2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)], axis=-1)
    ext = np.stack([(np.abs(Rx) * hl[None]).sum(-1), (np.abs(Ry) * hl[None]).sum(-1)], axis=-1)   # (T, N, 2)
    sph = np.asarray([s == "sphere" for s in tr["shapes"]], bool)
    ext[:, sph, :] = hl[sph, 0][None, :, None]
    off = (np.abs(P[:, :, :2] - ctr) + ext > half).any(axis=2)
    bad = []
    for i, nm in enumerate(names):
        k = np.nonzero(off[:, i])[0]
        if k.size > grace_frames:
            bad.append({"body": nm, "t_out": round(float(k[0] / fps), 3),
                        "frames_off": int(k.size),
                        "reason": f"{nm} leaves the table at {k[0]/fps:.2f}s, {k.size}/{P.shape[0]} frames off the table"})
    return (not bad), bad


# Every gate has the signature fn(tr, props, **kw): run_gates passes per-mechanism thresholds through **kw.
ALL_GATES = {
    "G1_wall_bounce": lambda tr, props, **kw: gate_no_background_wall(tr, props, **kw),
    "G2_relaunch_after_landing": lambda tr, props, **kw: gate_no_reflight(tr, **kw),
    "G3_energy_gain": lambda tr, props, **kw: gate_energy_not_created(tr, **kw),
    "G4_unexplained_turn": lambda tr, props, **kw: gate_no_ghost_turn(tr, props=props, **kw),
    "G5_no_transfer": lambda tr, props, **kw: gate_struck_moves(tr, **kw),
    "G6_main_event_window": lambda tr, props, **kw: gate_main_event_window(tr, **kw),
    "G7_explosion": lambda tr, props, **kw: gate_sane(tr, **kw),
    "G8_off_table": lambda tr, props, **kw: gate_stay_on_table(tr, **kw),
}


def run_gates(tr: dict, props: list, waive: dict | None = None,
              kwargs: dict | None = None) -> dict:
    """Run all gates. `waive` = {gate name: reason}: explicit waivers, recorded with their reasons in the result.

        Waivers are for mechanisms that test exactly what a gate assumes should not happen (a thin disc rolling on its
        edge must curve, which G4 would flag); loosening the gate would let real defects through.
    """
    waive = waive or {}
    kwargs = kwargs or {}
    out = {}
    for name, fn in ALL_GATES.items():
        if name in waive:
            out[name] = {"pass": True, "detail": [], "waived": str(waive[name])}
            continue
        try:
            # `kwargs[gate name]` changes thresholds per mechanism (the gate still runs); better than a waiver, which would also
            # drop the other bound.
            ok, detail = fn(tr, props, **kwargs.get(name, {}))
        except Exception as e:  # noqa: BLE001
            ok, detail = False, [{"reason": f"{type(e).__name__}: {e}"}]
        out[name] = {"pass": bool(ok), "detail": detail[:4]}
    out["all_pass"] = all(v["pass"] for k, v in out.items() if k != "all_pass")
    return out
