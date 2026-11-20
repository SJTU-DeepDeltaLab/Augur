"""Claims gate (G9): does what the mechanism claims actually happen in the trajectory?

The other gates check that forbidden things do not happen (leaving the table, energy creation, unexplained lane
changes); none checks that the claimed thing happens. A mechanism that does not do what it says pollutes the labels.

## How to write claims

Each mechanism declares a list of assertions, one per line, starting with a verb:

    @mechanism(mid="M001", ..., claims=["touch A B", "move A 30", "move B 30"])

Claims are checked on the base configuration (the one rendered as the representative), not on every configuration:
at the end of a decision axis the outcome is supposed to flip (e.g. a large offset gives a miss), so `touch A B` may
legitimately fail there.

## Supported assertions

    touch A B [before T] [after T]   A and B have a contact segment (from the per-step engine contacts)
    notouch A B                      A and B never touch
    move X [mm=20]                   displacement of X >= mm
    still X [mm=5]                   displacement of X <= mm throughout
    topple X [deg=60]                body axis of X tilts by >= deg from its initial pose
    topple_n prefix [deg=60] [n=1]   at least n objects whose names start with prefix topple (chains)
    spin X [rad=6]                   peak angular speed of X >= rad/s
    fall X [mm=20]                   z of X drops by >= mm
    stop X [v=0.03]                  X is nearly still in the last frame
    roll X [frames=8]                X rolls (contact point nearly without slip) in >= frames frames
    order A B C D                    the first contact of A|B precedes the first contact of C|D
"""

from __future__ import annotations

import numpy as np

from .observe import contact_events, motion_states


# ------------------------------------------------ primitives
def _idx(tr, name):
    names = list(tr["names"])
    if name not in names:
        raise KeyError(f"claim refers to unknown object {name!r}; the scene has {names}")
    return names.index(name)


def _segments(tr, a, b):
    """Contact segments between A and B (sorted by time)."""
    return [e for e in contact_events(tr) if set(e["pair"]) == {a, b}]


def _disp_mm(tr, name):
    P = np.asarray(tr["positions"], float)
    k = _idx(tr, name)
    return float(np.linalg.norm(P[:, k, :] - P[0, k, :], axis=1).max() * 1000)


def _tilt_deg(tr, name):
    """Peak rotation of the body z axis relative to the initial pose."""
    Q = np.asarray(tr["quaternions"], float)
    k = _idx(tr, name)

    def zaxis(q):
        w, x, y, z = q
        return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])

    z0 = zaxis(Q[0, k])
    z0 /= np.linalg.norm(z0) or 1.0
    best = 0.0
    for t in range(Q.shape[0]):
        zt = zaxis(Q[t, k])
        n = np.linalg.norm(zt)
        if n == 0:
            continue
        c = float(np.clip(np.dot(z0, zt / n), -1.0, 1.0))
        best = max(best, np.degrees(np.arccos(c)))
    return best


# ------------------------------------------------ evaluation of claims
def _num(args, i, default):
    return float(args[i]) if len(args) > i else float(default)


def check_one(tr: dict, claim: str) -> tuple[bool, str]:
    """Returns (holds, description with the measured value)."""
    parts = str(claim).split()
    if not parts:
        return False, "empty claim"
    verb, args = parts[0].lower(), parts[1:]

    if verb == "touch":
        a, b = args[0], args[1]
        segs = _segments(tr, a, b)
        rest = args[2:]
        if not segs:
            return False, f"{a}|{b} never in contact"
        t0 = segs[0]["t0"]
        for i, kw in enumerate(rest):
            if kw == "before" and not t0 < float(rest[i + 1]):
                return False, f"{a}|{b} first contact at {t0}s, later than the required {rest[i+1]}s"
            if kw == "after" and not t0 > float(rest[i + 1]):
                return False, f"{a}|{b} first contact at {t0}s, earlier than the required {rest[i+1]}s"
        return True, f"{a}|{b} {len(segs)} contact segments, first at {t0}s"

    if verb == "notouch":
        a, b = args[0], args[1]
        segs = _segments(tr, a, b)
        if segs:
            return False, f"{a}|{b} touched after all, first at {segs[0]['t0']}s"
        return True, f"{a}|{b} no contact at all"

    if verb == "move":
        x = args[0]
        need = _num(args, 1, 20.0)
        d = _disp_mm(tr, x)
        return d >= need, f"{x} displacement {d:.1f}mm (required >= {need:.0f})"

    if verb == "still":
        x = args[0]
        cap = _num(args, 1, 5.0)
        d = _disp_mm(tr, x)
        return d <= cap, f"{x} displacement {d:.1f}mm (required <= {cap:.0f})"

    if verb == "topple":
        x = args[0]
        need = _num(args, 1, 60.0)
        a = _tilt_deg(tr, x)
        return a >= need, f"{x} maximum tilt {a:.1f} deg (required >= {need:.0f})"

    if verb == "topple_n":
        # topple_n <name prefix> [deg=60] [at least n=1]: which block of a domino chain falls depends on the parameters, so
        # chains assert that the chain propagated, not that a particular block falls.
        pref = args[0]
        need = _num(args, 1, 60.0)
        cnt = int(_num(args, 2, 1))
        tgt = [n for n in tr["names"] if n.startswith(pref)]
        if not tgt:
            return False, f"no object name starts with {pref!r}; the scene has {list(tr['names'])}"
        angs = {n: _tilt_deg(tr, n) for n in tgt}
        hit = [n for n, a in angs.items() if a >= need]
        return len(hit) >= cnt, (f"{len(hit)}/{len(tgt)} fell (required >= {cnt});"
                                 + " ".join(f"{n}={a:.0f}°" for n, a in angs.items()))

    if verb == "spin":
        x = args[0]
        need = _num(args, 1, 6.0)
        W = np.asarray(tr["ang_vel"], float)
        w = float(np.linalg.norm(W[:, _idx(tr, x), :], axis=1).max())
        return w >= need, f"{x} peak angular speed {w:.2f} rad/s (required >= {need:.1f})"

    if verb == "fall":
        x = args[0]
        need = _num(args, 1, 20.0)
        P = np.asarray(tr["positions"], float)
        k = _idx(tr, x)
        drop = float((P[0, k, 2] - P[:, k, 2].min()) * 1000)
        return drop >= need, f"{x} dropped {drop:.1f}mm (required >= {need:.0f})"

    if verb == "stop":
        x = args[0]
        cap = _num(args, 1, 0.03)
        V = np.asarray(tr["lin_vel"], float)
        v = float(np.linalg.norm(V[-1, _idx(tr, x), :]))
        return v <= cap, f"{x} last-frame speed {v:.3f} m/s (required <= {cap:.2f})"

    if verb == "roll":
        x = args[0]
        need = int(_num(args, 1, 8))
        st = motion_states(tr)
        k = _idx(tr, x)
        n = int(sum(1 for t in range(st.shape[0]) if st[t, k] == "roll"))
        return n >= need, f"{x} rolled for {n} frames (required >= {need})"

    if verb == "order":
        a, b, c, d = args[0], args[1], args[2], args[3]
        s1, s2 = _segments(tr, a, b), _segments(tr, c, d)
        if not s1 or not s2:
            miss = f"{a}|{b}" if not s1 else f"{c}|{d}"
            return False, f"{miss} never happened, so there is no order"
        ok = s1[0]["t0"] < s2[0]["t0"]
        return ok, f"{a}|{b} {s1[0]['t0']}s vs {c}|{d} {s2[0]['t0']}s"

    return False, f"unknown claim verb {verb!r}; see the claims.py documentation"


def gate_lives_up_to_name(tr: dict, claims: list[str]) -> dict:
    """G9. Mechanisms without claims neither pass nor fail: returns skipped (see verify_all)."""
    if not claims:
        return {"ok": None, "detail": "no claims declared"}
    bad, notes = [], []
    for c in claims:
        try:
            ok, why = check_one(tr, c)
        except Exception as exc:                      # a malformed claim counts as failed, never silently
            ok, why = False, f"claim evaluation error: {exc}"
        notes.append(("✅" if ok else "❌") + f" {c} —— {why}")
        if not ok:
            bad.append(c)
    return {"ok": not bad, "failed": bad, "detail": "; ".join(notes)}
