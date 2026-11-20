"""Computed text prompts of the first prompt generator (the vocabulary and helpers are still used by the later
generators): generated from the scene spec and the ground-truth rollout, not from templates.

Two versions per clip:
  * prompt_baseline: only what is visible in the first frame and the release action, without the outcome (model input);
  * prompt_oracle: the same plus the outcome computed from the trajectory (reference only, reveals the outcome).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
ART = REPO / "outputs"
import os
SPEC = pathlib.Path(os.environ["CHAINREACTION_PROMPT_SPEC"]) if os.environ.get("CHAINREACTION_PROMPT_SPEC") else REPO / "outputs/specs"
NPZ = pathlib.Path(os.environ["CHAINREACTION_PROMPT_NPZ"]) if os.environ.get("CHAINREACTION_PROMPT_NPZ") else ART / "rollouts"

COLOR = {(0.66, 0.45, 0.24): "wood-brown", (0.6, 0.62, 0.66): "steel-grey",
         (0.1, 0.34, 0.76): "blue", (0.94, 0.72, 0.08): "yellow",
         (0.74, 0.88, 0.9): "pale translucent", (0.04, 0.04, 0.04): "black",
         (0.8, 0.18, 0.1): "red"}
MAT = {"steel": "polished steel", "wood": "hardwood", "nylon": "nylon plastic",
       "glass": "glass", "rubber": "rubber"}
TABLE = {"cotton_jersey": "a dark green cloth-covered workbench",
         "anti_skid_tiles": "a workbench topped with grey anti-slip tiles",
         "asphalt_floor": "a workbench topped with a dark coarse rubber mat",
         "aerial_asphalt_01": "a workbench topped with a dark coarse rubber mat",
         "american_walnut_veneer": "a polished walnut-veneer workbench",
         "ash_veneer": "a polished pale ash-veneer workbench",
         "bamboo_veneer": "a polished bamboo-veneer workbench",
         "plywood": "a plywood workbench"}
NOUN = {"sphere": "ball", "box": "block", "cylinder": "cylinder"}
ORD = ["first", "second", "third", "fourth", "fifth"]
_NUMW = {2: "two", 3: "three", 4: "four"}


def _pair(k):
    """Contact keys are `X|Y` in either order (`_env|chain0` as well as `A|_env`), so both sides are checked."""
    a, _, b = k.partition("|")
    return a, b


def _is_env(k):
    a, b = _pair(k)
    return a == "_env" or b == "_env"


def _is_prop(k):
    a, b = _pair(k)
    return a.startswith("prop") or b.startswith("prop")


def _is_obj_contact(k):
    return not _is_env(k) and not _is_prop(k)


def _mm(x):
    return int(round(float(x) * 1000))


def _color(o):
    c = tuple(round(float(v), 2) for v in (o.get("material") or {}).get("base_color", [0, 0, 0])[:3])
    return COLOR.get(c, "grey")


def _noun(o):
    if o.get("real_world_role") == "pendulum_bob":
        return "pendulum bob"
    return NOUN.get(o.get("shape"), "object")


def _size(o):
    if o.get("shape") == "sphere":
        return f"{_mm(2 * o['radius_m'])} mm"
    s = o.get("size_xyz_m") or [0, 0, 0]
    if o.get("shape") == "cylinder":
        return f"{_mm(s[0])} mm in diameter and {_mm(s[2])} mm long"
    return f"{_mm(s[0])}x{_mm(s[1])}x{_mm(s[2])} mm"


DEFAULT_COLOR = {"steel": "steel-grey", "wood": "wood-brown",
                 "glass": "pale translucent", "rubber": "black"}


def _desc(o, art="a"):
    c = _color(o)
    if DEFAULT_COLOR.get(o.get("contact_role")) == c:
        c = ""
    return " ".join(x for x in (art, _size(o), c,
                                MAT.get(o.get("contact_role"), ""), _noun(o)) if x)


def _tilt_deg(q):
    """Angle between the object's z axis and the world z axis (toppled or not)."""
    w, x, y, z = (float(v) for v in q)
    zz = 1 - 2 * (x * x + y * y)                    # R[2][2]
    return math.degrees(math.acos(max(-1.0, min(1.0, zz))))


def _ramp_angle(p):
    q = p.get("quaternion_wxyz") or [1, 0, 0, 0]
    w, x, y, z = (float(v) for v in q)
    return abs(math.degrees(2 * math.asin(max(-1.0, min(1.0, y)))))


def one(sid, spec_path=None, npz_path=None):
    """Files can be given directly; otherwise they are looked up in the SPEC / NPZ directories."""
    import numpy as np
    sp = json.loads(pathlib.Path(spec_path or SPEC / f"{sid}__spec.json").read_text())
    z = np.load(npz_path or NPZ / f"{sid}.npz", allow_pickle=True)
    names = [str(v) for v in z["names"]]
    P, Q = z["positions"], z["quaternions"]
    d = np.linalg.norm(P - P[0:1], axis=2)
    first = {}
    for i, nm in enumerate(names):
        hit = np.nonzero(d[:, i] > 0.002)[0]
        first[nm] = int(hit[0]) if len(hit) else -1
    by = {o["logical_id"]: o for o in sp["objects"]}
    by_role = {o["logical_id"]: o.get("real_world_role") for o in sp["objects"]}
    top = sp["workbench"]["top_z_m"]

    try:
        _fc0 = json.loads(str(z["frame_contacts"]))
    except Exception:                                          # noqa: BLE001
        _fc0 = []
    launched = set()
    for k in range(min(2, len(_fc0))):
        for key in _fc0[k]:
            x, _, y = key.partition("|")
            for u, v in ((x, y), (y, x)):
                if u in names and v.startswith(("prop:ramp", "prop:valley", "prop:pendulum_frame")):
                    launched.add(u)
    launched |= {nm for nm in names
                 if by_role.get(nm) == "pendulum_bob"}
    _mv = [first[nm] for nm in names if first[nm] >= 0]
    if _mv:
        _t0 = min(_mv)
        launched |= {nm for nm in names if 0 <= first[nm] <= _t0 + 2}
    try:
        _pend = {str(v) for v in z["pendulums"]}
    except Exception:                                          # noqa: BLE001
        _pend = set()
    hinged = [nm for nm in names if nm in _pend and by_role.get(nm) != "pendulum_bob"]
    launched = [nm for nm in names if nm in launched and nm not in hinged]
    if not launched:
        launched = [min((nm for nm in names if nm not in hinged), key=lambda nm: first[nm] if first[nm] >= 0 else 10 ** 9)]
    resting = [nm for nm in names if nm not in launched and nm not in hinged]
    resting.sort(key=lambda nm: by[nm]["position_m"][0] if nm in by else 0.0)

    _wm = sp["workbench"].get("material") or {}
    tbl = TABLE.get(_wm.get("pbr_set"), "a workbench")
    if _wm.get("pbr_set") == "cotton_jersey":
        _t = _wm.get("tint") or [0.07, 0.24, 0.13]
        tbl = ("a dark blue cloth-covered workbench" if _t[2] > _t[1] * 1.8 else
               "a dark teal cloth-covered workbench" if _t[2] > _t[1] * 0.9 else "a dark green cloth-covered workbench")
    ramps = [p for p in (sp.get("props") or []) if p.get("real_world_role") == "ramp"]
    posts = [p for p in (sp.get("props") or []) if str(p.get("logical_id", "")).startswith("pendulum_frame")]
    walls = [p for p in (sp.get("props") or []) if str(p.get("logical_id", "")).startswith("valley")]

    parts = [f"A fixed-camera video of a tabletop physics setup, seen from the side and "
             f"slightly above. The scene sits on {tbl}."]

    same_side = (len(launched) > 1 and len({
        (by[nm]["position_m"][0] > 0) for nm in launched if nm in by}) == 1)
    if same_side:
        launched = sorted(launched, key=lambda nm: by[nm]["position_m"][2])
    LEAD = ["the leading", "the trailing", "the third"]
    lp = []
    for j, nm in enumerate(launched):
        o = by.get(nm)
        if not o:
            continue
        side = "left" if o["position_m"][0] < 0 else "right"
        up = _mm(o["position_m"][2] - top)
        if o.get("real_world_role") == "pendulum_bob" or posts:
            lp.append(f"{_desc(o)} hangs from a stand on the {side}, pulled aside and held at rest")
        elif ramps and same_side:
            ang = max((_ramp_angle(pp) for pp in ramps), default=0.0)
            lp.append(f"{LEAD[j]} of two identical balls sits on the same "
                      f"{ang:.0f} degree wooden ramp on the {side}, {up} mm above the tabletop "
                      f"({_desc(o, art='it is a')})")
        elif ramps:
            ang = max((_ramp_angle(pp) for pp in ramps), default=0.0)
            lp.append(f"{_desc(o)} rests at the top of a short wooden ramp on the {side}, "
                      f"about {up} mm above the tabletop on a {ang:.0f} degree slope")
        else:
            lp.append(f"{_desc(o)} rests on the {side}")
    if lp:
        parts.append(" ".join(s.capitalize() + "." for s in lp))

    if resting:
        seg, prev = [], None
        for i, nm in enumerate(resting):
            o = by.get(nm)
            if not o:
                continue
            where = f"the {ORD[i]} from the left" if len(resting) > 1 else "the only one on the table"
            g = ""
            if prev is not None:
                po = by[prev]
                gap = (o["position_m"][0] - po["position_m"][0]) - (
                    (o.get("radius_m") or (o.get("size_xyz_m") or [0])[0] / 2)
                    + (po.get("radius_m") or (po.get("size_xyz_m") or [0])[0] / 2))
                g = f", {_mm(gap)} mm of clear space beyond the one before it"
            dy = o["position_m"][1] - (by[launched[0]]["position_m"][1] if launched and launched[0] in by else 0.0)
            off = f", set {_mm(abs(dy))} mm off to the {'far' if dy > 0 else 'near'} side" if abs(dy) > 0.02 else ""
            up = o["position_m"][2] - top
            hi = f", standing on a raised platform {_mm(up)} mm up" if up > (
                (o.get("radius_m") or (o.get("size_xyz_m") or [0, 0, 0])[2] / 2) + 0.01) else ""
            seg.append(f"{_desc(o)} ({where}){g}{off}{hi}")
            prev = nm
        parts.append("Waiting on the table, at rest: " + "; ".join(seg) + ".")
    if walls:
        parts.append("Two low wooden walls stand at either end of the table, forming a shallow "
                     "valley the objects cannot roll out of.")
    _pn = [str(p.get("logical_id", "")) for p in (sp.get("props") or [])]
    fx = []
    if any(n.startswith("basin") for n in _pn):
        fx.append("two wooden ramps face each other across the tabletop, forming a shallow trough that anything rolling in it climbs and rolls back down")
    if any(n.startswith("ridge") for n in _pn):
        fx.append("a small wooden ridge rises in the middle of the trough" if any(n.startswith("basin") for n in _pn)
                  else "a small wooden ridge rises across the lane")
    if any(n.startswith("rail:bend") for n in _pn):
        fx.append("a curved wooden guide rail bends the lane back on itself by 180 degrees")
    if any(n == "post" or n.startswith("postL") or n.startswith("postR") for n in _pn):
        _np = sum(1 for n in _pn if n in ("post", "postL", "postR"))
        fx.append("a short wooden peg stands in the lane" if _np == 1 else "two short wooden pegs stand in the lane with a gap between them")
    if any(n.startswith("smooth_plate") for n in _pn):
        fx.append("a glossy dark acrylic plate lies flat on the tabletop in the lane")
    if any(n.startswith("pad") for n in _pn):
        fx.append("a black rubber mat lies flat on the tabletop in the lane")
    if any(n in ("step", "high_step") for n in _pn):
        fx.append("a raised wooden platform ends in a step down to the tabletop")
    if any(n.startswith("gentle_ramp") for n in _pn):
        fx.append("a long, gently sloping wooden board runs down toward the tabletop")
    if any(n.startswith("return_ramp") for n in _pn):
        fx.append("a wooden ramp at the far end can send whatever rolls up it back the way it came")
    if any(n.startswith("catch_ramp") for n in _pn):
        fx.append("a wooden ramp at the far end stops anything from rolling off the table")
    _flaps = [nm for nm in hinged if any(n.startswith("gate_frame:beam:") and n.endswith(":" + nm) for n in _pn)]
    _doors = [nm for nm in hinged if f"gate_post:{nm}" in _pn]
    def _mats(ns):
        ms = sorted({MAT.get(by.get(nm, {}).get("contact_role"), "wooden") for nm in ns})
        return " and ".join(ms)
    if _flaps:
        fx.append(f"a small {_mats(_flaps)} flap hangs from a crossbar over the lane and can swing freely" if len(_flaps) == 1
                  else f"{_NUMW.get(len(_flaps), len(_flaps))} small {_mats(_flaps)} flaps hang one after another from crossbars over the lane and can swing freely")
    if _doors:
        fx.append(f"a small {_mats(_doors)} door on a post stands across the lane and can swing open" if len(_doors) == 1
                  else f"{_NUMW.get(len(_doors), len(_doors))} small {_mats(_doors)} doors on posts stand across the lane and can swing open")
    if fx:
        _fx = "; ".join(fx) + "."
        parts.append(_fx[0].upper() + _fx[1:])

    is_pend = bool(posts) and any(by.get(nm, {}).get("real_world_role") == "pendulum_bob"
                                  for nm in launched)
    if is_pend:
        act = "The bob is let go and swings down."
    elif len(launched) > 1:
        vx = [float(z["lin_vel"][min(6, len(P) - 1), names.index(nm), 0]) for nm in launched]
        toward = len(vx) == 2 and vx[0] * vx[1] < 0
        act = ("Both are released at the same moment and roll toward each other."
               if toward else
               "Both are released at the same moment and roll off in the same direction, "
               "one behind the other.")
    else:
        lo = by.get(launched[0], {}) if launched else {}
        _verb = "slides" if str(lo.get("shape")) == "box" else "rolls"
        act = f"The {_noun(lo)} is released and {_verb} down the ramp onto the tabletop."
    if not is_pend and launched and resting and launched[0] in by and resting[0] in by:
        a0, b0 = by[launched[0]], by[resting[0]]
        _ra = (a0.get("radius_m") or (a0.get("size_xyz_m") or [0])[0] / 2)
        _rb = (b0.get("radius_m") or (b0.get("size_xyz_m") or [0])[0] / 2)
        _in = next((pp for pp in (sp.get("props") or []) if pp.get("logical_id") == "rail:in"), None)
        if _in is not None:
            xc = float(_in["position_m"][0]) + float((_in.get("size_xyz_m") or [0])[0]) / 2
            R = abs(float(_in["position_m"][1])) - _ra - 0.006
            run = (xc - a0["position_m"][0]) + math.pi * R + (xc - b0["position_m"][0]) - _ra - _rb
            if run > 0:
                act += f" It has about {_mm(run)} mm to travel along its lane and around the bend before it reaches the {ORD[0]} one."
        else:
            run = (b0["position_m"][0] - a0["position_m"][0]) - (_ra + _rb)
            if run > 0:
                act += f" It has about {_mm(run)} mm of open table to cross before it reaches the {ORD[0]} one."
    parts.append(act)

    base = (" ".join(parts) + " Continue the video from this first frame and show what happens "
            "next. Keep the camera fixed and the lighting unchanged.")

    import numpy as np2
    ev = []
    for nm in resting:
        i = names.index(nm)
        disp = float(d[:, i].max())
        tilt = _tilt_deg(Q[-1, i]) - _tilt_deg(Q[0, i])
        o = by.get(nm, {})
        if o.get("shape") == "box" and abs(tilt) > 45:
            v = "topples over"
        elif disp < 0.005:
            v = "does not move at all"
        elif disp < 0.030:
            v = f"is only nudged, shifting about {_mm(disp)} mm"
        else:
            v = f"is knocked {'away' if o.get('shape') != 'sphere' else 'rolling away'}, travelling about {_mm(disp)} mm"
        ev.append((first[nm] if first[nm] >= 0 else 10 ** 9, nm, v))
    for nm in hinged:
        i = names.index(nm)
        q0 = Q[0, i]
        ang = max(math.degrees(2 * math.acos(min(1.0, abs(float(np2.dot(q0, Q[t, i])))))) for t in range(len(Q)))
        kind = "flap" if nm in _flaps else ("door" if nm in _doors else "hinged board")
        if ang < 3:
            v = f"the {kind} is never pushed"
        elif kind == "flap":
            v = f"the flap is pushed up to about {ang:.0f} degrees and swings back down"
        elif kind == "door":
            v = f"the door is pushed open about {ang:.0f} degrees"
        else:
            v = f"the {kind} turns about {ang:.0f} degrees"
        if len(hinged) > 1:
            v = v.replace(f"the {kind}", f"the {ORD[hinged.index(nm)]} {kind}", 1)
        ev.append((first[nm] if first[nm] >= 0 else 10 ** 9, "__hinge__" + nm, v))
    ev.sort()
    bits = [(v if nm.startswith("__hinge__") else
             f"the {_noun(by.get(nm, {}))} on the table {v}" if len(resting) == 1
             else f"the {ORD[resting.index(nm)]} {_noun(by.get(nm, {}))} from the left {v}")
            for _, nm, v in ev]
    if len(launched) > 1 or not resting:
        try:
            fc = json.loads(str(z["frame_contacts"]))
        except Exception:                                      # noqa: BLE001
            fc = []
        kf = next((k for k, fr in enumerate(fc)
                   if any(_is_obj_contact(q) for q in fr)), None)
        for nm in launched:
            i = names.index(nm)
            if kf is None:
                who = (f"{LEAD[launched.index(nm)]} {_noun(by.get(nm, {}))}" if same_side
                       else f"the {_noun(by.get(nm, {}))} that started on the "
                            f"{'left' if by.get(nm, {}).get('position_m', [0])[0] < 0 else 'right'}")
                bits.append(f"{who} never meets anything")
                continue
            v0 = float(z["lin_vel"][max(0, kf - 1), i, 0])
            v1 = float(z["lin_vel"][min(len(P) - 1, kf + 3), i, 0])
            dy = abs(float(P[-1, i, 1] - P[0, i, 1]))
            if v0 * v1 < 0:
                w = "is thrown back the way it came"
            elif abs(v1) < 0.25 * abs(v0):
                w = "is stopped almost dead"
            elif dy > 0.03:
                w = f"is deflected about {_mm(dy)} mm to one side"
            else:
                w = "carries on in the same direction"
            if same_side:
                who = f"{LEAD[launched.index(nm)]} {_noun(by.get(nm, {}))}"
            else:
                sd = "left" if by.get(nm, {}).get("position_m", [0])[0] < 0 else "right"
                who = f"the {_noun(by.get(nm, {}))} released on the {sd}"
            bits.append(f"{who} {w}")
    outcome = ("What happens: " + "; ".join(bits) + "."
               if bits else "What happens: nothing on the table is disturbed.")
    oracle = base.replace(" Continue the video", f" {outcome} Continue the video")
    return {"sid": sid, "prompt_baseline": base, "prompt_oracle": oracle,
            "outcome_clause": outcome,
            "launched": launched, "resting": resting}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/prompts_v1.jsonl")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--only", default="", help="only these sids (comma separated), to inspect the result")
    a = ap.parse_args()
    sids = ([s for s in a.only.split(",") if s] if a.only
            else sorted(p.stem for p in (ART / "v5k_mp4").glob("*.mp4")))
    if a.only:
        for s in sids:
            r = one(s)
            print("=" * 78); print(s)
            print("[baseline]", r["prompt_baseline"])
            print("""
[oracle clauses]""", r["outcome_clause"])
        return 0
    rows, bad = [], []
    with cf.ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(one, s): s for s in sids}
        for f in cf.as_completed(futs):
            try:
                rows.append(f.result())
            except Exception as exc:                           # noqa: BLE001
                bad.append((futs[f], f"{type(exc).__name__}: {exc}"))
    rows.sort(key=lambda r: r["sid"])
    LEAK = ("topple", "knocked", "nudged", "travelling", "does not move",
            "never meets", "thrown back", "stopped almost", "deflected",
            "carries on", "What happens")
    leak = [(r["sid"], w) for r in rows for w in LEAK if w in r["prompt_baseline"]]
    print(f"  baseline revealing the outcome: {len(leak)}" + (f"  e.g.: {leak[:5]}" if leak else "  ✅"))
    noc = [r["sid"] for r in rows if "What happens" not in r["prompt_oracle"]]
    print(f"  oracle without outcome clause: {len(noc)}" + (f"  e.g.: {noc[:5]}" if noc else "  ✅"))
    p = REPO / a.out
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    print(f"wrote {len(rows)} rows -> {a.out} ({p.stat().st_size/1e6:.1f} MB)")
    if bad:
        print(f"failed {len(bad)}: {bad[:5]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
