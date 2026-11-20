"""Launch-ramp calibration: writes chainreaction/frozen/ramp_calib.json, read by world.py.

The ramp angle is fixed at a clearly visible value and the run follows the drop (a fixed run with the drop as variable
made low-speed ramps almost flat):
    rolling bodies 12 deg (well above the start threshold tan(theta) > (7/5) mu_r)
    sliders at angles above arctan(mu) so that they start
For every (shape, material) the exit speed and time at the ramp foot are measured for a range of drops.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "chainreaction/frozen/ramp_calib.json"

ANG_ROLL = 14.0
R_BALL = 0.030
MIN_RUN_FACTOR = 1.5
MIN_RUN_FACTOR_FLAT = 2.4

ROLL_DROPS = [0.011, 0.014, 0.018, 0.023, 0.030, 0.040, 0.052, 0.068, 0.086]
SLIDE_DROPS = [0.020, 0.028, 0.038, 0.050, 0.064, 0.080, 0.098]

COMBOS = [
    ("sphere", "steel", None), ("sphere", "glass", None),
    ("sphere", "wood", None), ("sphere", "nylon", None),
    ("cylinder", "steel", True), ("cylinder", "wood", True),
    ("cylinder", "nylon", True), ("cylinder", "glass", True),
    ("box", "nylon", None), ("box", "wood", None),
]


def slide_angle(mu: float) -> float:
    return math.degrees(math.atan(2.2 * mu))


def _run_for(drop: float, ang_deg: float, min_run: float) -> float:
    return max(min_run, drop / math.tan(math.radians(ang_deg)))


def measure(shape, mat, lying, drop, ang_deg, seconds=3.0):
    """Build a world with only the ramp and one object and measure the speed and time at which it leaves the ramp foot."""
    from .world import MATERIALS, World
    from . import engine
    import numpy as np

    mu = MATERIALS[mat]["mu"]
    half_len = 0.0
    if shape == "sphere":
        half, min_run = R_BALL, MIN_RUN_FACTOR * 2 * R_BALL
    elif shape == "cylinder":
        half, min_run = R_BALL, MIN_RUN_FACTOR * 2 * R_BALL
    elif shape == "box":
        half, min_run, half_len = 0.024, MIN_RUN_FACTOR_FLAT * 0.048, 0.024
    else:
        half, min_run, half_len = 0.007, MIN_RUN_FACTOR_FLAT * 0.068, 0.034
    run = _run_for(drop, ang_deg, min_run)
    ang = math.atan2(drop, run)

    w = World()
    w.auto_launch = False
    w.table_xy = (2.20, 0.80)
    w.table_mu_r = 0.010
    foot_x = 0.0
    cx = foot_x - run / 2
    w.ramp("ramp", cx, 0.0, run=run, drop=drop, width=0.16, d=1, mat="wood")
    if shape in ("sphere", "cylinder"):
        back = run - (half * math.sin(ang) + 0.006)
        x = foot_x - back
        z = w.table_top_z + back * math.tan(ang) + half / math.cos(ang)
    else:
        s_top = half_len + 0.006
        x = foot_x - run + s_top * math.cos(ang)
        z = w.table_top_z + drop - s_top * math.sin(ang) + half / math.cos(ang)
    if shape == "sphere":
        w.ball("A", x, 0.0, r=R_BALL, mat=mat, e=0.30, z=z)
    elif shape == "cylinder":
        w.cylinder("A", x, 0.0, r=R_BALL, h=0.075, mat=mat, e=0.30, lying=True,
                   roll_axis="y", z=z)
    elif shape == "box":
        w.box("A", x, 0.0, size=(0.048, 0.048, 0.048), mat=mat, e=0.30, z=z,
              pitch_deg=math.degrees(ang))
    else:
        raise ValueError(f"unreachable: {shape}")

    tr = engine.rollout(w, seconds=seconds, fps=240)
    P = np.asarray(tr["positions"], float)[:, 0, :]
    V = np.asarray(tr["lin_vel"], float)[:, 0, :]
    fps = 240
    idx = np.nonzero(P[:, 0] >= foot_x)[0]
    if not len(idx):
        return None
    k = int(idx[0])
    v = float(math.hypot(V[k, 0], V[k, 1]))
    t = k / fps
    z_ref = P[k, 2]
    seg = P[k:min(len(P), k + int(0.2 * fps)), 2]
    hop = float(seg.max() - z_ref) if len(seg) else 0.0
    return {"drop": drop, "run": round(run, 5), "ang_deg": round(math.degrees(ang), 3),
            "v": round(v, 4), "t": round(t, 4), "hop_mm": round(hop * 1000, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    from .world import MATERIALS
    entries = {}
    for shape, mat, lying in COMBOS:
        rolling = shape in ("sphere", "cylinder")
        ang = ANG_ROLL if rolling else slide_angle(MATERIALS[mat]["mu"])
        drops = ROLL_DROPS if rolling else SLIDE_DROPS
        rows = []
        for d in drops:
            r = measure(shape, mat, lying, d, ang)
            if r is None:
                print(f"  {shape}/{mat} drop {d*1000:.0f} mm does not start, skipped")
                continue
            if r["hop_mm"] > 0.15 * R_BALL * 1000:
                print(f"  {shape}/{mat} drop {d*1000:.0f} mm takes off {r['hop_mm']:.1f} mm at the ramp foot, truncated")
                break
            rows.append(r)
            print(f"  {shape:<9}/{mat:<6} drop {d*1000:>3.0f} mm ramp {r['ang_deg']:.1f} deg run {r['run']*1000:>3.0f} mm -> v={r['v']:.3f} t={r['t']:.3f} take-off {r['hop_mm']:.2f} mm")
        if rows:
            entries[f"{shape}|{mat}"] = {"ang_deg": round(ang, 3), "rows": rows}
    Path(a.out).write_text(json.dumps(
        {"meta": {"ang_roll_deg": ANG_ROLL, "min_run_factor": MIN_RUN_FACTOR,
                  "note": "fixed ramp angle, run follows the drop; sliding bodies use angle = arctan(2.2 mu)"},
         "entries": entries}, ensure_ascii=False, indent=1))
    print(f"""
wrote {a.out}: {len(entries)} combinations""")


if __name__ == "__main__":
    main()
