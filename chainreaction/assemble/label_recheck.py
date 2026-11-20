"""Known issues of the side-view delivery: re-check of the outcome labels of two unreliable label families and the
placement defects; writes known_defects.json. Original labels are not changed (outcome_recheck is added).

    python -m chainreaction.assemble label-recheck --index <delivery>/index.jsonl \\
        --prompts <delivery>/prompts_v2/prompts_v2.jsonl --out <delivery>/known_defects.json
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
CACHE = REPO / "outputs/sideview"
CROSS = {f"V{i:03d}" for i in list(range(51, 61)) + list(range(81, 91))}
NET = {"V031", "V033", "V035", "V036", "V038", "V039"}


def _one(r):
    import numpy as np
    z = np.load(CACHE / r["source"]["rollout_npz"], allow_pickle=True)
    names = [str(v) for v in z["names"]]
    P = np.asarray(z["full_positions"] if "full_positions" in z.files else z["positions"], float)
    fps = float(z["fps"]) if "fps" in z.files else 24.0
    fc = json.loads(str(z["frame_contacts"]))
    kf = next((t for t, fr in enumerate(fc) if any(set(q.split("|")) == {"A", "B"} for q in fr)), None)
    ia = names.index("A")
    out = {"sid": r["sid"], "mechanism": r["mechanism"], "outcome": r["outcome"]}
    if r["mechanism"] in CROSS:
        if kf is None:
            out["recheck"] = "miss"
        else:
            k2 = min(len(P) - 1, kf + int(round(1.0 * fps)))
            dxy = P[k2, ia, :2] - P[kf, ia, :2]
            if float(np.linalg.norm(dxy)) < 0.03:
                out["recheck"] = "A_stopped"
            else:
                ang = abs(math.degrees(math.atan2(float(dxy[1]), float(dxy[0]))))
                out["recheck"] = "A_deflected" if ang > 25 else "A_keeps"
                out["heading_deg"] = round(ang, 1)
    elif r["mechanism"] in NET:
        ib = names.index("B")
        if kf is None:
            out["recheck"] = "no_meet"
        else:
            m = np.asarray(z["mass"], float)
            k1 = min(len(P) - 2, kf + int(round(0.25 * fps)))
            v = (P[k1 + 1, :, 0] - P[k1 - 1, :, 0]) * fps / 2
            vcm = float((m[ia] * v[ia] + m[ib] * v[ib]) / (m[ia] + m[ib]))
            out["recheck"] = "net_plus" if vcm > 0.03 else ("net_minus" if vcm < -0.03 else "net_zero")
            out["com_vx_after_contact"] = round(vcm, 4)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--prompts", required=True, help="prompts_v2.jsonl of regen-prompts (self_fall / self_move flags)")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.index)]
    todo = [r for r in rows if r["mechanism"] in CROSS | NET]
    with cf.ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(_one, todo, chunksize=32))
    conf = defaultdict(Counter)
    for x in res:
        conf["cross" if x["mechanism"] in CROSS else "net"][(x["outcome"], x["recheck"])] += 1
    pr = {json.loads(line)["sid"]: json.loads(line) for line in open(a.prompts)}
    by = {r["sid"]: r for r in rows}
    fall = sorted(s for s, o in pr.items() if o.get("self_fall"))
    move = sorted(s for s, o in pr.items() if o.get("self_move"))
    off_board = sorted(r["sid"] for r in rows if "tgt_at" in (r.get("dose") or {}) and "run" in (r.get("dose") or {})
                       and r["dose"]["tgt_at"] > r["dose"]["run"])
    out = {
        "note": "The original outcome field is unchanged; only problems and re-checked values are listed. See chainreaction/assemble/label_recheck.py for the method.",
        "outcome_label_final_velocity_noise": {
            "mechanisms": sorted(CROSS), "n": sum(1 for x in res if x["mechanism"] in CROSS),
            "why": "the original criterion reads A's velocity direction in the last frame of the 7 s simulation; the ball has long stopped (last-frame speed < 3 cm/s), so the direction is noise",
            "confusion_original_vs_recheck": {f"{k[0]} -> {k[1]}": v for k, v in sorted(conf["cross"].items())},
            "recheck": {x["sid"]: x["recheck"] for x in res if x["mechanism"] in CROSS}},
        "outcome_label_net_degenerate": {
            "mechanisms": sorted(NET), "n": sum(1 for x in res if x["mechanism"] in NET),
            "why": "the original criterion reads the sum of the x velocities in the last frame; both have stopped, so every hit is net_zero and the label only says hit or not",
            "confusion_original_vs_recheck": {f"{k[0]} -> {k[1]}": v for k, v in sorted(conf["net"].items())},
            "recheck": {x["sid"]: x["recheck"] for x in res if x["mechanism"] in NET}},
        "target_falls_by_itself": {
            "n": len(fall), "by_mechanism": dict(Counter(by[s]["mechanism"] for s in fall).most_common()),
            "why": "a standing target (domino / standing cylinder) placed upright on a V-valley board fell over by itself before being touched (tilt > 45 deg)", "sids": fall},
        "target_moves_by_itself": {
            "n": len(move), "by_mechanism": dict(Counter(by[s]["mechanism"] for s in move).most_common()),
            "why": "a non-standing target moved >= 15 mm by itself before being touched (sliding on the board or falling from a hanging position)", "sids": move},
        "target_placed_off_board": {
            "n": len(off_board), "by_mechanism": dict(Counter(by[s]["mechanism"] for s in off_board).most_common()),
            "why": "the V-valley target position tgt_at exceeds the horizontal board length run: the target is beyond the high end and hangs in the air in the first frame", "sids": off_board},
    }
    rm = Path(a.index).parent / "removed.json"
    if rm.exists():
        out["removed_from_dataset"] = json.loads(rm.read_text())
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    for k in ("outcome_label_final_velocity_noise", "outcome_label_net_degenerate"):
        print(k, out[k]["n"], json.dumps(out[k]["confusion_original_vs_recheck"], ensure_ascii=False))
    for k in ("target_falls_by_itself", "target_moves_by_itself", "target_placed_off_board"):
        print(k, out[k]["n"], out[k]["by_mechanism"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
