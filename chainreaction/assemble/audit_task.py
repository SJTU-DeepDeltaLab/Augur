"""Full QA of one side-view render run: objects leaving the table or the frame, constant framing per mechanism, a
camera-only outcome leak test, look-alikes.

    python -m chainreaction.assemble.audit_task --task <run dir name> --plan data/plans/plan_sideview.json --out <audit.json>
    python -m chainreaction.assemble.audit_task --task <run dir name> --index <delivery>/index.jsonl --out <audit.json>
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def perm_leak(X, y, n_perm=200, seed=0):
    """Permutation test of "guess the outcome from X only": leave-one-out, majority outcome of all nearest neighbours (ties
        included, self excluded); p value from label permutations (taking a single argmin neighbour would depend on the
        item order and bias the test).
    """
    X = np.asarray(X, float); y = np.asarray(y)
    n = len(y)
    if n < 8 or len(set(y.tolist())) < 2:
        return None
    labs, yi = np.unique(y, return_inverse=True)
    Dm = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
    np.fill_diagonal(Dm, np.inf)
    nb = Dm <= Dm.min(axis=1, keepdims=True) + 1e-9
    prior = np.bincount(yi, minlength=len(labs)).astype(float) * 1e-6

    def acc(v):
        onehot = np.eye(len(labs))[v]
        votes = nb.astype(float) @ onehot + prior
        return float((votes.argmax(axis=1) == v).mean())
    a0 = acc(yi)
    g = np.random.default_rng(seed)
    null = np.array([acc(g.permutation(yi)) for _ in range(n_perm)])
    return {"acc": a0, "p": float((1 + (null >= a0).sum()) / (1 + n_perm)), "n": n}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--plan", default="")
    ap.add_argument("--index", default="", help="delivery index.jsonl: only measure rows of this run (one layer per mechanism); replaces --plan")
    ap.add_argument("--cache", default=str(REPO / "outputs/sideview"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from chainreaction.sampling.audit_plan import W, H, cam_center, motion_stats, off_table, pixel_stats
    from chainreaction.sim.coplanar_faces import check_spec
    from chainreaction.sim.lookalike import greedy_unique
    loc, meta = {}, {}
    if a.index:
        idx = [r for r in map(json.loads, open(a.index)) if r["task"] == a.task]
        plan = {r["sid"]: {"mid": r["mechanism"], "batch": r["batch"], "table_mu_r": r["table_mu_r"]} for r in idx}
        loc = {r["sid"]: Path(a.cache) / r["source"]["rollout_npz"].rsplit("/", 1)[0] for r in idx}
        outc = {r["sid"]: r["outcome"] for r in idx}
    else:
        plan = {it["sid"]: it for it in json.loads(Path(a.plan).read_text())["items"]}
        for td in sorted(Path(a.cache).glob(a.task)):
            for f in td.glob("videos/*/*.npz"):
                loc[f.stem] = f.parent
            for m in td.glob("meta/*.json"):
                meta[m.stem] = json.loads(m.read_text())
        outc = {it["sid"]: it.get("outcome") for m in meta.values() for it in m.get("items", [])}
    stray = sorted(s for s in loc if s not in plan)
    print(f"[audit {a.task}] rendered {len(loc)} items / {len({plan[s]['mid'] for s in loc if s in plan})} mechanisms; not in the plan {len(stray)}", flush=True)

    rows, bad, ex = {}, Counter(), defaultdict(list)
    for k, sid in enumerate(sorted(s for s in loc if s in plan)):
        dd = loc[sid]
        try:
            d = np.load(dd / f"{sid}.npz", allow_pickle=True)
            rj = json.loads((dd / f"{sid}__render.json").read_text()); sp = json.loads((dd / f"{sid}__spec.json").read_text())
        except Exception as exc:                               # noqa: BLE001
            bad["unreadable"] += 1; ex["unreadable"].append(f"{sid}: {type(exc).__name__}"); continue
        T = len(d["positions"])
        if int(rj.get("frames", -1)) != T:
            bad["npz frames != render.json frames"] += 1; ex["frames"].append(sid)
        if list(rj.get("resolution", [])) != [W, H]:
            bad["resolution is not 1280x720"] += 1; ex["resolution"].append(sid)
        if "full_positions" not in d.files or len(d["full_positions"]) != 168:
            bad["full 7 s trajectory (full_positions) missing"] += 1; ex["full"].append(sid)
        cam = sp.get("camera", {})
        pats = [str((o.get("material") or {}).get("pattern")) for o in sp.get("objects", []) if o.get("shape") in ("sphere", "cylinder")]
        rows[sid] = {"sid": sid, "mid": plan[sid]["mid"], "batch": plan[sid].get("batch"), "tier": plan[sid].get("table_mu_r"),
                     "outcome": outc.get(sid), **motion_stats(d), **off_table(d), **pixel_stats(rj),
                     "cam": cam_center(rj), "elev": cam.get("elevation_deg"), "lens": cam.get("lens_mm"), "az_mode": cam.get("azimuth_mode"),
                     "patterns": pats, "coplanar": sorted({f"{x}|{y}" for x, y, _ in check_spec(sp)}), "npz": str(dd / f"{sid}.npz")}
        if (k + 1) % 3000 == 0:
            print(f"[audit {a.task}] measured {k + 1} items", flush=True)

    def dist(v):
        v = np.asarray([x for x in v if x is not None], float)
        return None if v.size == 0 else {"n": int(v.size), "p10": round(float(np.percentile(v, 10)), 3), "median": round(float(np.median(v)), 3),
                                           "p90": round(float(np.percentile(v, 90)), 3)}

    R = list(rows.values())
    rep = {"task": a.task, "n_videos": len(R), "n_mechs": len({r["mid"] for r in R}), "stray_not_in_plan": stray[:10],
           "integrity": {"problems": dict(bad), "examples": {k: v[:5] for k, v in ex.items()}}}
    rep["off_table"] = {"off_edge": sum(r["off_edge"] for r in R), "fell": sum(r["fell"] for r in R),
                        "examples": [r["sid"] for r in R if r["off_edge"] or r["fell"]][:10]}
    rep["motion"] = {}
    for b in sorted({r["batch"] for r in R}, key=str):
        RB = [r for r in R if r["batch"] == b]
        mv = np.asarray([r["move_s"] for r in RB], float)
        rep["motion"][str(b)] = {"n": len(RB), **{k: dist([r[k] for r in RB]) for k in ("video_s", "move_s", "move_nontrig_s")},
                                 "share_move_ge": {f"{t}s": round(float((mv >= t).mean()), 3) for t in (2, 3, 4, 5)} if mv.size else None}
    px = [r["min_obj_px"] for r in R]
    rep["visibility"] = {"min_obj_px": dist(px), "lt20px": sum(1 for p in px if p is not None and p < 20),
                         "out_of_frame": sum(r["out_of_frame"] for r in R), "out_examples": [r["sid"] for r in R if r["out_of_frame"]][:10]}
    rep["patterns"] = dict(Counter(p for r in R for p in r["patterns"]))
    rep["azimuth_modes"] = dict(Counter(r["az_mode"] for r in R))
    cop = [r["sid"] for r in R if r["coplanar"]]
    rep["coplanar_faces"] = {"videos": len(cop), "examples": cop[:10]}

    grp = defaultdict(list)
    for r in R:
        grp[(r["mid"], r["elev"], r["lens"])].append(np.asarray(r["cam"], float))
    spread = {f"{m}|{e}|{l}": float(np.ptp(np.stack(v), axis=0).max()) for (m, e, l), v in grp.items() if len(v) >= 2}
    moving = {k: round(s * 1000, 3) for k, s in spread.items() if s > 1e-6}
    rep["framing_constant"] = {"groups": len(spread), "groups_camera_moves": len(moving), "worst_mm": sorted(moving.items(), key=lambda kv: -kv[1])[:8]}
    lc, ll = {}, {}
    bym = defaultdict(list)
    for r in R:
        if r["outcome"] is not None:
            bym[r["mid"]].append(r)
    for mid, RR in bym.items():
        y = [r["outcome"] for r in RR]
        c = perm_leak([r["cam"] for r in RR], y); t = perm_leak([[r["frames"]] for r in RR], y)
        if c:
            lc[mid] = c
        if t:
            ll[mid] = t
    rep["camera_guess_outcome"] = {"tested": len(lc), "p_le_0.05": sum(1 for v in lc.values() if v["p"] <= 0.05),
                                   "worst": sorted(lc.items(), key=lambda kv: kv[1]["p"])[:5]}
    rep["length_guess_outcome"] = {"tested": len(ll), "p_le_0.05": sum(1 for v in ll.values() if v["p"] <= 0.05)}
    drops = []
    bymid = defaultdict(list)
    for r in R:
        bymid[r["mid"]].append(r)
    for mid, RR in bymid.items():
        ds = [np.load(r["npz"], allow_pickle=True) for r in RR]
        _, dropped = greedy_unique([d["positions"] for d in ds], [d["names"] for d in ds])
        drops += [(RR[i]["sid"], RR[j]["sid"], nv) for i, j, nv in dropped]
    rep["lookalike_within_task"] = {"pairs": len(drops), "examples": drops[:10]}
    rep["per_mech"] = {"count": dist([len(v) for v in bymid.values()]),
                       "single_outcome_mechs": len([m for m, RR in bymid.items() if len({r["outcome"] for r in RR}) < 2])}
    Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    with open(str(a.out).replace(".json", "_rows.jsonl"), "w") as f:
        for r in R:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({k: rep[k] for k in ("n_videos", "n_mechs", "integrity", "off_table", "visibility", "coplanar_faces", "framing_constant",
                                          "camera_guess_outcome", "length_guess_outcome", "lookalike_within_task", "per_mech")},
                     ensure_ascii=False, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
