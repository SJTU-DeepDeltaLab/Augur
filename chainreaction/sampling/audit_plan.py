"""Full QA of the rendered side-view items (small files: npz / render.json / spec / meta): completeness (one video per
planned sid; npz frames = render.json frames; resolution), objects leaving the table or the frame, motion share and
still tail, constant framing per mechanism, camera-only and clip-length-only outcome leak tests, frame-aligned
look-alikes (the drop list feeds the side-view plan).

    python -m chainreaction.sampling.audit_plan --out data/audit/audit_report.json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
FPS = 24
MOVE_MM = 2.0
W, H = 1280, 720


def motion_mask(P, Q, cs):
    """(T-1, N) booleans: from this frame to the next the object translates or rotates (as arc length) by more than 2 mm."""
    if len(P) < 2:
        return np.zeros((0, P.shape[1]), bool)
    dp = np.linalg.norm(np.diff(P, axis=0), axis=-1)
    dot = np.clip(np.abs(np.sum(Q[1:] * Q[:-1], axis=-1)), 0.0, 1.0)
    dq = 2.0 * np.arccos(dot) * (np.asarray(cs, float)[None, :] / 2.0)
    return (dp > MOVE_MM / 1000.0) | (dq > MOVE_MM / 1000.0)


def motion_stats(d):
    P = np.asarray(d["positions"], float); Q = np.asarray(d["quaternions"], float)
    cs = np.asarray(d["char_size"], float).reshape(-1)
    T = len(P)
    mv = motion_mask(P, Q, cs)
    onset = np.array([int(np.argmax(mv[:, i])) if mv[:, i].any() else 10 ** 9 for i in range(mv.shape[1])])
    trig = int(np.argmin(onset)) if len(onset) else -1
    others = [i for i in range(mv.shape[1]) if i != trig]
    anyf = mv.any(axis=1) if mv.size else np.zeros(0, bool)
    ntf = mv[:, others].any(axis=1) if (mv.size and others) else np.zeros(max(T - 1, 0), bool)
    last = int(np.nonzero(anyf)[0][-1]) + 1 if anyf.any() else 0
    return {"frames": T, "video_s": T / FPS, "move_s": float(anyf.sum()) / FPS, "move_nontrig_s": float(ntf.sum()) / FPS,
            "last_move_s": last / FPS, "tail_still_s": (T - 1 - last) / FPS, "n_moved": int((onset < 10 ** 9).sum()),
            "n_bodies": int(P.shape[1]), "trigger": str(np.asarray(d["names"])[trig]) if trig >= 0 else None}


def off_table(d):
    P = np.asarray(d["positions"], float)
    cx, cy = [float(v) for v in np.asarray(d["table_center"]).reshape(-1)[:2]]
    sx, sy = [float(v) for v in np.asarray(d["table_xy"]).reshape(-1)[:2]]
    top = float(d["table_top_z"])
    ex = np.maximum(np.abs(P[..., 0] - cx) - sx / 2, np.abs(P[..., 1] - cy) - sy / 2)
    below = P[..., 2] < top - 0.02
    return {"off_edge": bool((ex > 0).any()), "fell": bool(below.any()), "min_edge_margin_m": float(-ex.max()) if ex.size else None}


def pixel_stats(rj):
    tr = (rj.get("tracks_2d") or {}).get("per_object") or {}
    first, out_any, touch_any = [], False, False
    for name, seq in tr.items():
        a = np.asarray(seq, float)
        if a.ndim != 2 or len(a) == 0:
            continue
        x0, y0, x1, y1 = a[0, :4]
        first.append(math.sqrt(max(x1 - x0, 0) * W * max(y1 - y0, 0) * H))
        out_any |= bool(((a[:, 0] < -1e-3) | (a[:, 1] < -1e-3) | (a[:, 2] > 1 + 1e-3) | (a[:, 3] > 1 + 1e-3)).any())
        touch_any |= bool(((a[:, 0] <= 1e-3) | (a[:, 1] <= 1e-3) | (a[:, 2] >= 1 - 1e-3) | (a[:, 3] >= 1 - 1e-3)).any())
    return {"min_obj_px": float(min(first)) if first else None, "out_of_frame": out_any, "touches_border": touch_any}


def cam_center(rj):
    E = np.asarray(rj["camera"]["extrinsics_world_to_camera"], float)
    R, t = E[:3, :3], E[:3, 3]
    return (-R.T @ t).tolist()


def perm_leak(X, y, n_perm=200, seed=0):
    """Leave-one-out 1-NN accuracy of guessing the outcome, and its p value under label permutations."""
    X = np.asarray(X, float); y = np.asarray(y)
    n = len(y)
    if n < 8 or len(set(y.tolist())) < 2:
        return None
    Dm = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
    np.fill_diagonal(Dm, np.inf)
    nn = np.argmin(Dm, axis=1)
    acc = float((y[nn] == y).mean())
    g = np.random.default_rng(seed)
    null = np.array([float((yp[nn] == yp).mean()) for yp in (g.permutation(y) for _ in range(n_perm))])
    return {"acc": acc, "p": float((1 + (null >= acc).sum()) / (1 + n_perm)), "n": n}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(REPO / "outputs/sideview"))
    ap.add_argument("--r1-plan", default=str(REPO / "data/plans/plan_round1_dedup.json"))
    ap.add_argument("--r2-plan", default=str(REPO / "data/plans/plan_round2.json"))
    ap.add_argument("--v5k", default=str(REPO / "data/batch5k"))
    ap.add_argument("--mids", default=str(REPO / "chainreaction/frozen/sampling/mids_round2.txt"))
    ap.add_argument("--out", default=str(REPO / "data/audit/audit_report.json"))
    a = ap.parse_args()
    from chainreaction.sim.coplanar_faces import check_spec
    from chainreaction.sim.lookalike import greedy_unique
    cache = Path(a.cache)
    r1 = json.loads(Path(a.r1_plan).read_text())["items"]; r2 = json.loads(Path(a.r2_plan).read_text())["items"]
    plan = {it["sid"]: dict(it, rnd=1) for it in r1}; plan.update({it["sid"]: dict(it, rnd=2) for it in r2})
    mids_all = [m.strip() for m in Path(a.mids).read_text().split(",") if m.strip()]

    loc, meta = defaultdict(list), {}
    for sd in sorted(p for p in cache.iterdir() if p.is_dir()):
        for td in sorted(sd.glob("task_*")):
            tid = td.name[5:]
            for f in td.glob("videos/*/*.npz"):
                loc[f.stem].append({"task": tid, "shard": sd.name, "dir": f.parent})
            for m in td.glob("meta/*.json"):
                meta[(tid, m.stem)] = json.loads(m.read_text())
    outc = {}
    for (tid, mid), m in sorted(meta.items()):
        for it in m.get("items", []):
            outc[it["sid"]] = it.get("outcome")
    rep = {"counts": {}, "integrity": {}, "off_table": {}, "motion": {}, "diversity": {}, "visibility": {}, "old_mistakes": {}, "lookalike": {}}
    multi = {s: v for s, v in loc.items() if len(v) > 1}
    stray = sorted(s for s in loc if s not in plan)
    have = {1: [s for s in loc if plan.get(s, {}).get("rnd") == 1], 2: [s for s in loc if plan.get(s, {}).get("rnd") == 2]}
    rep["counts"] = {"r1_plan": len(r1), "r1_rendered": len(have[1]), "r2_plan": len(r2), "r2_rendered_so_far": len(have[2]),
                     "sid_in_multiple_dirs": len(multi), "stray_not_in_plan": len(stray)}
    print(f"[audit] round 1 rendered {len(have[1])}/{len(r1)}, round 2 {len(have[2])}/{len(r2)}; duplicates {len(multi)}, not in plan {len(stray)}", flush=True)

    rows = {}
    bad_int = Counter(); ex_int = defaultdict(list)
    for k, sid in enumerate(sorted(have[1] + have[2])):
        L = loc[sid][0]; dd = L["dir"]
        try:
            d = np.load(dd / f"{sid}.npz", allow_pickle=True)
            rj = json.loads((dd / f"{sid}__render.json").read_text()); sp = json.loads((dd / f"{sid}__spec.json").read_text())
        except Exception as exc:                               # noqa: BLE001
            bad_int["unreadable"] += 1; ex_int["unreadable"].append(f"{sid}: {type(exc).__name__}"); continue
        T = len(d["positions"])
        if int(rj.get("frames", -1)) != T:
            bad_int["npz frames != render.json frames"] += 1; ex_int["frame_count_mismatch"].append(sid)
        if list(rj.get("resolution", [])) != [W, H]:
            bad_int["resolution is not 1280x720"] += 1; ex_int["resolution"].append(sid)
        cam = sp.get("camera", {}); bg = sp.get("background", {}); wb = sp.get("workbench", {})
        pats = [str((o.get("material") or {}).get("pattern")) for o in sp.get("objects", []) if o.get("shape") in ("sphere", "cylinder")]
        r = {"sid": sid, "mid": plan[sid]["mid"], "rnd": plan[sid]["rnd"], "task": L["task"], "tier": plan[sid].get("table_mu_r"),
             "outcome": outc.get(sid), **motion_stats(d), **off_table(d), **pixel_stats(rj),
             "cam": cam_center(rj), "elev": cam.get("elevation_deg"), "lens": cam.get("lens_mm"), "az_mode": cam.get("azimuth_mode"),
             "hdri": bg.get("hdri"), "wall": json.dumps(bg.get("wall_material"), sort_keys=True), "table_tex": (wb.get("material") or {}).get("pbr_set"),
             "patterns": pats, "names": [str(x) for x in d["names"]],
             "coplanar": sorted({f"{x}|{y}" for x, y, _ in check_spec(sp)})}
        rows[sid] = r
        if (k + 1) % 3000 == 0:
            print(f"[audit] measured {k + 1} items", flush=True)
    rep["integrity"] = {"problems": dict(bad_int), "examples": {k: v[:5] for k, v in ex_int.items()},
                        "multi_dir_examples": dict(list(multi.items())[:3]) and {s: [x["task"] for x in v] for s, v in list(multi.items())[:5]},
                        "missing_r1": len(r1) - len(have[1])}

    def dist(v):
        v = np.asarray([x for x in v if x is not None], float)
        return None if v.size == 0 else {"n": int(v.size), "p10": round(float(np.percentile(v, 10)), 3), "median": round(float(np.median(v)), 3),
                                           "p90": round(float(np.percentile(v, 90)), 3), "mean": round(float(v.mean()), 3)}

    for rnd in (1, 2):
        R = [r for r in rows.values() if r["rnd"] == rnd]
        rep["off_table"][f"r{rnd}"] = {"n": len(R), "off_edge": sum(r["off_edge"] for r in R), "fell": sum(r["fell"] for r in R),
                                       "examples": [r["sid"] for r in R if r["off_edge"] or r["fell"]][:10],
                                       "min_edge_margin_m": dist([r["min_edge_margin_m"] for r in R])}

    v5 = [json.loads(ln) for ln in open(Path(a.v5k) / "metadata.jsonl")]
    m5 = []
    for it in v5:
        f = Path(a.v5k) / "rollouts" / f"{it['sid']}.npz"
        if f.exists():
            d = np.load(f, allow_pickle=True)
            m5.append({"sid": it["sid"], "mid": it["mechanism"], **motion_stats(d)})
    for name, R in (("v5k", m5), ("r1", [r for r in rows.values() if r["rnd"] == 1]), ("r2_so_far", [r for r in rows.values() if r["rnd"] == 2])):
        rep["motion"][name] = {k: dist([r[k] for r in R]) for k in ("video_s", "move_s", "move_nontrig_s", "tail_still_s")}
        mv = np.asarray([r["move_s"] for r in R], float)
        rep["motion"][name]["share_move_ge"] = {f"{t}s": round(float((mv >= t).mean()), 3) for t in (2, 3, 4, 5)} if mv.size else None
        rep["motion"][name]["share_nontrig_zero"] = round(float(np.mean([r["move_nontrig_s"] == 0 for r in R])), 3) if R else None
    print(f"[audit] motion: {json.dumps({k: v['move_s'] for k, v in rep['motion'].items()}, ensure_ascii=False)}", flush=True)

    c5 = Counter(it["mechanism"] for it in v5); c1 = Counter(it["mid"] for it in r1); c2 = Counter(it["mid"] for it in r2)
    tot = {m: c5[m] + c1[m] + c2[m] for m in mids_all}
    oc = defaultdict(Counter)
    for r in rows.values():
        if r["outcome"] is not None:
            oc[r["mid"]][r["outcome"]] += 1
    single = sorted(m for m, c in oc.items() if len(c) < 2)
    maxshare = [max(c.values()) / sum(c.values()) for c in oc.values() if sum(c.values()) >= 10]
    R1 = [r for r in rows.values() if r["rnd"] == 1]
    rep["diversity"] = {"mechanisms_total": len(mids_all), "mechs_with_videos": sum(1 for v in tot.values() if v > 0),
                        "per_mech_total": dist(list(tot.values())), "mechs_total_lt20": sorted((m, n) for m, n in tot.items() if n < 20),
                        "rendered_single_outcome_mechs": single, "rendered_outcome_max_share": dist(maxshare),
                        "tier": dict(Counter(str(r["tier"]) for r in rows.values())), "table_tex": dict(Counter(r["table_tex"] for r in rows.values())),
                        "hdri": dict(Counter(r["hdri"] for r in rows.values())), "wall_kinds": len(Counter(r["wall"] for r in rows.values())),
                        "elev": dict(Counter(r["elev"] for r in rows.values())), "lens": dict(Counter(r["lens"] for r in rows.values())),
                        "n_bodies": dict(Counter(r["n_bodies"] for r in rows.values()))}

    for rnd in (1, 2):
        R = [r for r in rows.values() if r["rnd"] == rnd]
        px = [r["min_obj_px"] for r in R]
        rep["visibility"][f"r{rnd}"] = {"min_obj_px": dist(px), "lt20px": sum(1 for p in px if p is not None and p < 20),
                                        "lt20_examples": [r["sid"] for r in R if r["min_obj_px"] is not None and r["min_obj_px"] < 20][:10],
                                        "out_of_frame": sum(r["out_of_frame"] for r in R), "touches_border": sum(r["touches_border"] for r in R),
                                        "out_examples": [r["sid"] for r in R if r["out_of_frame"]][:10]}

    pat = Counter(p for r in rows.values() for p in r["patterns"])
    azm = Counter(r["az_mode"] for r in rows.values())
    cop = Counter(r["mid"] for r in rows.values() if r["coplanar"])
    rep["coplanar_faces"] = {"videos": sum(cop.values()), "mechs": len(cop), "by_mech": dict(sorted(cop.items())),
                             "pairs": dict(Counter(p for r in rows.values() for p in r["coplanar"]))}
    leak_cam, leak_len = {}, {}
    by = defaultdict(list)
    for r in rows.values():
        if r["outcome"] is not None:
            by[(r["rnd"], r["mid"])].append(r)
    for (rnd, mid), R in by.items():
        y = [r["outcome"] for r in R]
        lc = perm_leak([r["cam"] for r in R], y)
        ll = perm_leak([[r["frames"]] for r in R], y)
        if lc:
            leak_cam[f"r{rnd}:{mid}"] = lc
        if ll:
            leak_len[f"r{rnd}:{mid}"] = ll
    rep["old_mistakes"] = {"roll_patterns": dict(pat), "azimuth_modes": dict(azm),
                           "camera_guess_outcome": {"tested": len(leak_cam), "p_le_0.05": sum(1 for v in leak_cam.values() if v["p"] <= 0.05),
                                                    "worst": sorted(leak_cam.items(), key=lambda kv: kv[1]["p"])[:8]},
                           "length_guess_outcome": {"tested": len(leak_len), "p_le_0.05": sum(1 for v in leak_len.values() if v["p"] <= 0.05),
                                                    "worst": sorted(leak_len.items(), key=lambda kv: kv[1]["p"])[:8]}}
    print(f"[audit] camera predicts the outcome (p<=0.05): {rep['old_mistakes']['camera_guess_outcome']['p_le_0.05']}/{len(leak_cam)}; clip length predicts the outcome: {rep['old_mistakes']['length_guess_outcome']['p_le_0.05']}/{len(leak_len)}", flush=True)

    v5by = defaultdict(list)
    for it in v5:
        v5by[it["mechanism"]].append(it["sid"])
    seq = defaultdict(list)
    for mid in sorted(set(v5by) | {r["mid"] for r in rows.values()}):
        seq[mid] += [("5k", s, Path(a.v5k) / "rollouts" / f"{s}.npz") for s in sorted(v5by.get(mid, []))]
        for rnd in (1, 2):
            seq[mid] += [(f"r{rnd}", r["sid"], loc[r["sid"]][0]["dir"] / f"{r['sid']}.npz")
                         for r in sorted((r for r in rows.values() if r["mid"] == mid and r["rnd"] == rnd), key=lambda r: r["sid"])]
    kept_n, drop_n, drop_by, skipped, examples = Counter(), Counter(), Counter(), [], []
    drop_sids = []
    for mid, S in sorted(seq.items()):
        S = [x for x in S if x[2].exists()]
        if not S:
            continue
        ds = [np.load(x[2], allow_pickle=True) for x in S]
        kept, dropped = greedy_unique([d["positions"] for d in ds], [d["names"] for d in ds])
        for i in kept:
            kept_n[S[i][0]] += 1
        for i, j, nv in dropped:
            drop_n[S[i][0]] += 1; drop_by[f"{S[i][0]}->{S[j][0]}"] += 1; drop_sids.append(S[i][1])
            if len(examples) < 12:
                examples.append((mid, S[i][1], S[j][1], nv))
    rep["lookalike"] = {"kept": dict(kept_n), "dropped": dict(drop_n), "dropped_matched_to": dict(drop_by),
                        "examples (mid, dropped, kept look-alike, frames with >= 30 mm difference)": examples, "skipped_mechs": skipped}
    Path(str(a.out).replace(".json", "_lookalike_drop.txt")).write_text("\n".join(drop_sids))
    print(f"[audit] look-alikes (frame-aligned, greedy 5k -> round 1 -> round 2): kept {dict(kept_n)}, dropped {dict(drop_n)}, matched with {dict(drop_by)}", flush=True)

    Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    rows_p = Path(str(a.out).replace(".json", "_rows.jsonl"))
    with open(rows_p, "w") as f:
        for r in rows.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[audit] report -> {a.out}; rows -> {rows_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
