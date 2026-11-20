"""Render plan of round 2: candidates of the round-2 expansion -> remove duplicates and look-alikes of the earlier batch
and round 1 -> fill up to a common per-mechanism level -> plan. Runs locally, no simulation.

    python -m chainreaction.sampling.plan_round2 --target 12500 --out data/plans/plan_round2.json

Differences to round 1: cross-batch deduplication (same mechanism, configuration and table tier, and frame-aligned
look-alikes), a water level over the three batches, and framing_prev (the framing of round 1) so that a mechanism
keeps its camera across batches.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def _key(mid, cfg, t):
    return (mid, json.dumps(cfg, sort_keys=True), None if t is None else round(float(t), 6))


def water_level(avail: dict, have: dict, target: int) -> int:
    """Smallest C with sum min(avail_m, max(0, C - have_m)) >= target; if all candidates are not enough, the C that takes all."""
    def tot(c):
        return sum(min(n, max(0, c - have.get(m, 0))) for m, n in avail.items())
    hi = max(n + have.get(m, 0) for m, n in avail.items())
    if tot(hi) <= target:
        return hi
    lo = 0
    while lo < hi:
        mid = (lo + hi) // 2
        if tot(mid) >= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=sorted(glob.glob(str(REPO / "data/expand/round2/*/configs.json"))))
    ap.add_argument("--r1-configs", nargs="+", default=sorted(glob.glob(str(REPO / "data/expand/round1/*/configs.json"))))
    ap.add_argument("--r1-plan", default=str(REPO / "data/plans/plan_round1_dedup.json"))
    ap.add_argument("--v5k-meta", default=str(REPO / "data/batch5k/metadata.jsonl"))
    ap.add_argument("--mids", default=str(REPO / "chainreaction/frozen/sampling/mids_round2.txt"))
    ap.add_argument("--r1-framing", default=str(REPO / "data/plans/round1_framing.json"),
                    help="framing boxes of round 1 from the render meta {mechanism: [{task, bbox, ...}]}")
    ap.add_argument("--target", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from chainreaction.sampling import expand
    from chainreaction.sampling.expand_search import VISUAL_MIN_FRAMES, VISUAL_MIN_MM
    from chainreaction.sim.rollout import _cap_per_mech

    mids = [m.strip() for m in Path(a.mids).read_text().split(",") if m.strip()]
    C = []
    for p in a.configs:
        rows = json.loads(Path(p).read_text())
        print(f"  {p}: {len(rows)} candidates / {len({r['mid'] for r in rows})} mechanisms")
        C.extend(rows)
    dup = [k for k, n in Counter(_key(r["mid"], r["cfg"], r.get("table_mu_r")) for r in C).items() if n > 1]
    assert not dup, f"{len(dup)} duplicate (mechanism, configuration, table tier) after merging; two shards expanded the same mechanism? {dup[:2]}"
    stray = sorted({r["mid"] for r in C} - set(mids))
    assert not stray, f"candidates of mechanisms not in the list: {stray[:5]}"

    v5k = [json.loads(ln) for ln in open(a.v5k_meta)]
    k5k = {_key(r["mechanism"], r["dose"], r.get("table_mu_r")) for r in v5k}
    r1 = json.loads(Path(a.r1_plan).read_text())["items"]
    c1 = {}
    for p in a.r1_configs:
        for r in json.loads(Path(p).read_text()):
            c1[_key(r["mid"], r["cfg"], r.get("table_mu_r"))] = r
    k1 = {_key(it["mid"], it["cfg"], it["table_mu_r"]) for it in r1}
    miss = [k for k in k1 if k not in c1]
    assert not miss, f"{len(miss)} items of the round-1 plan have no trajectory among the round-1 candidates"
    tr1 = defaultdict(list)
    for k in k1:
        tr1[k[0]].append(c1[k])
    have = Counter(r["mechanism"] for r in v5k) + Counter(it["mid"] for it in r1)
    fr = json.loads(Path(a.r1_framing).read_text())
    bad = [m for m, v in fr.items() if len({json.dumps(x["bbox"]) for x in v}) != 1]
    assert not bad, f"round 1 has different framing boxes for the same mechanism in different runs: {bad[:5]}"
    fprev = {m: v[0]["bbox"] for m, v in fr.items()}
    miss = sorted({it["mid"] for it in r1} - set(fprev))
    assert not miss, f"round 1 has no framing box for {len(miss)} mechanisms: {miss[:5]}"

    seen: dict = {}
    rows = []
    for c in sorted(C, key=lambda r: r["mid"]):
        k = seen.get(c["mid"], 0); seen[c["mid"]] = k + 1
        rows.append({"sid": f"{c['mid']}_r2_{k:03d}", "mid": c["mid"], "cfg": c["cfg"], "table_mu_r": c.get("table_mu_r"),
                     "level": c.get("level"), "expect_outcome": c.get("expect"), "outcome_at_expand": c.get("outcome"),
                     "visible_s": c.get("visible_s"), "n_contact_frames": c.get("n_contact_frames"),
                     "claims_ok": c.get("claims_ok"), "traj": c.get("traj")})
    assert max(seen.values()) <= 999, "more than 999 candidates for one mechanism; three-digit ids are not enough"

    drop = Counter(); drop_by = defaultdict(Counter); ok = []
    for r in rows:
        k = _key(r["mid"], r["cfg"], r["table_mu_r"])
        why = ("identical_to_earlier_5k_batch" if k in k5k else "identical_to_round1" if k in k1 else None)
        if why is None:
            for y in tr1.get(r["mid"], ()):
                if expand.visual_distinct([y, r], min_mm=VISUAL_MIN_MM, min_frames=VISUAL_MIN_FRAMES)[1]:
                    why = "lookalike_of_round1"; break
        if why:
            drop[why] += 1; drop_by[r["mid"]][why] += 1
        else:
            ok.append(r)
    avail = Counter(r["mid"] for r in ok)
    print(f"candidates {len(rows)} / {len(seen)} mechanisms; cross-batch deduplication dropped {dict(drop)} -> {len(ok)} / {len(avail)} mechanisms")

    lvl = water_level(dict(avail), dict(have), a.target)
    quota = {m: min(n, max(0, lvl - have.get(m, 0))) for m, n in avail.items()}
    by = defaultdict(list)
    for r in ok:
        by[r["mid"]].append(r)
    keep = []
    for m in sorted(by):
        if quota[m] > 0:
            keep.extend(_cap_per_mech(by[m], quota[m]))
    got = Counter(r["mid"] for r in keep)
    assert all(got[m] == quota[m] for m in quota), "stratified selection does not match the quota"
    print(f"target {a.target} -> water level {lvl} (three batches filled up to {lvl} per mechanism) -> plan {len(keep)} / {len(got)} mechanisms")

    total = {m: have.get(m, 0) + got.get(m, 0) for m in mids}
    newm = [m for m in mids if have.get(m, 0) == 0]
    vis = np.array([r["visible_s"] for r in keep if r.get("visible_s") is not None], float)
    tiers = Counter(r["table_mu_r"] for r in keep)
    rep = {"target": a.target, "water_level": lvl, "n_candidates": len(rows), "cross_batch_dropped": dict(drop),
           "cross_batch_dropped_by_mech": {m: dict(v) for m, v in sorted(drop_by.items())},
           "n_after_dedup": len(ok), "n_plan": len(keep), "n_mechs_in_plan": len(got),
           "no_candidates": sorted(m for m in mids if m not in seen),
           "new_mechs": {"n": len(newm), "in_plan": sum(1 for m in newm if got.get(m)), "videos": sum(got.get(m, 0) for m in newm)},
           "old_mechs_videos": sum(n for m, n in got.items() if m not in set(newm)),
           "per_mech_r2": {"min": min(got.values()), "median": float(np.median(list(got.values()))), "max": max(got.values())},
           "per_mech_total_all_batches": {"min": min(total.values()), "median": float(np.median(list(total.values()))), "max": max(total.values()),
                                          "under_20": sorted((m, n) for m, n in total.items() if n < 20)},
           "grand_total": {"v5k": len(v5k), "r1_plan": len(r1), "r2_plan": len(keep), "sum": len(v5k) + len(r1) + len(keep)},
           "table_tiers": {str(k): v for k, v in sorted(tiers.items(), key=lambda kv: str(kv[0]))},
           "visible_s": ({"p10": float(np.percentile(vis, 10)), "median": float(np.median(vis)), "p90": float(np.percentile(vis, 90)),
                          "share_ge_3s": float((vis >= 3.0).mean())} if vis.size else None),
           "claims_ok": dict(Counter(str(r.get("claims_ok")) for r in keep)),
           "framing_prev": {"mechs_with_r1_box": sum(1 for m in got if m in fprev),
                            "old_mechs_without_box(5k_only)": sorted(m for m in got if have.get(m, 0) and m not in fprev)},
           "single_outcome_mechs": sorted(m for m in got if len({r["outcome_at_expand"] for r in keep if r["mid"] == m}) < 2)}
    out = Path(a.out) if Path(a.out).is_absolute() else REPO / a.out
    items = [{"sid": r["sid"], "mid": r["mid"], "cfg": r["cfg"], "table_mu_r": r["table_mu_r"], "level": r["level"], "expect": r["expect_outcome"]}
             for r in keep]
    out.write_text(json.dumps({"kind": "chainreaction.sideview.plan", "round": 2, "water_level": lvl, "target": a.target,
                               "note": "round-2 expansion candidates (planned per table tier); identical items or look-alikes of the earlier 5k batch / round-1 plan removed; three batches per mechanism filled up to a common water level",
                               "framing_prev": {m: fprev[m] for m in sorted(got) if m in fprev},
                               "items": items}, ensure_ascii=False))
    Path(str(out).replace(".json", "_report.json")).write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps({k: rep[k] for k in ("n_plan", "n_mechs_in_plan", "new_mechs", "old_mechs_videos", "per_mech_r2",
                                          "grand_total", "table_tiers", "visible_s", "claims_ok", "framing_prev")}, ensure_ascii=False))
    print(f"three batches per mechanism {rep['per_mech_total_all_batches']['min']}-{rep['per_mech_total_all_batches']['max']} (median {rep['per_mech_total_all_batches']['median']}); mechanisms without candidates {rep['no_candidates']}; single-outcome mechanisms {len(rep['single_outcome_mechs'])}; plan {out.stat().st_size / 1e6:.1f} MB -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
