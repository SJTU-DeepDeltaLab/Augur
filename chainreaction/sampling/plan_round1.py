"""Merge the candidates of the expansion shards (configs.json) into one render plan (round 1). Runs locally.

    python -m chainreaction.sampling.plan_round1 --configs a/configs.json b/configs.json ... --target 30000 --out <plan.json>

Merges and numbers scenes (<mechanism>_d<three digits>, in the original candidate order = decision-axis scan order;
ids never change between batches), caps per mechanism with stratification (outcome x level x table tier) and records
the plan.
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


def cap_for(counts: dict, target: int) -> int:
    """Smallest cap with sum min(n, cap) >= target; if there are not enough candidates, the largest n (no cap)."""
    ns = sorted(counts.values())
    if sum(ns) <= target:
        return max(ns) if ns else 0
    lo, hi = 1, max(ns)
    while lo < hi:
        mid = (lo + hi) // 2
        if sum(min(n, mid) for n in ns) >= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--target", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", help="only these mechanisms (comma separated); empty = all")
    a = ap.parse_args()
    from chainreaction.sim.rollout import _cap_per_mech

    C = []
    for p in a.configs:
        rows = json.loads(Path(p).read_text())
        print(f"  {p}: {len(rows)} candidates / {len({r['mid'] for r in rows})} mechanisms")
        C.extend(rows)
    dup = [m for m, n in Counter((r["mid"], json.dumps(r["cfg"], sort_keys=True), r.get("table_mu_r")) for r in C).items() if n > 1]
    assert not dup, f"{len(dup)} duplicate (mechanism, configuration, table tier) after merging; two shards expanded the same mechanism? {dup[:2]}"
    if a.only:
        want = {x.strip() for x in a.only.split(",") if x.strip()}
        C = [r for r in C if r["mid"] in want]
    seen: dict = {}; rows = []
    for c in sorted(C, key=lambda r: r["mid"]):
        k = seen.get(c["mid"], 0); seen[c["mid"]] = k + 1
        rows.append({"sid": f"{c['mid']}_d{k:03d}", "mid": c["mid"], "cfg": c["cfg"], "table_mu_r": c.get("table_mu_r"),
                     "level": c.get("level"), "expect_outcome": c.get("expect"), "outcome_at_expand": c.get("outcome"),
                     "visible_s": c.get("visible_s"), "n_contact_frames": c.get("n_contact_frames")})
    cap = cap_for(seen, a.target)
    keep = _cap_per_mech(rows, cap)
    print(f"candidates {len(rows)} / {len(seen)} mechanisms; target {a.target} -> cap {cap} per mechanism -> plan {len(keep)}")

    by = defaultdict(list)
    for r in keep:
        by[r["mid"]].append(r)
    vis = np.array([r["visible_s"] for r in keep if r.get("visible_s") is not None], float)
    tiers = Counter(r["table_mu_r"] for r in keep)
    rep = {"target": a.target, "cap": cap, "n_candidates": len(rows), "n_plan": len(keep), "n_mechs": len(by),
           "per_mech": {"min": min(map(len, by.values())), "median": float(np.median([len(v) for v in by.values()])), "max": max(map(len, by.values()))},
           "mechs_under_10": sorted(m for m, v in by.items() if len(v) < 10),
           "table_tiers": {str(k): v for k, v in sorted(tiers.items(), key=lambda kv: str(kv[0]))},
           "visible_s": ({"p10": float(np.percentile(vis, 10)), "median": float(np.median(vis)), "p90": float(np.percentile(vis, 90)),
                          "share_ge_3s": float((vis >= 3.0).mean())} if vis.size else None),
           "visible_s_by_tier": {str(t): float(np.median([r["visible_s"] for r in keep if r["table_mu_r"] == t and r.get("visible_s") is not None] or [np.nan]))
                                 for t in tiers},
           "single_outcome_mechs": sorted(m for m, v in by.items() if len({r["outcome_at_expand"] for r in v}) < 2)}
    out = Path(a.out) if Path(a.out).is_absolute() else REPO / a.out
    items = [{"sid": r["sid"], "mid": r["mid"], "cfg": r["cfg"], "table_mu_r": r["table_mu_r"], "level": r["level"], "expect": r["expect_outcome"]}
             for r in keep]
    out.write_text(json.dumps({"kind": "chainreaction.sideview.plan", "cap": cap, "target": a.target, "items": items}, ensure_ascii=False))
    Path(str(out).replace(".json", "_report.json")).write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps({k: rep[k] for k in ("n_plan", "n_mechs", "per_mech", "table_tiers", "visible_s", "visible_s_by_tier")}, ensure_ascii=False))
    print(f"single-outcome mechanisms {len(rep['single_outcome_mechs'])}; mechanisms with fewer than 10 items {len(rep['mechs_under_10'])}; plan {out.stat().st_size / 1e6:.1f} MB -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
