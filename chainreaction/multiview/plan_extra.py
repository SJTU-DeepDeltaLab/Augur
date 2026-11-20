"""Extra views for dropped canonical views.

The kept canonical side views get the same visibility check (render_rollout.py --vis_only; excess over the floor 0.2,
absolute 0.6). Canonical views that fail are removed from the dataset (train / val / test alike), and their
configurations get one extra new view each, the (nv+1)-th (nv = number of new views of this configuration in the main
plan). Candidate order as in the main plan: the preferred camera is the (nv+1)-th of the shuffled pool order (different
from the existing views' preferences), the fallback is the rest.

    python -m chainreaction.multiview.plan_extra --vis <canonical visibility result> --plan data/plans/plan_multiview.json \\
        --pool chainreaction/frozen/multiview/cam_pool.json --out data/plans/plan_multiview_extra.json --drop-out <drops.json>
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from chainreaction.multiview.plan import rng_of  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vis", required=True, help="canonical visibility results {sid: {excess_max, occ_max, ...}}")
    ap.add_argument("--plan", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--drop-out", required=True)
    ap.add_argument("--max-excess", type=float, default=0.2)
    ap.add_argument("--max-abs", type=float, default=0.6)
    a = ap.parse_args()
    vis = json.loads(Path(a.vis).read_text())
    plan = json.loads(Path(a.plan).read_text())
    pool = json.loads(Path(a.pool).read_text())["pool"]
    keep = plan["keep_orig"]
    miss = [s for s in keep if s not in vis or vis[s].get("error")]
    if miss:
        raise SystemExit(f"{len(miss)} canonical views have no visibility result (e.g. {miss[:3]})")
    drop = [s for s in keep if vis[s]["excess_max"] > a.max_excess or vis[s]["occ_max"] > a.max_abs]
    by_orig = {}
    for it in plan["items"]:
        by_orig.setdefault(it["orig"], []).append(it)
    items = []
    for s in drop:
        its = by_orig[s]
        nv = len(its)
        it0 = its[0]
        pm = pool[it0["mid"]]
        n = len(pm["cands"])
        A = list(pm["pass"])
        B = [c for c in range(n) if c not in A and pm["mean_excess"][c] <= 0.2 and pm["mean_abs"][c] <= 0.6]
        C = sorted((c for c in range(n) if c not in A and c not in B), key=lambda c: (pm["mean_excess"][c], c))
        g = rng_of(s, "order")                                           # the same shuffle as the main plan (A first, then B)
        A = [A[i] for i in g.permutation(len(A))]
        B = [B[i] for i in g.permutation(len(B))]
        base = A + B + C
        firsts = base[: nv + 1]
        assert [x["order"][0] for x in sorted(its, key=lambda x: x["sid"])] == firsts[:nv], f"{s}: the preferred camera of the main plan does not match the recomputed one"
        items.append({"sid": f"{s}__v{nv + 1}", "orig": s, "mid": it0["mid"], "frames": it0["frames"], "split": it0["split"],
                      "motion_axis_deg": it0["motion_axis_deg"], "order": [firsts[nv]] + [c for c in base if c not in firsts]})
    summ = {"orig_checked": len(keep), "orig_drop": len(drop), "orig_drop_by_split": dict(Counter(it["split"] for it in items)),
            "extra_views": len(items), "extra_frames": sum(int(it["frames"]) for it in items),
            "thresholds": {"max_excess": a.max_excess, "max_abs": a.max_abs}}
    Path(a.drop_out).write_text(json.dumps({"summary": summ, "drop": {s: {k: vis[s].get(k) for k in ("excess_max", "occ_max", "floor_clip")}
                                                                      for s in drop}}, ensure_ascii=False))
    Path(a.out).write_text(json.dumps({"summary": summ, "keep_orig": [], "items": items}, ensure_ascii=False))
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
