"""Measure the keep rate of the top-up batch (r3): sample r3 candidates of older mechanisms, run the final-round
simulation locally (chainreaction.sim.rollout.roll) and test whether they look like the kept items of the mechanism
(frame-aligned criterion, chainreaction/sim/lookalike.py). Used to solve the water level of the side-view plan.

    python -m chainreaction.sampling.measure_topup_keep --n 360 --workers 24

Local CPUs give slightly different trajectories than the production CPUs; only the rate is estimated.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
TMP = Path(tempfile.mkdtemp(prefix="r3keep_"))
os.environ["CHAINREACTION_ROLL_DIR"] = str(TMP / "roll"); os.environ["CHAINREACTION_SPEC_DIR"] = str(TMP / "spec")


def _roll(it):
    from chainreaction.sim import rollout
    return rollout.roll((it["sid"], it["mid"], it["cfg"], 7.0, it.get("table_mu_r")))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default=str(REPO / "data/plans/plan_sideview.json"))
    ap.add_argument("--audit", default=str(REPO / "data/audit/audit_report_2026-09-24b.json"))
    ap.add_argument("--n", type=int, default=360)
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    from chainreaction.sim.lookalike import greedy_unique
    items = json.loads(Path(a.plan).read_text())["items"]
    dropped = set(Path(a.audit.replace(".json", "_lookalike_drop.txt")).read_text().split())
    rows = [json.loads(ln) for ln in open(a.audit.replace(".json", "_rows.jsonl"))]
    v5 = defaultdict(list)
    for ln in open(REPO / "data/batch5k/metadata.jsonl"):
        r = json.loads(ln)
        if r["sid"] not in dropped:
            v5[r["mechanism"]].append(REPO / "data/batch5k/rollouts" / f"{r['sid']}.npz")
    r1 = defaultdict(list)
    for r in rows:
        if r["rnd"] == 1 and r["sid"] not in dropped:
            r1[r["mid"]] += glob.glob(str(REPO / f"outputs/sideview/*/videos/{r['mid']}/{r['sid']}.npz"))[:1]
    old = sorted({it["mid"] for it in items if it["batch"] == "r3" and (v5.get(it["mid"]) or r1.get(it["mid"]))})
    pool = [it for it in items if it["batch"] == "r3" and it["mid"] in set(old)]
    random.seed(0); smp = random.sample(pool, min(a.n, len(pool)))
    print(f"[r3keep] {len(pool)} r3 candidates of older mechanisms, simulating {len(smp)}", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        recs = list(ex.map(_roll, smp))
    ok, bad = [], Counter()
    for it, rec in zip(smp, recs):
        if rec.get("error") or rec.get("gate_fail"):
            bad["fails_final_round" if rec.get("gate_fail") else "error"] += 1; continue
        ok.append(it)
    kept, same = 0, 0
    for it in ok:
        refs = [np.load(p, allow_pickle=True) for p in v5.get(it["mid"], []) + r1.get(it["mid"], [])]
        me = np.load(TMP / "roll" / f"{it['sid']}.npz", allow_pickle=True)
        k, d = greedy_unique([x["positions"] for x in refs] + [me["positions"]], [x["names"] for x in refs] + [me["names"]])
        if len(refs) in k:
            kept += 1
        else:
            same += 1
    n = kept + same
    print(json.dumps({"sampled": len(smp), "final_roll_fail": dict(bad), "compared": n, "distinct_from_5k_r1": kept,
                      "lookalike": same, "keep_rate_vs_prev": round(kept / max(n, 1), 4),
                      "keep_rate_incl_roll_fail": round(kept / max(len(smp), 1), 4)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
