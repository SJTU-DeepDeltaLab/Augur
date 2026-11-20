"""Batch expansion on one machine (shards): take this shard's mechanisms and run the expansion driver.

    python -m chainreaction.sampling.expand_batch --mids @chainreaction/frozen/sampling/mids_round2.txt \\
        --weights 0:1 --shard 0 --per-mech 60 --seconds 7.0 --levels 0.004,0.010,0.024,0.038 --runner boundary --out outputs

Criteria (gates, deduplication, quotas) are those of expand_run / expand_search and expand_driver. This module only
assigns mechanisms to shards, sets the output root and the number of processes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mids", required=True, help="comma-separated mechanism ids, or @file (relative to the release root)")
    ap.add_argument("--shards", default="", help="list of active shards (comma separated); shards not in the list do nothing")
    ap.add_argument("--total", type=int, default=0, help="target total for this shard's mechanisms; 0 = --per-mech x number of mechanisms")
    ap.add_argument("--per-mech", type=int, default=45, help="average configurations per mechanism (times the number of table tiers = candidates)")
    ap.add_argument("--weights", default="", help="split by compute: '0:53,1:11,2:11' (shard:processes); mechanisms are assigned greedily by weight")
    ap.add_argument("--levels", default="0.004,0.010,0.024,0.038", help="table rolling-friction tiers (each tier has its table look: hardwood / billiard cloth / anti-slip tiles / asphalt)")
    ap.add_argument("--seconds", type=float, default=7.0)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--runner", default="basic", choices=["basic", "boundary"], help="boundary = per-tier planning with leaving the table as a boundary (expand_search); basic = expand_run")
    ap.add_argument("--reuse-from", default="", help="earlier output directories (comma separated): scans / plans / chunk receipts in <dir>/expand/_single are copied first")
    ap.add_argument("--shard", default="0", help="shard of this machine")
    ap.add_argument("--out", default="outputs", help="output root")
    ap.add_argument("--workers", type=int, default=0, help="parallel processes; 0 = number of CPUs - 2")
    a = ap.parse_args()
    mids = (REPO / a.mids[1:]).read_text().strip().split(",") if a.mids.startswith("@") else a.mids.split(",")
    mids = [m.strip() for m in mids if m.strip()]
    me = a.shard
    if a.weights:
        wt = {k.strip(): float(v) for k, v in (x.split(":") for x in a.weights.split(",") if x.strip())}
        if me not in wt:
            print(f"[expand] shard {me} is not in the weight table {sorted(wt)}; nothing to do", flush=True); return 0
        load = {k: 0.0 for k in wt}; mine = []
        for m in mids:
            k = min(sorted(load), key=lambda z: load[z] / wt[z])
            load[k] += 1.0
            if k == me:
                mine.append(m)
        mids = mine
    elif a.shards:
        names = [x.strip() for x in a.shards.split(",") if x.strip()]
        if me not in names:
            print(f"[expand] shard {me} is not in the list {names}; nothing to do", flush=True); return 0
        mids = mids[names.index(me)::len(names)]
    out = Path(a.out) / "expand"
    out.mkdir(parents=True, exist_ok=True)
    n_reuse = 0
    for tid in (x.strip() for x in a.reuse_from.split(",") if x.strip()):
        old = Path(tid) / "expand" / "_single"
        if old.is_dir():
            (out / "_single").mkdir(exist_ok=True)
            for f in old.glob("*.json"):
                d = out / "_single" / f.name
                if not d.exists():
                    d.write_bytes(f.read_bytes()); n_reuse += 1
        print(f"[expand] re-using scans / plans / chunk receipts of {tid}: {old} {'missing' if not old.is_dir() else ''} copied {n_reuse} files", flush=True)
    os.environ["CHAINREACTION_EXPAND_OUT"] = str(out)
    os.environ["CHAINREACTION_PY_BIN"] = sys.executable
    os.environ["CHAINREACTION_TABLE_MU_R_LEVELS"] = a.levels
    os.environ.setdefault("CHAINREACTION_PER_CHUNK", "48")
    if a.runner == "boundary":
        os.environ["CHAINREACTION_EXPAND_RUN_MOD"] = "chainreaction.sampling.expand_search"
    total = a.total or a.per_mech * max(len(mids), 1)
    workers = a.workers or max(1, int(float(os.cpu_count() or 2) - 2))
    cpu = next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")), "?")
    print(f"[expand] shard {me}: {len(mids)} mechanisms, {workers} processes, {a.seconds}s per simulation, output -> {out}", flush=True)
    print(f"[expand] CPU = {cpu}", flush=True)
    (out / "_host.json").write_text(json.dumps({"shard": me, "cpu": cpu, "mids": mids, "levels": a.levels,
                                                "seconds": a.seconds, "per_mech": a.per_mech, "total": total, "runner": a.runner}, ensure_ascii=False))
    sys.argv = ["expand_driver", "--workers", str(workers), "--total", str(total), "--seconds", str(a.seconds),
                "--rounds", str(a.rounds), "--only", ",".join(mids)]
    from chainreaction.sampling import expand_driver
    return int(expand_driver.main() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
