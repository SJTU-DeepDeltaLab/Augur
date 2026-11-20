"""Final-round simulation of a render plan on one machine (Genesis, CPU, float64, dt = 1/4800 s).

    python -m chainreaction.simulate --plan chainreaction/frozen/examples/plan_example.json --out outputs/sim
    python -m chainreaction.simulate --plan chainreaction/frozen/sideview/scenes.json.gz --out outputs/sim --shard 0 --num-shards 4

The frozen scene list (chainreaction/frozen/sideview/scenes.json.gz) holds the simulation inputs of all 36,309
delivered side-view scenes; plans may be plain or gzip-compressed JSON.

Every plan item {sid, mid, cfg, table_mu_r, ...} is simulated for --seconds (default 7.0 s) by
chainreaction.sim.rollout.roll: build the scene of mechanism `mid` with parameters `cfg`, step Genesis, cut the clip
(last visible motion + 0.3 s, at least 1.2 s), keep the full 7 s trajectory, run the gates and the per-mechanism
outcome classifier. Items are simulated in chunks of 12, one subprocess per chunk (chainreaction/sim/roll_chunk.py),
because Genesis occasionally crashes with a segmentation fault; a crashed chunk is retried once.

Outputs (in --out):
    rollouts/<sid>.npz         clip-aligned trajectory + full_positions / full_quaternions (see docs/DATASET.md)
    receipts.jsonl             one record per item: outcome, t_main, frames, gate_fail, error, trajectory bounding boxes
    chunks/                    per-chunk inputs and receipts (re-used on restart)

Sharding: mechanisms are distributed over --num-shards shards with the same greedy rule as the side-view render
driver (largest mechanisms first, each to the least-loaded shard); run one process per shard.

Trajectories depend on the CPU model (JIT-compiled kernels). The dataset was simulated on Intel Xeon Platinum 8378A;
other CPUs can give slightly different trajectories near outcome boundaries. Thread counts are pinned to 1 (as in
production) so that results do not depend on reduction order.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CHUNK = 12
SINGLE_THREAD = ("QD_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def shard_mechanisms(by: dict, shards: list, weights: dict) -> dict:
    """Same greedy assignment as the side-view render driver: by expected work, largest first."""
    load = {k: 0.0 for k in shards}
    out = {k: [] for k in shards}
    for mid in sorted(by, key=lambda m: (-sum(float(it.get("w", 1.0)) for it in by[m]), m)):
        k = min(sorted(load), key=lambda z: load[z] / weights[z])
        load[k] += sum(float(it.get("w", 1.0)) for it in by[mid])
        out[k].append(mid)
    return {k: sorted(v) for k, v in out.items()}


def sim_env() -> dict:
    env = dict(os.environ)
    for k in SINGLE_THREAD:
        env[k] = "1"
    env["PYTHONPATH"] = str(REPO) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--plan", required=True, help="plan JSON {'items': [{sid, mid, cfg, table_mu_r, ...}]}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=7.0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--mids", default="", help="only these mechanisms (comma separated)")
    ap.add_argument("--limit-per-mech", type=int, default=0, help="smoke runs: only the first N items per mechanism")
    ap.add_argument("--workers", type=int, default=0, help="parallel chunk processes; 0 = number of CPUs - 2")
    ap.add_argument("--timeout-per-item", type=float, default=240.0, help="seconds per item before a chunk is killed")
    a = ap.parse_args()

    raw = Path(a.plan).read_bytes()
    plan = json.loads(gzip.decompress(raw) if a.plan.endswith(".gz") else raw)
    by: dict = {}
    for it in plan["items"]:
        by.setdefault(it["mid"], []).append(it)
    if a.mids:
        keep = {m.strip() for m in a.mids.split(",") if m.strip()}
        by = {m: v for m, v in by.items() if m in keep}
    shards = [str(i) for i in range(a.num_shards)]
    mine = shard_mechanisms(by, shards, {k: 1.0 for k in shards})[str(a.shard)]
    if a.limit_per_mech:
        by = {m: by[m][:a.limit_per_mech] for m in mine}
    out = Path(a.out)
    rolls, cdir = out / "rollouts", out / "chunks"
    rolls.mkdir(parents=True, exist_ok=True)
    cdir.mkdir(parents=True, exist_ok=True)
    env = sim_env()
    env["CHAINREACTION_ROLL_DIR"] = str(rolls.resolve())
    workers = a.workers or max(1, (os.cpu_count() or 4) - 2)
    chunks = [(mid, ci // CHUNK, by[mid][ci:ci + CHUNK]) for mid in mine for ci in range(0, len(by[mid]), CHUNK)]
    n_items = sum(len(c[2]) for c in chunks)
    print(f"[simulate] shard {a.shard}/{a.num_shards}: {len(mine)} mechanisms, {n_items} items, {len(chunks)} chunks, "
          f"{workers} workers, {a.seconds} s per item", flush=True)
    recs: dict = {}
    running: dict = {}
    tries: dict = {}
    i = 0
    t0 = time.time()
    while i < len(chunks) or running:
        while len(running) < workers and i < len(chunks):
            mid, ci, its = chunks[i]
            i += 1
            pi, po = cdir / f"{mid}_{ci}.in.json", cdir / f"{mid}_{ci}.out.json"
            if po.exists() and pi.exists() and pi.read_text() == json.dumps(its) \
                    and all((rolls / f"{it['sid']}.npz").exists() for it in its):
                for r in json.loads(po.read_text()):
                    recs[r["sid"]] = r
                continue
            po.unlink(missing_ok=True)
            pi.write_text(json.dumps(its))
            p = subprocess.Popen([sys.executable, str(REPO / "chainreaction/sim/roll_chunk.py"), "--items", str(pi),
                                  "--seconds", str(a.seconds), "--out", str(po)], env=env, cwd=str(REPO),
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            running[(mid, ci)] = (p, po, its, time.time())
        time.sleep(1)
        for key in list(running):
            p, po, its, ts = running[key]
            if p.poll() is None:
                if time.time() - ts > a.timeout_per_item * len(its):
                    p.kill()
                    print(f"[simulate] chunk {key} timed out, killed", flush=True)
                continue
            running.pop(key)
            if po.exists():
                for r in json.loads(po.read_text()):
                    recs[r["sid"]] = r
            elif tries.get(key, 0) < 1:
                tries[key] = 1
                print(f"[simulate] chunk {key} crashed (rc={p.returncode}), retrying once", flush=True)
                chunks.append((key[0], key[1], its))
            else:
                print(f"[simulate] chunk {key} crashed twice (rc={p.returncode}); dropping {len(its)} items", flush=True)
                for it in its:
                    recs[it["sid"]] = {"sid": it["sid"], "mid": it["mid"], "error": f"chunk crashed (rc={p.returncode})"}
    with open(out / f"receipts_{a.shard}.jsonl", "w") as f:
        for mid in mine:
            for it in by[mid]:
                r = recs.get(it["sid"], {"sid": it["sid"], "mid": mid, "error": "missing"})
                f.write(json.dumps(r) + "\n")
    bad = sum(1 for r in recs.values() if r.get("error") or r.get("gate_fail"))
    print(f"[simulate] done: {len(recs)} items, {bad} failed a gate or errored, {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
