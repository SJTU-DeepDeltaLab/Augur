"""Expansion driver: every mechanism is split into chunks, one subprocess per chunk.

Two levels of isolation: no ProcessPoolExecutor (one crashing worker would fail every queued future), and mechanisms
are not run in one piece (Genesis occasionally segfaults; a crash loses only one chunk). The decision-axis coarse scan
of a mechanism is cached in _single/<mid>__scan.json and shared by its chunks; finalisation (trajectory deduplication,
visual gate, quota) runs once all chunks are back and needs no simulation.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import os

REPO = Path(__file__).resolve().parents[2]
OUT = Path(os.environ["CHAINREACTION_EXPAND_OUT"]) if os.environ.get("CHAINREACTION_EXPAND_OUT") else Path("outputs/expand")
TMP = OUT / "_single"
PY_BIN = os.environ.get("CHAINREACTION_PY_BIN", sys.executable)
PER_CHUNK = int(os.environ.get("CHAINREACTION_PER_CHUNK", "72"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--total", type=int, default=8000)
    ap.add_argument("--seconds", type=float, default=3.6)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    sys.path.insert(0, str(REPO))
    from chainreaction.sampling import expand
    from chainreaction.sim import lookalike
    from chainreaction.sampling.expand_run import N_MAX, N_MIN, NOHIT_SHARE, TABLE_MU_R_LEVELS, WEIGHT, _load
    _load()
    OUT.mkdir(parents=True, exist_ok=True); TMP.mkdir(parents=True, exist_ok=True)

    mids = [x.strip() for x in
            (a.only or (REPO / "chainreaction/frozen/sampling/mids_216.txt").read_text()).split(",")
            if x.strip()]
    ncls = {}
    p = REPO / "chainreaction/frozen/sampling/expandability.json"
    if p.exists():
        for r in json.loads(p.read_text()):
            if r.get("n_outcomes"):
                ncls[r["mid"]] = int(r["n_outcomes"])
    ws = {m: WEIGHT.get(ncls.get(m, 2), 1.5) for m in mids}
    tw = sum(ws.values()) or 1.0
    nt = {m: int(round(max(N_MIN, min(N_MAX, a.total * ws[m] / tw)))) for m in mids}
    nchunk = {m: max(1, -(-nt[m] * len(TABLE_MU_R_LEVELS) // PER_CHUNK)) for m in mids}

    cfg_p, rep_p = OUT / "configs.json", OUT / "report.json"
    allc = json.loads(cfg_p.read_text()) if cfg_p.exists() else []
    allr = json.loads(rep_p.read_text()) if rep_p.exists() else []
    done = {r["mid"] for r in allr if not r.get("error")}
    print(f"{len(mids)} mechanisms, {len(done)} done; {min(nchunk.values())}-{max(nchunk.values())} chunks each, <= {PER_CHUNK} simulations per chunk",
          flush=True)

    t0 = time.time()

    def _finalize(m):
        """When all chunks are back (or at the end of a round with part of them): merge + trajectory deduplication + visual gate + quota; no simulation."""
        from collections import Counter
        cn = nchunk[m]
        parts = [TMP / f"{m}__c{ci}of{cn}.json" for ci in range(1, cn + 1)]
        got = [q for q in parts if q.exists()]
        if not got:
            return
        items, drop, errs = [], Counter(), []
        for q in got:
            try:
                d = json.loads(q.read_text())
            except Exception:                                  # noqa: BLE001
                continue
            items.extend(d["configs"])
            for k, v in (d["report"].get("dropped") or {}).items():
                drop[k] += v
            if d["report"].get("error"):
                errs.append(str(d["report"]["error"]))
        n0 = len(items)
        items = expand.dedupe_by_trajectory(items)
        _k, _d = lookalike.greedy_unique([x["traj"] for x in items], [x["names"] for x in items])
        items, n_same = [items[i] for i in _k], len(_d)
        nohit = [x for x in items if x["n_contact_frames"] == 0 and x["n_obstacle_frames"] == 0]
        hit = [x for x in items if x["n_contact_frames"] > 0 or x["n_obstacle_frames"] > 0]
        cap = max(1, int(len(items) * NOHIT_SHARE)) if hit else len(nohit)
        n_nohit_drop = max(0, len(nohit) - cap)
        items = hit + nohit[:cap]
        c = Counter(x["outcome"] for x in items)
        if len(got) < cn:
            print(f"{m:24s}: only {len(got)}/{cn} chunks are back, keeping {len(items)} configurations for now", flush=True)
        allc.extend(items)
        allr.append({"mid": m, "n_target": nt[m], "kept": len(items), "raw": n0,
                     "dropped_lookalike": n_same, "dropped_over_quota_no_contact": n_nohit_drop, "chunks": f"{len(got)}/{cn}",
                     "dropped": dict(drop), "chunk_errors": sorted(set(errs)),
                     "outcome_counts": dict(Counter(x["outcome"] for x in items))})
        done.add(m)
        print(f"{m:24s} kept {len(items):3d}/{nt[m]:3d}  {len(c)} outcome classes  [{len(done)}/{len(mids)}  {(time.time()-t0)/60:.0f} min]", flush=True)
        cfg_p.write_text(json.dumps(allc, ensure_ascii=False))
        rep_p.write_text(json.dumps(allr, ensure_ascii=False, indent=1))

    for rnd in range(1, a.rounds + 1):
        todo = [m for m in mids if m not in done]
        if not todo:
            break
        tasks = []
        for m in todo:
            for ci in range(1, nchunk[m] + 1):
                if not (TMP / f"{m}__c{ci}of{nchunk[m]}.json").exists():
                    tasks.append((m, ci, nchunk[m]))
        for m in list(todo):
            if all((TMP / f"{m}__c{ci}of{nchunk[m]}.json").exists()
                   for ci in range(1, nchunk[m] + 1)):
                _finalize(m)
        todo = [m for m in todo if m not in done]
        tasks = [t for t in tasks if t[0] in set(todo)]
        tasks.sort(key=lambda t: (t[1], t[0]))
        print(f"""
=== round {rnd}: {len(todo)} mechanisms, {len(tasks)} chunks ===""", flush=True)
        running, i, nseg = {}, 0, 0
        while i < len(tasks) or running:
            while len(running) < a.workers and i < len(tasks):
                m, ci, cn = tasks[i]; i += 1
                jf = TMP / f"{m}__c{ci}of{cn}.json"
                cmd = [PY_BIN, "-m", os.environ.get("CHAINREACTION_EXPAND_RUN_MOD", "chainreaction.sampling.expand_run"), "--single", m,
                       "--chunk", f"{ci}/{cn}", "--out-json", str(jf), "--n", str(nt[m]),
                       "--total", str(a.total), "--seconds", str(a.seconds)]
                running[(m, ci)] = (subprocess.Popen(
                    cmd, cwd=str(REPO), stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL), jf, time.time())
            time.sleep(2)
            for key in list(running):
                proc, jf, ts = running[key]
                if proc.poll() is None:
                    if time.time() - ts > 3600 * max(1.0, a.seconds / 3.6) * 1.5:
                        proc.kill(); running.pop(key)
                        print(f"{key[0]} chunk {key[1]} timed out, killed", flush=True)
                    continue
                running.pop(key)
                nseg += 1
                if not jf.exists():
                    print(f"{key[0]:24s} chunk {key[1]} crashed (rc={proc.returncode})", flush=True)
                if nseg % 25 == 0:
                    print(f"   ...{nseg}/{len(tasks)} chunks done  {(time.time()-t0)/60:.0f} min",
                          flush=True)
                m0 = key[0]
                if m0 not in done and all(
                        (TMP / f"{m0}__c{ci}of{nchunk[m0]}.json").exists()
                        for ci in range(1, nchunk[m0] + 1)):
                    _finalize(m0)
        for m in todo:
            if m not in done:
                _finalize(m)

    print(f"""
{'='*66}
{len(allc)} configurations / {len(done)}/{len(mids)} mechanisms  {(time.time()-t0)/60:.0f} min""")


if __name__ == "__main__":
    raise SystemExit(main())
