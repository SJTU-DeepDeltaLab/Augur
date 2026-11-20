"""Per-mechanism camera pool for the new views.

Cameras must keep every object visible, but choosing a camera from the item's own trajectory would tie the viewpoint
to the outcome (different outcomes are occluded at different angles). So only per-mechanism information is used:
  1. per mechanism, --n-cands random cameras (azimuth = motion axis + delta, |delta| in [30, 150] deg on both sides;
     elevation 12-40 deg; focal length 35-60 mm; the mechanism envelope filling 60-90% of the frame); the camera pose
     depends only on the per-mechanism framing envelope and these parameters, so a candidate is the same camera for
     every scene of the mechanism;
  2. every candidate is checked on up to --refs reference clips of the mechanism, stratified by outcome;
  3. the candidates are put in a fixed order: passing on all references, then passing on average, then the rest by
     mean excess occlusion.

    python -m chainreaction.render cam-pool --plan data/plans/plan_multiview.json --data data/sideview \\
        --blender <blender> --work <tmp> --out chainreaction/frozen/multiview/cam_pool.json --workers 22
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CENSOR_T = 168


def rng_of(*keys) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(("mvpool-1104:" + ":".join(str(k) for k in keys)).encode()))


def pool_cands(mid: str, motion_axis: float, n: int) -> list:
    out = []
    for c in range(n):
        g = rng_of(mid, c)
        side = 1.0 if g.random() < 0.5 else -1.0
        delta = side * float(g.uniform(30.0, 150.0))
        out.append({"azimuth_deg": round((motion_axis + delta) % 360.0, 3), "delta_deg": round(delta, 3),
                    "elevation_deg": round(float(g.uniform(12.0, 40.0)), 3), "lens_mm": round(float(g.uniform(35.0, 60.0)), 3),
                    "target_fill": round(float(g.uniform(0.60, 0.90)), 4)})
    return out


def pick_refs(rows: list, k: int) -> list:
    """Reference clips: stratified by outcome, at most 2 per outcome (ordered by a hash of the sid), taken round-robin up to k;
        depends only on which clips the mechanism has, not on the item that gets new views.
    """
    by = defaultdict(list)
    for r in rows:
        by[r["outcome"]].append(r)
    for o in by:
        by[o].sort(key=lambda r: zlib.crc32(("ref:" + r["sid"]).encode()))
    out = []
    for rnd in range(2):
        for o in sorted(by):
            if rnd < len(by[o]) and len(out) < k:
                out.append(by[o][rnd])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--blender", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-cands", type=int, default=40)
    ap.add_argument("--refs", type=int, default=6)
    ap.add_argument("--max-excess", type=float, default=0.2)
    ap.add_argument("--max-abs", type=float, default=0.6)
    ap.add_argument("--good-excess", type=float, default=0.1)
    ap.add_argument("--vis-step", type=int, default=6)
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--only", default="", help="comma-separated mechanism ids (trial runs)")
    a = ap.parse_args()

    data, work = Path(a.data), Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    plan = json.loads((REPO / a.plan).read_text())
    mids = sorted({it["mid"] for it in plan["items"]})
    axis = {it["mid"]: float(it["motion_axis_deg"]) for it in plan["items"]}
    if a.only:
        mids = [m for m in mids if m in set(a.only.split(","))]
    rows = defaultdict(list)
    for ln in open(data / "metadata.jsonl"):
        r = json.loads(ln)
        if int(r["video"]["frames"]) < CENSOR_T:
            rows[r["mechanism"]].append(r)
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH")}

    jobs = []
    meta = {}
    for m in mids:
        cands = pool_cands(m, axis[m], a.n_cands)
        refs = pick_refs(rows[m], a.refs)
        md = work / m
        md.mkdir(exist_ok=True)
        (md / "cands.json").write_text(json.dumps(cands))
        meta[m] = {"cands": cands, "refs": [r["sid"] for r in refs], "ref_outcomes": [r["outcome"] for r in refs]}
        for r in refs:
            jobs.append((m, r["sid"], int(r["video"]["frames"])))
    print(f"[camera pool] {len(mids)} mechanisms, {len(jobs)} reference clips, {a.n_cands} candidates per mechanism", flush=True)

    t0 = time.time()
    done = [0]

    def run(job):
        m, sid, nf = job
        od = work / m / sid
        res_f = od / f"{sid}__campool.json"
        if res_f.exists():
            return job, json.loads(res_f.read_text())
        od.mkdir(exist_ok=True)
        r = subprocess.run([a.blender, "--background", "--python", str(REPO / "chainreaction/render/blender/render_rollout.py"), "--",
                            "--spec", str(data / "specs" / f"{sid}.json"), "--rollout", str(data / "rollouts" / f"{sid}.npz"), "--out", str(od),
                            "--engine", "CYCLES", "--samples", "16", "--scale", "0.5", "--max_frames", str(nf), "--vis_step", str(a.vis_step),
                            "--cam_pool", str(work / m / "cands.json")],
                           capture_output=True, text=True, env=env, cwd=str(REPO), timeout=3600)
        if not res_f.exists():
            return job, {"error": (r.stdout + r.stderr)[-1500:]}
        return job, json.loads(res_f.read_text())

    out_res = defaultdict(dict)
    with ThreadPoolExecutor(a.workers) as ex:
        for (m, sid, nf), d in ex.map(run, jobs):
            out_res[m][sid] = d
            done[0] += 1
            if "error" in d:
                print(f"[camera pool] error {m} {sid}: {d['error'][-400:]}", flush=True)
            if done[0] % 50 == 0 or done[0] == len(jobs):
                el = time.time() - t0
                print(f"[camera pool] {done[0]}/{len(jobs)}, {el / 60:.1f} min, about {el / done[0] * (len(jobs) - done[0]) / 60:.1f} min left", flush=True)

    pool, stat = {}, {"mechanisms": 0, "empty_pools": 0, "reference_errors": 0}
    for m in mids:
        good_refs = [d for d in out_res[m].values() if "results" in d]
        stat["reference_errors"] += len(out_res[m]) - len(good_refs)
        n = a.n_cands
        mx_ex = [max((d["results"][c]["excess"] for d in good_refs), default=1.0) for c in range(n)]
        mx_ab = [max((d["results"][c]["occ_max"] for d in good_refs), default=1.0) for c in range(n)]
        mn_ex = [float(np.mean([d["results"][c]["excess"] for d in good_refs])) if good_refs else 1.0 for c in range(n)]
        mn_ab = [float(np.mean([d["results"][c]["occ_max"] for d in good_refs])) if good_refs else 1.0 for c in range(n)]
        ok = [c for c in range(n) if good_refs and mx_ex[c] <= a.max_excess and mx_ab[c] <= a.max_abs]
        good = [c for c in ok if mx_ex[c] <= a.good_excess]
        pool[m] = {**meta[m], "n_refs_ok": len(good_refs), "floor_clip": [d["floor_clip"] for d in good_refs],
                   "max_excess": [round(x, 3) for x in mx_ex], "max_abs": [round(x, 3) for x in mx_ab],
                   "mean_excess": [round(x, 3) for x in mn_ex], "mean_abs": [round(x, 3) for x in mn_ab], "pass": ok, "good": good}
        stat["mechanisms"] += 1
        stat["empty_pools"] += not ok
    npass = [len(pool[m]["pass"]) for m in mids]
    ngood = [len(pool[m]["good"]) for m in mids]
    summ = {**stat, "pool_size_median": float(np.median(npass)), "pool_size_quantiles_10_25_50_75": np.percentile(npass, [10, 25, 50, 75]).tolist(),
            "good_cameras_median": float(np.median(ngood)), "mechanisms_with_pool_below_5": sum(x < 5 for x in npass),
            "parameters": {k: getattr(a, k) for k in ("n_cands", "refs", "max_excess", "max_abs", "good_excess", "vis_step")},
            "minutes": round((time.time() - t0) / 60, 1)}
    Path(a.out).write_text(json.dumps({"summary": summ, "pool": pool}, ensure_ascii=False))
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
