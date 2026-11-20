"""Canonical side-view production on one machine: final-round simulation -> spec with the per-mechanism framing ->
Blender rendering -> encoding -> PNGs deleted. One process per machine (shard), three pipelined stages:

  1. final-round simulation (CPU): the configurations of a mechanism are split into chunks of 12, one subprocess per
     chunk (chainreaction/sim/roll_chunk.py -> chainreaction.sim.rollout.roll);
  2. finalisation per mechanism, once all its chunks are back: drop configurations that fail a gate, drop look-alikes
     (frame-aligned, chainreaction.sim.lookalike), cap the top-up batch, take the union of the bounding boxes over the
     mechanism (one framing per mechanism, independent of the parameters, so the camera does not leak the outcome),
     write the spec of every item with the visual layer, check coplanar faces, queue for rendering;
  3. rendering (GPU): a few slots per GPU, one Blender process per video, encoded right away (H.264 CRF 16, 24 fps),
     frame count / resolution checked, PNGs deleted.

    python -m chainreaction.render sideview --plan data/plans/plan_sideview.json --weights 0:1 --shard 0 \\
        --blender <blender-4.2.1>/blender --assets assets --seconds 7.0 --samples 128 --per-gpu 2

Criteria are not re-implemented here: simulation / gates / clip cut / outcome = chainreaction.sim.rollout.roll; spec =
rollout.spec_one; rendering = chainreaction/render/blender/sideview_frozen/render_rollout.py (the frozen renderer of
the delivered side-view clips; --renderer current selects the multiview-capable version); encoding and checks =
chainreaction/render/encode.py.

Outputs per video in <out>/videos/<mechanism>/: <sid>.mp4, <sid>__render.json (camera intrinsics / extrinsics +
per-frame 2D boxes), <sid>.npz (trajectory), <sid>__spec.json, <sid>__f0.png (first frame); per mechanism
<out>/meta/<mechanism>.json; receipts <out>/receipts_<shard>.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

RENDERERS = {"sideview_frozen": "chainreaction/render/blender/sideview_frozen/render_rollout.py",
             "current": "chainreaction/render/blender/render_rollout.py"}
RENDERER = RENDERERS["sideview_frozen"]
CHUNK = 12                                                     # items per chunk (35-55 s per item, about ten minutes per chunk)


def log(msg: str) -> None:
    print(f"[render {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ render runtime

def render_env(blender: str, assets: Path) -> tuple[str, dict]:
    """Check the asset directory and build the environment for the Blender subprocesses. Returns (blender, env)."""
    link = Path(assets)
    assert (link / "textures").exists(), f"texture directory missing: {link}/textures"
    # the textures of every table friction tier must exist (the renderer would silently fall back to a plain table)
    from chainreaction.render.render_spec import TABLE_LOOK
    miss = [n for _, n, _ in TABLE_LOOK if not (link / "textures" / f"{n}_diff_2k.jpg").exists()]
    assert not miss, f"table textures missing in the asset directory: {miss}"
    # Blender ships its own Python 3.11; PYTHONHOME / PYTHONPATH of the simulation environment must not leak into it.
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH")}
    env["CHAINREACTION_ASSETS"] = str(link.resolve())
    return str(blender), env


def gpu_ids() -> list[str]:
    r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
    n = sum(1 for ln in r.stdout.splitlines() if ln.startswith("GPU "))
    assert n > 0, f"nvidia-smi lists no GPU: {r.stdout[-200:]} {r.stderr[-200:]}"
    return [str(i) for i in range(n)]


# ------------------------------------------------------------------ one video

def render_one(it: dict, *, gpu: str, blender: str, benv: dict, bundle: Path, work: Path, dest: Path,
               samples: int, timeout: int, encoder: str, py: str, prev: list | None = None) -> dict:
    sid, nf = it["sid"], int(it["frames"])
    fin = dest / it["mid"]; fin.mkdir(parents=True, exist_ok=True)
    rec = {"sid": sid, "mid": it["mid"], "frames": nf, "gpu": gpu}
    if (fin / f"{sid}.mp4").exists() and (fin / f"{sid}__render.json").exists():
        rec.update(ok=True, skipped=True); return rec          # restart: video and camera parameters present = this item is done
    # --resume-from: earlier output directories whose videos/ already contain a finished item are skipped (not copied).
    for tid, pd in (prev or []):
        if (pd / it["mid"] / f"{sid}.mp4").exists() and (pd / it["mid"] / f"{sid}__render.json").exists():
            rec.update(ok=True, skipped=True, prev=tid); return rec
    od = work / sid
    shutil.rmtree(od, ignore_errors=True); od.mkdir(parents=True)
    env = dict(benv); env["CUDA_VISIBLE_DEVICES"] = gpu
    cmd = [blender, "--background", "--python", str(bundle / RENDERER), "--",
           "--spec", it["spec"], "--rollout", it["npz"], "--out", str(od), "--engine", "CYCLES",
           "--samples", str(samples), "--scale", "1.0", "--persistent", "1"]
    t0 = time.time()
    lf = open(od / "_blender.log", "w")                        # output goes to a file (no pipe blocking; the tail is read on failure)
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(bundle))
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill(); proc.wait(); rec["timeout"] = True
    lf.close()
    rec["render_s"] = round(time.time() - t0, 1)
    pngs = sorted((od / f"{sid}__frames").glob("*.png")) if (od / f"{sid}__frames").is_dir() else []
    rj = od / f"{sid}__render.json"
    if proc.returncode != 0 or rec.get("timeout") or len(pngs) != nf or not rj.exists():
        tail = (od / "_blender.log").read_text(errors="replace")[-1500:]
        rec.update(ok=False, err=f"rc={proc.returncode} png={len(pngs)}/{nf} render.json={rj.exists()}", tail=tail)
        return rec
    # encoding (frame count and resolution are checked in the encode script; only an ok receipt counts)
    t1 = time.time()
    eo = od / "_mp4"
    # the encode script runs with a plain Python in the Blender environment (its subprocess is Blender's FFmpeg or ffmpeg)
    r = subprocess.run([py, str(bundle / "chainreaction/render/encode.py"), "--input", str(od), "--out", str(eo),
                        "--encoder", encoder, "--fps", "24", "--crf", "16", "--frames", str(nf), "--workers", "1"],
                       capture_output=True, text=True, env=benv)
    rec["encode_s"] = round(time.time() - t1, 1)
    try:
        rc = json.loads((eo / "ENCODE_RECEIPT.json").read_text())
    except Exception:                                          # noqa: BLE001
        rc = {}
    mp4 = eo / f"{sid}.mp4"
    if r.returncode != 0 or rc.get("encoded") != 1 or not mp4.exists():
        rec.update(ok=False, err=f"encoding failed rc={r.returncode} {json.dumps(rc.get('failures'), ensure_ascii=False)[:300]} {r.stdout[-300:]}")
        return rec
    # small files first, the mp4 last: on restart, mp4 + render.json present means done
    shutil.copy2(pngs[0], fin / f"{sid}__f0.png")
    shutil.copy2(it["npz"], fin / f"{sid}.npz")
    shutil.copy2(it["spec"], fin / f"{sid}__spec.json")
    shutil.copy2(eo / f"{sid}__render.json", fin / f"{sid}__render.json")
    tmp = fin / f".{sid}.mp4.part"
    shutil.copy2(mp4, tmp); tmp.replace(fin / f"{sid}.mp4")
    rec.update(ok=True, mp4_bytes=mp4.stat().st_size)
    shutil.rmtree(od, ignore_errors=True)                      # PNGs deleted right away
    return rec


# ------------------------------------------------------------------ main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True, help="plan JSON {\"items\": [{sid,mid,cfg,table_mu_r,level,expect}]}; a leading @ means relative to the release root")
    ap.add_argument("--weights", required=True, help="shards and their weights (e.g. GPUs): '0:4,1:1,2:1'; mechanisms are distributed over them")
    ap.add_argument("--seconds", type=float, default=7.0)
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--per-gpu", default="1", help="Blender processes per GPU: '2', or per shard '*:1,5:2' (shard 5 runs 2, the others 1)")
    ap.add_argument("--roll-workers", type=int, default=0, help="parallel final-round simulations; 0 = from the CPU quota")
    ap.add_argument("--timeout", type=int, default=2400, help="render timeout per video (s)")
    ap.add_argument("--visual-layer", type=int, default=1, help="1 = per-scene visual layer (table, wall, lighting, camera elevation) by a hash of the scene id, see visual_layer.py; 0 = without")
    ap.add_argument("--limit-mechs", type=int, default=0, help="smoke runs: only the first N mechanisms of this shard")
    ap.add_argument("--limit-per-mech", type=int, default=0, help="smoke runs: only the first N items per mechanism")
    ap.add_argument("--resume-from", default="", help="earlier output directories (comma separated): items whose video already exists in their videos/ are skipped")
    ap.add_argument("--out", default="outputs/sideview/main", help="output directory (videos/, meta/, receipts)")
    ap.add_argument("--shard", default="0", help="shard of this machine; one of the shards listed in --weights")
    ap.add_argument("--blender", required=True, help="Blender 4.2.1 executable")
    ap.add_argument("--assets", default=str(REPO / "assets"), help="render asset directory (textures/, hdri/, cmp_meshes/)")
    ap.add_argument("--renderer", default="sideview_frozen", choices=["sideview_frozen", "current"],
                    help="sideview_frozen = frozen renderer of the delivered side-view clips; current = the later multiview-capable version")
    ap.add_argument("--gpus", default="", help="comma-separated GPU ids; default: all GPUs listed by nvidia-smi")
    ap.add_argument("--cpus", type=float, default=0, help="CPU quota; 0 = os.cpu_count()")
    ap.add_argument("--work", default="outputs/_work", help="working directory (final-round trajectories, specs, PNGs)")
    a = ap.parse_args()
    global RENDERER
    RENDERER = RENDERERS[a.renderer]

    bundle = REPO
    for _k in ("QD_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_k] = "1"                                   # single-threaded kernels: bit-stable trajectories (as in production)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    me = a.shard
    plan = json.loads((REPO / a.plan[1:]).read_text() if a.plan.startswith("@") else Path(a.plan).read_text())
    by: dict[str, list] = {}
    for it in plan["items"]:
        by.setdefault(it["mid"], []).append(it)
    framing_prev = plan.get("framing_prev") or {}              # {mechanism: [lo, hi]} framing box of this mechanism in an earlier batch (see finalize)
    wt = {k.strip(): float(v) for k, v in (x.split(":") for x in a.weights.split(",") if x.strip())}
    if me not in wt:
        log(f"shard {me} is not in the weight table {sorted(wt)}; nothing to do"); return 0
    load = {k: 0.0 for k in wt}; mine = []
    for mid in sorted(by, key=lambda m: (-sum(float(it.get("w", 1.0)) for it in by[m]), m)):   # largest mechanisms first (by expected render volume): each goes to the shard with the smallest load / weight
        k = min(sorted(load), key=lambda z: load[z] / wt[z])
        load[k] += sum(float(it.get("w", 1.0)) for it in by[mid])   # items of the top-up batch carry a small weight in the plan (most are removed by deduplication / the cap)
        if k == me:
            mine.append(mid)
    mine.sort()
    if a.limit_mechs:
        mine = mine[:a.limit_mechs]
    if a.limit_per_mech:
        by = {m: by[m][:a.limit_per_mech] for m in mine}
    n_items = sum(len(by[m]) for m in mine)

    quota = float(a.cpus or os.cpu_count() or 4)
    if ":" in a.per_gpu:
        pg_map = {k.strip(): int(v) for k, v in (x.split(":") for x in a.per_gpu.split(",") if x.strip())}
        per_gpu = pg_map.get(me, pg_map.get("*", 1))
    else:
        per_gpu = int(a.per_gpu)
    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()] or gpu_ids(); slots = [(g, j) for g in gpus for j in range(per_gpu)]
    rw = a.roll_workers or int(max(2, min(16, quota - 2 - 4 * len(slots))))
    cpu = next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")), "?")
    log(f"shard {me}: {len(mine)} mechanisms / {n_items} videos; GPUs {gpus} x {per_gpu} slots; parallel simulations {rw}; CPU = {cpu}")
    (out / f"_host_{me}.json").write_text(json.dumps({"shard": me, "cpu": cpu, "gpus": len(gpus), "mids": mine, "n_items": n_items,
                                                      "seconds": a.seconds, "samples": a.samples, "per_gpu": per_gpu}, ensure_ascii=False))

    blender, benv = render_env(a.blender, Path(a.assets))
    encoder = shutil.which("ffmpeg") or blender
    py_img = sys.executable
    log(f"Blender = {blender}; encoder = {encoder}; encode script runs with {py_img}")

    # The working directory is not cleared: after a restart the computed final-round trajectories and chunk receipts are
    # re-used (chunk receipts are re-used when the item list is unchanged, so use a new working directory after changing
    # scene code).
    work = Path(a.work) / f"sideview_work_s{me}"; work.mkdir(parents=True, exist_ok=True)
    rolls, specs = work / "_rollouts", work / "_specs"
    os.environ["CHAINREACTION_ROLL_DIR"], os.environ["CHAINREACTION_SPEC_DIR"] = str(rolls), str(specs)
    from chainreaction.sim import rollout                      # import after setting the environment variables: ROLL / SPEC are module-level constants
    from chainreaction.sim import lookalike
    from chainreaction.sim.coplanar_faces import check_spec
    from chainreaction.render import visual_layer
    import numpy as np

    dest = out / "videos"; dest.mkdir(parents=True, exist_ok=True)
    prev = [(t, Path(t) / "videos") for t in (x.strip() for x in a.resume_from.split(",")) if t]
    for tid, pd in prev:
        n_prev = sum(1 for _ in pd.glob("*/*.mp4")) if pd.is_dir() else 0
        log(f"resume: earlier output {tid} directory {pd} {'has %d clips' % n_prev if pd.is_dir() else 'does not exist'}")
    rq: "queue.Queue" = queue.Queue()
    rec_lock = threading.Lock(); recf = open(out / f"receipts_{me}.jsonl", "a")
    stat = {"ok": 0, "bad": 0, "frames": 0, "t0": time.time(), "roll_drop": 0, "queued": 0}

    def gpu_worker(gpu: str, j: int) -> None:
        while True:
            it = rq.get()
            if it is None:
                return
            try:
                rec = render_one(it, gpu=gpu, blender=blender, benv=benv, bundle=bundle, work=work / f"g{gpu}_{j}", dest=dest,
                                 samples=a.samples, timeout=a.timeout, encoder=encoder, py=py_img, prev=prev)
            except Exception as exc:                           # noqa: BLE001
                rec = {"sid": it["sid"], "mid": it["mid"], "ok": False, "err": f"{type(exc).__name__}: {exc}"[:300]}
            with rec_lock:
                recf.write(json.dumps(rec, ensure_ascii=False) + "\n"); recf.flush()
                if rec.get("ok"):
                    stat["ok"] += 1; stat["frames"] += int(rec.get("frames") or 0) * (0 if rec.get("skipped") else 1)
                else:
                    stat["bad"] += 1; log(f"❌ {rec['sid']}: {rec.get('err')}\n{(rec.get('tail') or '')[-600:]}")
                done = stat["ok"] + stat["bad"]
                if done % 20 == 0 or done == stat["queued"]:
                    el = time.time() - stat["t0"]
                    log(f"rendered {stat['ok']} (failed {stat['bad']}) / queued {stat['queued']} / total {n_items}; {stat['frames'] / max(el, 1):.2f} frames/s, {el / 60:.0f} min elapsed")

    gts = [threading.Thread(target=gpu_worker, args=s, daemon=True) for s in slots]
    for t in gts:
        t.start()

    BATCH_RANK = {"5k": 0, "r1": 1, "r2": 2, "r3": 3, "fx": 4}     # batch order for deduplication: earlier batches first ("fx" = whole-mechanism re-render batch after the main run)
    W_R3 = plan.get("water_level_r3")                         # the top-up batch (r3) only fills up to this many items per mechanism

    def finalize(mid: str, recs: dict) -> None:
        """All final-round simulations of one mechanism are back: keep those passing the gates -> frame-aligned deduplication ->
        top-up cap -> union of bounding boxes over the mechanism -> write specs -> coplanar-face gate -> queue for rendering.
        """
        items = by[mid]
        ok = [it for it in items if it["sid"] in recs and not recs[it["sid"]].get("error") and not recs[it["sid"]].get("gate_fail")]
        drop = len(items) - len(ok); stat["roll_drop"] += drop
        why = {}
        for it in items:
            r = recs.get(it["sid"]) or {"error": "chunk_missing"}
            k = "error" if r.get("error") else (r["gate_fail"][0] if r.get("gate_fail") else None)
            if k:
                why[k] = why.get(k, 0) + 1
        if not ok:
            log(f"{mid}: all {len(items)} items failed the final round ({why})"); return
        # (1) look-alikes are not rendered (criterion in chainreaction/sim/lookalike.py): greedy in the order 5k -> r1 -> r2 ->
        # r3, within a batch by sid; the first one is kept; compared on the full final-round trajectory.
        ok = sorted(ok, key=lambda it: (BATCH_RANK.get(it.get("batch"), 9), it["sid"]))
        tr = [np.load(rolls / f"{it['sid']}.npz", allow_pickle=True) for it in ok]
        kept, dropped = lookalike.greedy_unique([t["positions"] for t in tr], [t["names"] for t in tr])
        same = [{"sid": ok[i]["sid"], "same_as": ok[j]["sid"], "frames_ge_30mm": nv} for i, j, nv in dropped]
        ok = [ok[i] for i in kept]
        # (2) the top-up batch only fills up to the water level; beyond it, stratified by outcome x level x table tier,
        # proportional, equally spaced within strata (same _cap_per_mech as the plans)
        quota_drop = []
        if W_R3 is not None:
            base = [it for it in ok if it.get("batch") != "r3"]
            r3 = [it for it in ok if it.get("batch") == "r3"]
            allow = max(0, int(W_R3) - len(base))
            if len(r3) > allow:
                rows = [{"sid": it["sid"], "mid": mid, "expect_outcome": recs[it["sid"]].get("outcome"),
                         "level": it.get("level"), "table_mu_r": it.get("table_mu_r")} for it in r3]
                keep_sid = {r["sid"] for r in rollout._cap_per_mech(rows, allow)} if allow > 0 else set()
                quota_drop = [it["sid"] for it in r3 if it["sid"] not in keep_sid]
                ok = base + [it for it in r3 if it["sid"] in keep_sid]
        # (3) framing per mechanism: union over the items that are finally rendered (the renderer only uses this box)
        lo = np.min([np.minimum(recs[it["sid"]]["bb_lo"], recs[it["sid"]]["ab_lo"]) for it in ok], axis=0)
        hi = np.max([np.maximum(recs[it["sid"]]["bb_hi"], recs[it["sid"]]["ab_hi"]) for it in ok], axis=0)
        # Same framing across batches: if the plan gives the framing of an earlier batch of this mechanism (framing_prev), it is
        # merged in, so both batches share the camera when the new items fit (otherwise framing_grew is recorded); otherwise
        # the camera would change with the batch and could leak the outcome.
        fp = framing_prev.get(mid); grew = None
        if fp:
            grew = bool((lo < np.asarray(fp[0]) - 1e-9).any() or (hi > np.asarray(fp[1]) + 1e-9).any())
            lo, hi = np.minimum(lo, fp[0]), np.maximum(hi, fp[1])
        # (4) write spec -> coplanar overlapping faces gate (render black, see chainreaction/sim/coplanar_faces.py) -> queue
        n = 0; rendered = []; cop_fail = []
        for it in ok:
            r = recs[it["sid"]]
            sid, err = rollout.spec_one((it["sid"], mid, it["cfg"], (lo.tolist(), hi.tolist()), r["frames"] / 24.0, it.get("table_mu_r")))
            if err:
                log(f"{sid}: writing the spec failed: {err}"); stat["bad"] += 1; continue
            sp = specs / f"{sid}__spec.json"
            spj = json.loads(sp.read_text())
            if a.visual_layer:
                assert it.get("table_mu_r") is not None, f"{sid} has no table friction tier: the visual layer chooses the table by it"
                spj = visual_layer.apply(spj, sid, float(it["table_mu_r"]))
            cp = check_spec(spj)
            if cp:
                log(f"{sid}: coplanar overlapping faces {sorted({x + '|' + y for x, y, _ in cp})}, not rendered"); stat["bad"] += 1; cop_fail.append(sid); continue
            sp.write_text(json.dumps(spj, ensure_ascii=False, indent=1))
            rq.put({"sid": sid, "mid": mid, "frames": r["frames"], "spec": str(sp), "npz": str(rolls / f"{sid}.npz"),
                    "outcome": r["outcome"]})
            n += 1; rendered.append(it)
        stat["queued"] += n
        (out / "meta").mkdir(exist_ok=True)
        (out / "meta" / f"{mid}.json").write_text(json.dumps(
            {"mid": mid, "framing_bbox": [lo.tolist(), hi.tolist()], "framing_prev": fp, "framing_grew": grew,
             "n_plan": len(items), "n_render": n, "dropped": why, "lookalike_dropped": same, "r3_quota_dropped": quota_drop,
             "coplanar_failed": cop_fail, "batches_rendered": {b: sum(1 for it in rendered if it.get("batch") == b) for b in BATCH_RANK},
             "items": [{**{k: it.get(k) for k in ("sid", "batch", "cfg", "table_mu_r", "level", "expect")},
                        **{k: recs[it["sid"]].get(k) for k in ("outcome", "t_main", "frames")}} for it in rendered]}, ensure_ascii=False))
        log(f"{mid}: kept {len(items) - drop}/{len(items)} in the final round" + (f" (dropped {why})" if why else "") +
            f"; look-alikes dropped {len(same)}; above the top-up cap {len(quota_drop)}; queued for rendering {n}")

    # Final-round simulation: chunk = (mechanism, index), issued in mechanism order; a mechanism is finalised as soon as its
    # chunks are back, rendering does not wait for the whole simulation.
    chunks = []
    for mid in mine:
        its = by[mid]
        for ci in range(0, len(its), CHUNK):
            chunks.append((mid, ci // CHUNK, its[ci:ci + CHUNK]))
    need = {mid: -(-len(by[mid]) // CHUNK) for mid in mine}
    got: dict[str, dict] = {mid: {} for mid in mine}; back = {mid: 0 for mid in mine}
    cdir = work / "_chunks"; cdir.mkdir(exist_ok=True)
    running: dict = {}; i = 0; tries: dict = {}; n_cached = 0
    while i < len(chunks) or running:
        while len(running) < rw and i < len(chunks):
            mid, ci, its = chunks[i]; i += 1
            pi, po = cdir / f"{mid}_{ci}.in.json", cdir / f"{mid}_{ci}.out.json"
            # chunks finished in an earlier run: receipt present, item list unchanged, all npz present -> re-used
            if po.exists() and pi.exists() and pi.read_text() == json.dumps(its, ensure_ascii=False) \
                    and all((rolls / f"{it['sid']}.npz").exists() for it in its):
                for r in json.loads(po.read_text()):
                    got[mid][r["sid"]] = r
                back[mid] += 1; n_cached += 1
                if back[mid] == need[mid]:
                    finalize(mid, got[mid])
                continue
            # remove a stale receipt first, otherwise a crashed chunk would look finished
            po.unlink(missing_ok=True)
            pi.write_text(json.dumps(its, ensure_ascii=False))
            p = subprocess.Popen([sys.executable, str(bundle / "chainreaction/sim/roll_chunk.py"), "--items", str(pi),
                                  "--seconds", str(a.seconds), "--out", str(po)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=str(bundle))
            running[(mid, ci)] = (p, po, its, time.time())
        time.sleep(2)
        for key in list(running):
            p, po, its, ts = running[key]
            if p.poll() is None:
                if time.time() - ts > 120 * len(its) * max(1.0, a.seconds / 3.6):
                    p.kill(); log(f"{key} timed out, killed")
                continue
            running.pop(key)
            mid, ci = key
            if po.exists():
                for r in json.loads(po.read_text()):
                    got[mid][r["sid"]] = r
            elif tries.get(key, 0) < 1:                        # segmentation fault: re-run once
                tries[key] = tries.get(key, 0) + 1
                log(f"{key} crashed (rc={p.returncode}), re-running once"); chunks.append((mid, ci, its)); continue
            else:
                log(f"{key} crashed twice (rc={p.returncode}), giving up these {len(its)} items")
            back[mid] += 1
            if back[mid] == need[mid]:
                finalize(mid, got[mid])
    log(f"final-round simulation finished (re-used {n_cached} chunks): {stat['queued']} queued for rendering, {stat['roll_drop']} dropped in the final round; waiting for rendering")
    for _ in slots:
        rq.put(None)
    for t in gts:
        t.join()
    recf.close()
    el = time.time() - stat["t0"]
    summ = {"shard": me, "mechs": len(mine), "plan_items": n_items, "rendered_ok": stat["ok"], "failed": stat["bad"], "roll_dropped": stat["roll_drop"],
            "frames": stat["frames"], "minutes": round(el / 60, 1), "frames_per_s": round(stat["frames"] / max(el, 1), 3)}
    (out / f"_summary_{me}.json").write_text(json.dumps(summ, ensure_ascii=False))
    log(f"done: {json.dumps(summ, ensure_ascii=False)}")
    # the working directory is kept as a restart cache; only Blender's temporary frame directories are removed
    for g in work.glob("g*_*"):
        shutil.rmtree(g, ignore_errors=True)
    return 0 if stat["bad"] == 0 else 3


if __name__ == "__main__":
    raise SystemExit(main())
