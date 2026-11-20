"""Multiview re-rendering: new views of the simulated scenes at 640x360, rendering only (no re-simulation). The original
trajectories (rollouts/) and scene specs (specs/) of the side-view scenes are rendered from new cameras.

    python -m chainreaction.render multiview --plan data/plans/plan_multiview.json --pool chainreaction/frozen/multiview/cam_pool.json \\
        --data data/sideview --blender <blender> --shard 0 --weights 0:1 --per-gpu 3

Work split: plan items sorted by frame count (longest first) are assigned greedily to the shard with the smallest
frames / weight; every shard computes its own share with the same rule.
Per item: the candidate cameras of the plan are tried in order (camera pose only; objects, props, materials and the
trajectory are unchanged), each with a Blender visibility check; the first candidate that passes is rendered.
Outputs in <out>/videos/<mechanism>/: <sid>.mp4, <sid>__render.json (camera + per-frame 2D boxes + occlusion readings),
<sid>__f0.png, <sid>__spec.json; receipts <out>/receipts_<shard>.jsonl. PNGs are deleted after encoding.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

BUNDLE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BUNDLE))

def log(m: str) -> None:
    print(f"[multiview render {time.strftime('%H:%M:%S')}] {m}", flush=True)


def ensure_src(data: Path, items: list) -> Path:
    """The side-view data root must contain the original specs and rollouts of all items."""
    def complete(d):
        return all((d / "specs" / f"{o}.json").exists() and (d / "rollouts" / f"{o}.npz").exists() for o in {it["orig"] for it in items})
    if complete(data):
        log(f"original specs and rollouts from {data}")
        return data
    raise SystemExit("original specs / rollouts missing in the data root")


def make_spec(sp: dict, it: dict, c: dict) -> dict:
    """Original scene spec -> new-view spec (only the camera and the wall / lights / environment map that follow it change;
    objects, props, materials and trajectory are unchanged).
    """
    sp["scene_id"] = it["sid"]
    cam = sp.setdefault("camera", {})
    cam.update(azimuth_mode="fixed", azimuth_deg=c["azimuth_deg"], elevation_deg=c["elevation_deg"], lens_mm=c["lens_mm"],
               target_fill=c["target_fill"])
    cam.pop("azimuth_offset_deg", None)
    cam["note"] = f"multiview: original {it['orig']}, delta = {c['delta_deg']} deg"
    bg = sp.setdefault("background", {})
    # wall, lights and environment map follow the camera (rotated by theta = azimuth - the original -90 deg), so the
    # background looks the same relative to the camera as in the original data; the environment mapping node in Point mode
    # looks up R d, so the map rotates with theta for R = R(-theta).
    bg["wall_follow_camera_az_deg"] = c["azimuth_deg"]
    th = float(c["azimuth_deg"]) + 90.0
    bg["hdri_rotation_deg"] = round((float(bg.get("hdri_rotation_deg", 0.0)) - th) % 360.0, 3)
    vl = sp.get("visual_layer")
    if isinstance(vl, dict):
        vl.update(elevation_deg=c["elevation_deg"], lens_mm=c["lens_mm"], hdri_rotation_deg=bg["hdri_rotation_deg"],
                  azimuth_deg=c["azimuth_deg"], target_fill=c["target_fill"])
    return sp


def assign(items: list, weights: dict) -> dict:
    """LPT: longest items first, each to the shard with the smallest assigned frames / weight."""
    load = {k: 0.0 for k in weights}
    out = {k: [] for k in weights}
    for it in sorted(items, key=lambda x: (-int(x["frames"]), x["sid"])):
        k = min(weights, key=lambda s: (load[s] / weights[s], s))
        out[k].append(it)
        load[k] += int(it["frames"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--shard", default="0", help="shard name of this machine")
    ap.add_argument("--weights", default="0:1", help="shard weights (e.g. GPUs): '0:4,1:4,...'")
    ap.add_argument("--per-gpu", type=int, default=2)
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--vis-max", type=float, default=0.2, help="maximum occlusion (or out-of-frame) fraction of any object in any checked frame above the best-fixed-direction floor; candidates above it are rejected")
    ap.add_argument("--vis-abs", type=float, default=0.6, help="absolute occlusion limit (at least 40%% visible)")
    ap.add_argument("--max-tries", type=int, default=15, help="maximum number of candidates tried per new view")
    ap.add_argument("--pool", default="chainreaction/frozen/multiview/cam_pool.json", help="per-mechanism camera pool (used when plan items give an order)")
    ap.add_argument("--vis-step", type=int, default=6)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--data", default="data/sideview")
    ap.add_argument("--limit", type=int, default=0, help="smoke runs: only the first N items of this shard")
    ap.add_argument("--resume-from", default="", help="comma-separated earlier output directories: items whose video already exists in <dir>/videos are skipped")
    ap.add_argument("--out", default="outputs/multiview", help="output directory")
    ap.add_argument("--blender", required=True, help="Blender 4.2.1 executable")
    ap.add_argument("--assets", default=str(BUNDLE / "assets"), help="render asset directory (textures/, hdri/, cmp_meshes/)")
    ap.add_argument("--gpus", default="", help="comma-separated GPU ids; default: all GPUs listed by nvidia-smi")
    ap.add_argument("--work", default="outputs/_work", help="working directory")
    a = ap.parse_args()

    from chainreaction.render import sideview as RC
    out = Path(a.out)
    dest = out / "videos"
    dest.mkdir(parents=True, exist_ok=True)
    data = Path(a.data)
    plan = json.loads((BUNDLE / a.plan).read_text())
    pool = json.loads((BUNDLE / a.pool).read_text())["pool"] if any("order" in it for it in plan["items"][:5]) else None
    weights = {k: float(v) for k, v in (x.split(":") for x in a.weights.split(","))}
    mine = assign(plan["items"], weights)[a.shard]
    if a.limit:
        mine = mine[: a.limit]
    prev = []
    for tid in [x for x in a.resume_from.split(",") if x.strip()]:
        prev.append(Path(tid.strip()) / "videos")

    def done_already(it):
        for d in [dest] + prev:
            if (d / it["mid"] / f"{it['sid']}.mp4").exists() and (d / it["mid"] / f"{it['sid']}__render.json").exists():
                return True
        return False

    todo = [it for it in mine if not done_already(it)]
    nfr = sum(int(it["frames"]) for it in todo)
    data = ensure_src(data, todo)
    blender, benv = RC.render_env(a.blender, Path(a.assets))
    # encoding always uses Blender's FFmpeg (as for the original data): a system ffmpeg writes limited-range video, while the data loaders decode full range, which would make clips look grey
    encoder = blender
    py_img = sys.executable                                    # the encode script only uses the standard library; its subprocess is Blender (or ffmpeg)
    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()] or RC.gpu_ids()
    slots = [(g, j) for g in gpus for j in range(a.per_gpu)]
    work = Path(a.work) / f"multiview_work_{a.shard}"
    work.mkdir(parents=True, exist_ok=True)
    log(f"shard {a.shard}: assigned {len(mine)}, still to do {len(todo)} items / {nfr} frames; GPUs {gpus} x {a.per_gpu}; resolution scale {a.scale}, {a.samples} samples; occlusion limit {a.vis_max}; Blender {blender}; encoder {encoder}")

    q: queue.Queue = queue.Queue()
    for it in todo:
        q.put(it)
    rec_f = open(out / f"receipts_{a.shard}.jsonl", "a", buffering=1)  # noqa: SIM115
    lock = threading.Lock()
    stat = {"ok": 0, "fail": 0, "visfail_all": 0, "tries": 0, "frames": 0}
    t0 = time.time()

    def spec_for(it, c):
        return make_spec(json.loads((data / "specs" / f"{it['orig']}.json").read_text()), it, c)

    def blend(spf, it, od, gpu, vis_only, timeout, floor_f):
        env = dict(benv)
        env["CUDA_VISIBLE_DEVICES"] = gpu
        cmd = [blender, "--background", "--python", str(BUNDLE / "chainreaction/render/blender/render_rollout.py"), "--",
               "--spec", str(spf), "--rollout", str(data / "rollouts" / f"{it['orig']}.npz"), "--out", str(od), "--engine", "CYCLES",
               "--samples", str(a.samples), "--scale", str(a.scale), "--persistent", "1", "--max_frames", str(it["frames"]),
               # the render pass only records occlusion and does not re-judge it: the same check differs by +-0.03 between runs
               "--vis_check", "1", "--vis_max_occ", str(a.vis_max if vis_only else 9.0), "--vis_abs_occ", str(a.vis_abs if vis_only else 9.0),
               "--vis_step", str(a.vis_step), "--vis_floor", str(floor_f)] + (["--vis_only", "1"] if vis_only else [])
        with open(od / ("_vis.log" if vis_only else "_blender.log"), "w") as lf:
            pr = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(BUNDLE))
            try:
                pr.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                pr.kill()
                pr.wait()
        return pr.returncode

    def one(it, gpu):
        """Run the visibility check of this item for the plan's candidates in order (the per-mechanism pool order, independent of
                this item's outcome); the first one that passes is used (choosing the best among passing ones would tie the camera
                more closely to the outcome); after --max-tries failures the view is dropped. The chosen camera is then rendered
                (the same check runs again during rendering and is written to render.json).
        """
        sid = it["sid"]
        od = work / sid
        shutil.rmtree(od, ignore_errors=True)
        od.mkdir(parents=True)
        if "order" in it:
            cands = [(ci, pool[it["mid"]]["cands"][ci]) for ci in it["order"]]
        else:
            cands = list(enumerate(it["cands"]))
        tries, best = [], None
        ts = time.time()
        for pos, (ci, c) in enumerate(cands[: a.max_tries]):
            cd = od / f"c{ci}"
            cd.mkdir()
            spf = cd / f"{sid}__spec.json"
            spf.write_text(json.dumps(spec_for(it, c), ensure_ascii=False, indent=1))
            rc = blend(spf, it, cd, gpu, True, 900, od / "_floor.json")
            rf = cd / (f"{sid}__vis.json" if rc == 0 else f"{sid}__visfail.json")
            if rc not in (0, 7) or not rf.exists():
                tries.append({"cand": ci, "err": f"check failed rc={rc}", "tail": (cd / "_vis.log").read_text(errors="replace")[-600:]})
                continue
            rep = json.loads(rf.read_text())
            occ = float(rep["excess_max"])                         # occlusion above what the best fixed direction can achieve
            tries.append({"cand": ci, "occ": round(occ, 3), "occ_abs": rep.get("occ_max")})
            if rc == 0:
                best = (occ, ci, c, spf, pos)
                break
        t_chk = time.time() - ts
        if best is None:
            shutil.rmtree(od, ignore_errors=True)
            if all("err" in t for t in tries):
                return {"ok": False, "tries": tries, "check_s": round(t_chk, 1)}
            return {"ok": False, "visfail_all": True, "tries": tries, "check_s": round(t_chk, 1)}
        occ, ci, c, spf0, pos = best
        rd = od / sid                                                  # the encode script names the video after the directory that holds the frames, so it must be named sid
        rd.mkdir()
        spf = rd / f"{sid}__spec.json"
        shutil.copy2(spf0, spf)
        t1 = time.time()
        rc = blend(spf, it, rd, gpu, False, a.timeout, od / "_floor.json")
        pngs = sorted((rd / f"{sid}__frames").glob("*.png")) if (rd / f"{sid}__frames").is_dir() else []
        rj = rd / f"{sid}__render.json"
        if rc != 0 or len(pngs) != int(it["frames"]) or not rj.exists():
            tail = (rd / "_blender.log").read_text(errors="replace")[-800:]
            return {"ok": False, "cand": ci, "tries": tries, "err": f"render failed rc={rc} png={len(pngs)}/{it['frames']}", "tail": tail}
        t2 = time.time()
        eo = rd / "_mp4"
        r = subprocess.run([py_img, str(BUNDLE / "chainreaction/render/encode.py"), "--input", str(rd), "--out", str(eo),
                            "--encoder", encoder, "--fps", "24", "--crf", "16", "--frames", str(it["frames"]), "--workers", "1"],
                           capture_output=True, text=True, env=benv)
        mp4 = eo / f"{sid}.mp4"
        try:
            erc = json.loads((eo / "ENCODE_RECEIPT.json").read_text())
        except Exception:                                          # noqa: BLE001
            erc = {}
        if r.returncode != 0 or erc.get("encoded") != 1 or not mp4.exists():
            return {"ok": False, "cand": ci, "tries": tries,
                    "err": f"encoding failed rc={r.returncode} {json.dumps(erc.get('failures'), ensure_ascii=False)[:300]} {r.stdout[-300:]} {r.stderr[-300:]}"}
        fin = dest / it["mid"]
        fin.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pngs[0], fin / f"{sid}__f0.png")
        shutil.copy2(spf, fin / f"{sid}__spec.json")
        shutil.copy2(eo / f"{sid}__render.json" if (eo / f"{sid}__render.json").exists() else rj, fin / f"{sid}__render.json")
        tmp = fin / f".{sid}.mp4.part"
        shutil.copy2(mp4, tmp)
        tmp.replace(fin / f"{sid}.mp4")                            # the video is moved last: on restart, mp4 + render.json present means done
        shutil.rmtree(od, ignore_errors=True)
        return {"ok": True, "cand": ci, "pos": pos, "occ": round(occ, 3), "camera_param": c, "tries": tries, "check_s": round(t_chk, 1),
                "render_s": round(t2 - t1, 1), "encode_s": round(time.time() - t2, 1), "mp4_bytes": (fin / f"{sid}.mp4").stat().st_size}

    def worker(gpu, j):
        while True:
            try:
                it = q.get_nowait()
            except queue.Empty:
                return
            try:
                res = one(it, gpu)
            except Exception as e:                                         # noqa: BLE001
                res = {"ok": False, "err": f"{type(e).__name__}: {e}"[:300]}
            res.update(sid=it["sid"], orig=it["orig"], mid=it["mid"], frames=it["frames"], split=it["split"], gpu=gpu)
            with lock:
                rec_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                stat["tries"] += len(res.get("tries", []))
                if res.get("ok"):
                    stat["ok"] += 1
                    stat["frames"] += int(it["frames"])
                elif res.get("visfail_all"):
                    stat["visfail_all"] += 1
                else:
                    stat["fail"] += 1
                    log(f"❌ {it['sid']}:{res.get('err') or [t.get('err') for t in res.get('tries', [])][:2]}\n{(res.get('tail') or '')[-500:]}")
                n = stat["ok"] + stat["fail"] + stat["visfail_all"]
                if n <= 5 or n % 25 == 0 or n == len(todo):
                    el = time.time() - t0
                    log(f"progress {n}/{len(todo)}: done {stat['ok']}, all candidates occluded {stat['visfail_all']}, errors {stat['fail']}; {stat['tries'] / max(1, n):.2f} candidates checked per item on average; {stat['frames'] / max(el, 1):.2f} frames/s; about {el / n * (len(todo) - n) / 3600:.1f} h left"
                        + (f"; this item: check {res.get('check_s')} s, render {res.get('render_s')} s, encode {res.get('encode_s')} s, occlusion {res.get('occ')}" if res.get("ok") else ""))

    def gpu_log():
        while True:
            time.sleep(300)
            r = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True)
            la = os.getloadavg()[0] if hasattr(os, "getloadavg") else -1
            log(f"GPU usage (id, utilisation %, memory MiB): {' | '.join(x.strip() for x in r.stdout.strip().splitlines())}; CPU load {la:.1f} / {os.cpu_count()} cores")

    threading.Thread(target=gpu_log, daemon=True).start()
    ths = [threading.Thread(target=worker, args=s, daemon=True) for s in slots]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    rec_f.close()
    log(f"shard done: {stat['ok']} rendered, {stat['visfail_all']} with all candidates occluded, {stat['fail']} errors; {(time.time() - t0) / 3600:.2f} h")
    return 0 if stat["fail"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
