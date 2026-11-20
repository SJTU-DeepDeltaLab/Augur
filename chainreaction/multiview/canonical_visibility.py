"""Visibility check of the kept canonical side views (check only, no rendering): the same occlusion check as for new
    views (excess over the best-fixed-direction floor <= 0.2 and absolute <= 0.6), run in Blender with --vis_only.
    Views that fail are dropped from the dataset (see chainreaction/multiview/plan_extra.py).

    python -m chainreaction.render canonical-visibility --data data/sideview --plan data/plans/plan_multiview.json \\
        --blender <blender> --workers 8
"""
import argparse, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]


def main():
    _ap = argparse.ArgumentParser(description="Visibility check of the kept canonical side views (check only, no rendering).")
    _ap.add_argument("--data", required=True, help="side-view dataset root (metadata.jsonl, specs/, rollouts/)")
    _ap.add_argument("--plan", default=str(REPO / "data/plans/plan_multiview.json"), help="multiview plan (keep_orig list)")
    _ap.add_argument("--blender", required=True, help="Blender 4.2.1 executable")
    _ap.add_argument("--work", default="outputs/canonical_visibility", help="per-clip check outputs; the result JSON is written next to it")
    _ap.add_argument("--workers", type=int, default=8)
    _a = _ap.parse_args()
    DS = Path(_a.data)
    BL = _a.blender
    OUT = Path(_a.work)
    par = _a.workers
    plan = json.loads(Path(_a.plan).read_text())
    frames = {}
    for ln in open(DS / "metadata.jsonl"):
        r = json.loads(ln); frames[r["sid"]] = int(r["video"]["frames"])
    sids = plan["keep_orig"]
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH")}

    def run(sid):
        od = OUT / sid
        fs = list(od.glob("*vis*.json")) if od.exists() else []
        if fs:
            return sid, json.loads(fs[0].read_text())
        od.mkdir(parents=True, exist_ok=True)
        subprocess.run([BL, "--background", "--python", str(REPO / "chainreaction/render/blender/render_rollout.py"), "--", "--spec", str(DS / "specs" / f"{sid}.json"),
                        "--rollout", str(DS / "rollouts" / f"{sid}.npz"), "--out", str(od), "--engine", "CYCLES", "--samples", "16", "--scale", "0.5",
                        "--max_frames", str(frames[sid]), "--vis_check", "1", "--vis_max_occ", "0.2", "--vis_abs_occ", "0.6", "--vis_step", "6",
                        "--vis_only", "1", "--vis_floor", str(od / "_floor.json")],
                       capture_output=True, text=True, env={**env, "CUDA_VISIBLE_DEVICES": "0"}, cwd=str(REPO), timeout=1800)
        fs = list(od.glob("*vis*.json"))
        return sid, (json.loads(fs[0].read_text()) if fs else {"error": True})

    t0 = time.time(); res = {}
    with ThreadPoolExecutor(par) as ex:
        for i, (sid, d) in enumerate(ex.map(run, sids), 1):
            res[sid] = {k: d.get(k) for k in ("excess_max", "occ_max", "floor_clip", "max_occ", "occluders", "error")}
            if i % 500 == 0:
                print(f"{i}/{len(sids)} {time.time() - t0:.0f}s", flush=True)
    (OUT.parent / "orig_vis_result.json").write_text(json.dumps(res, ensure_ascii=False))
    ok = [s for s, d in res.items() if not d.get("error") and d["excess_max"] <= 0.2 and d["occ_max"] <= 0.6]
    err = [s for s, d in res.items() if d.get("error")]
    print(f"canonical views {len(res)}: pass {len(ok)}, fail {len(res) - len(ok) - len(err)}, errors {len(err)}; {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
