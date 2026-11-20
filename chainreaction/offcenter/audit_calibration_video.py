"""Re-check the calibration first frames through the original Blender encoding and the full-range decode (exposure and
encoding protocol unchanged).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[2]


def worker(args):
    import bpy
    code = runpy.run_path(str(REPO / "chainreaction/offcenter/encode.py"))["BLENDER_ENCODE"]
    rows = json.loads(args.index.read_text())["items"]
    records = []
    for i in range(args.start, min(len(rows), args.stop)):
        row = rows[i]
        source = Path(row["png"])
        if hashlib.sha256(source.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"calibration PNG checksum changed: {source}")
        directory = args.out / f"{i:04d}_{row['mode']}_{row['id']}_{row['angle']:03d}"
        directory.mkdir()
        bpy.ops.wm.read_factory_settings(use_empty=False)
        original_argv = sys.argv
        sys.argv = ["blender", "--", str(source.parent), str(source), "1", str(directory / "video"), "24"]
        try:
            exec(compile(code, "original_BLENDER_ENCODE", "exec"), {"__name__": "__main__"})
        finally:
            sys.argv = original_argv
        movies = list(directory.glob("*.mp4"))
        if len(movies) != 1:
            raise ValueError(f"encoding did not produce exactly one video: {directory}")
        rec = {"index": i, **row, "mp4": str(movies[0].resolve())}
        with (directory / "record.json").open("x") as f:
            json.dump(rec, f, ensure_ascii=False, indent=2)
        records.append(rec)
        print(f"[calibration-video] {i + 1}/{len(rows)}", flush=True)
    with (args.out / f"worker_{args.start}_{args.stop}.json").open("x") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--blender", default="blender")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--worker", action="store_true")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=640)
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None
    a = p.parse_args(argv)
    a.index = a.index.resolve()
    a.out = a.out.resolve()
    if a.worker:
        worker(a)
        return 0
    import numpy as np
    sys.path.insert(0, str(REPO))
    from chainreaction.offcenter.color_audit import audit_frame0
    from chainreaction.offcenter.video_io import read_mp4, ffmpeg_exe

    a.out.mkdir()
    begin = time.time()
    rows = json.loads(a.index.read_text())["items"]
    if len(rows) != 640:
        raise ValueError("requires the complete set of 80 assets x 2 modes x 4 azimuths at 640 px")
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS=str(a.threads))

    def launch(start, stop):
        command = [a.blender, "--background", "--threads", str(a.threads), "--python-exit-code", "1",
                   "--python", str(Path(__file__).resolve()), "--", "--worker", "--index", str(a.index),
                   "--out", str(a.out), "--start", str(start), "--stop", str(stop)]
        with (a.out / f"worker_{start}_{stop}.log").open("xb") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=environment, check=True)

    launch(0, 1)
    first = json.loads((a.out / "worker_0_1.json").read_text())[0]
    standard = a.out / "standard_first"
    standard.mkdir()
    code = runpy.run_path(str(REPO / "chainreaction/offcenter/encode.py"))["BLENDER_ENCODE"]
    src = Path(first["png"])
    with (standard / "blender.log").open("xb") as log:
        subprocess.run([a.blender, "--background", "--threads", str(a.threads), "--python-exit-code", "1",
                        "--python-expr", code, "--", str(src.parent), str(src), "1", str(standard / "video"), "24"],
                       stdout=log, stderr=subprocess.STDOUT, env=environment, check=True)
    decoder = ffmpeg_exe()
    ref = list(standard.glob("*.mp4"))
    if len(ref) != 1:
        raise ValueError("the independent reference encoder did not produce a unique video")
    x = np.asarray(read_mp4(str(ref[0]), 1, decoder)[0])
    y = np.asarray(read_mp4(first["mp4"], 1, decoder)[0])
    proof = {"identical_decoded_pixels": bool(np.array_equal(x, y)),
             "max_abs": int(np.abs(x.astype(np.int16) - y.astype(np.int16)).max()),
             "reference": str(ref[0]), "batch": first["mp4"], "source": first["png"]}
    with (a.out / "batch_equivalence.json").open("x") as f:
        json.dump(proof, f, indent=2)
    if not proof["identical_decoded_pixels"]:
        raise ValueError("batch encoding and the independent reference encoder decode to different pixels; stopping")
    launch(1, len(rows))
    records = [first] + json.loads((a.out / f"worker_1_{len(rows)}.json").read_text())
    evaluated = []
    from concurrent.futures import ThreadPoolExecutor
    def audit(rec):
        return {**rec, **audit_frame0(rec["png"], rec["mp4"], decoder)}
    with ThreadPoolExecutor(max_workers=2) as pool:
        evaluated = list(pool.map(audit, records))
    groups = {}
    for mode in ("room", "wall"):
        rr = [r for r in evaluated if r["mode"] == mode]
        groups[mode] = {"N": len(rr), "delta_pass": sum(r["abs_mean_delta_le3"] for r in rr),
                        "brightness_pass": sum(r["video_mean_in_55_115"] for r in rr),
                        "both_pass": sum(r["abs_mean_delta_le3"] and r["video_mean_in_55_115"] for r in rr),
                        "video_mean_min_p10_p50_p90_max": np.percentile([r["video0_pc_mean_rgb"] for r in rr], [0, 10, 50, 90, 100]).tolist(),
                        "abs_delta_min_p50_p90_max": np.percentile([abs(r["video0_minus_png_mean_rgb"]) for r in rr], [0, 50, 90, 100]).tolist()}
    report = {"index": str(a.index), "elapsed_s": time.time() - begin, "encoder": "original Blender VSE default expression, one PNG per independent factory scene",
              "decoder": "original prep_v22 BT.601 PC", "batch_equivalence": proof, "summary": groups, "rows": evaluated}
    with (a.out / "report.json").open("x") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps({"elapsed_s": report["elapsed_s"], "summary": groups}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
