"""Encode rendered PNG sequences into mp4 (H.264, CRF 16, 24 fps).

Only complete sequences are encoded; partial sequences are skipped and reported. The __render.json of every item
(camera intrinsics / extrinsics + per-frame 2D boxes) is copied next to the mp4. Encoder: the system ffmpeg, or
Blender's built-in FFmpeg (used for all multiview and off-center views; it writes full-range video).
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BLENDER_ENCODE = r'''
import bpy, sys
argv = sys.argv[sys.argv.index("--")+1:]
folder, first, n, out, fps = argv[0], argv[1], int(argv[2]), argv[3], int(argv[4])
sc = bpy.context.scene
se = sc.sequence_editor_create()
st = se.sequences.new_image(name="seq", filepath=first, channel=1, frame_start=1)
import os as _o
for f in sorted(_o.listdir(folder))[1:n]:
    st.elements.append(f)
sc.frame_start, sc.frame_end = 1, n
sc.render.fps = fps
# The resolution must be read from the source frames, not taken from Blender's default (1920x1080 would rescale
# 1280x720 frames by 1.5 and break the recorded camera intrinsics K).
_img = bpy.data.images.load(first)
sc.render.resolution_x, sc.render.resolution_y = _img.size[0], _img.size[1]
sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = "FFMPEG"
sc.render.ffmpeg.format = "MPEG4"
sc.render.ffmpeg.codec = "H264"
sc.render.ffmpeg.constant_rate_factor = "HIGH"
sc.render.ffmpeg.ffmpeg_preset = "GOOD"
sc.render.filepath = out
bpy.ops.render.render(animation=True)
'''


def _png_size(p: Path):
    """Width and height from the PNG header (bytes 16-24), without an image library."""
    with open(p, "rb") as f:
        head = f.read(24)
    return (int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big"))


def _probe(mp4: Path):
    """Real frame count and resolution of an mp4; (None, None, None) without ffprobe (the receipt then says "unverified")."""
    exe = shutil.which("ffprobe")
    if not exe:
        return None, None, None
    r = subprocess.run([exe, "-v", "error", "-count_frames", "-select_streams", "v:0",
                        "-show_entries", "stream=nb_read_frames,width,height",
                        "-of", "json", str(mp4)], capture_output=True, text=True)
    try:
        st = json.loads(r.stdout)["streams"][0]
        return int(st["nb_read_frames"]), int(st["width"]), int(st["height"])
    except Exception:  # noqa: BLE001
        return None, None, None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--encoder", default="ffmpeg")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--crf", type=int, default=16)
    ap.add_argument("--frames", type=int, default=121,
                    help="default frame count; with --plan every item uses its frames from the plan")
    ap.add_argument("--plan", default="",
                    help="render plan json; items[].frames gives the expected frame count of each item")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    root, out = Path(args.input), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    use_blender = Path(args.encoder).name.startswith("blender")

    expect = {}
    if args.plan:
        for it in json.loads(Path(args.plan).read_text())["items"]:
            key = it.get("name") or it.get("scene_id")
            if key and it.get("frames"):
                expect[key] = int(it["frames"])
        print(f"[encode] the plan gives expected frame counts for {len(expect)} items, values {sorted(collections.Counter(expect.values()).items())}", flush=True)

    def _round_of(d: Path) -> tuple:
        for part in d.parts[::-1]:
            if part.startswith("round_"):
                m = re.match(r"(\d+)", part[6:])
                if m:
                    return (1, int(m.group(1)))
        return (0, int(d.stat().st_mtime))

    scenes = {}
    for d in sorted(root.rglob("*__frames")):
        if not d.is_dir():
            continue
        key = d.parent.name
        if key in scenes and _round_of(scenes[key][0]) >= _round_of(d):
            continue
        pngs = sorted(p for p in d.iterdir() if p.suffix == ".png")
        scenes[key] = (d, pngs)
    _rounds = sorted({_round_of(v[0])[1] for v in scenes.values()})
    print(f"[encode] rounds found: {_rounds} (only the latest round of a scene is kept)", flush=True)
    need = {s: expect.get(s, args.frames) for s in scenes}
    full = {s: v for s, v in scenes.items() if len(v[1]) >= need[s]}
    part = {s: len(v[1]) for s, v in scenes.items() if len(v[1]) < need[s]}
    print(f"[encode] scenes {len(scenes)}: complete {len(full)}, incomplete {len(part)} (skipped)", flush=True)
    for s, n in sorted(part.items())[:8]:
        print(f"    skip {s} ({n}/{need[s]} frames)", flush=True)
    if not full:
        print("[encode] no complete sequence to encode")
        return 1

    def one(scene: str):
        d, pngs = full[scene]
        nf = need[scene]
        mp4 = out / f"{scene}.mp4"
        src_wh = _png_size(pngs[0])
        if use_blender:
            #
            #
            with tempfile.TemporaryDirectory(prefix="blenc_") as td:
                stem = str(Path(td) / scene)
                cmd = [args.encoder, "-b", "--python-expr", BLENDER_ENCODE, "--",
                       str(d), str(pngs[0]), str(nf), stem, str(args.fps)]
                r = subprocess.run(cmd, capture_output=True, text=True)
                got = [c for c in sorted(Path(td).glob(f"{scene}*"))
                       if c.suffix in (".mp4", ".mkv")]
                if got:
                    shutil.move(str(got[0]), str(mp4))
        else:
            lst = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
            for p in pngs[:nf]:
                lst.write(f"file '{p}'\nduration {1/args.fps:.6f}\n")
            lst.write(f"file '{pngs[min(nf, len(pngs))-1]}'\n")
            lst.close()
            cmd = [args.encoder, "-y", "-f", "concat", "-safe", "0", "-i", lst.name,
                   "-r", str(args.fps), "-frames:v", str(nf),
                   "-c:v", "libx264", "-crf", str(args.crf),
                   "-preset", "slow", "-pix_fmt", "yuv420p",
                   "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                   "-movflags", "+faststart", str(mp4)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            os.unlink(lst.name)
        if r.returncode != 0 or not mp4.exists() or mp4.stat().st_size == 0:
            return {"scene": scene, "ok": False, "err": (r.stderr or "")[-400:]}
        n_out, w_out, h_out = _probe(mp4)
        if n_out is not None and n_out != nf:
            return {"scene": scene, "ok": False,
                    "err": f"frame count mismatch: encoded {n_out} frames, expected {nf}"}
        if w_out and (w_out, h_out) != src_wh:
            return {"scene": scene, "ok": False,
                    "err": f"resolution mismatch: encoded {w_out}x{h_out}, source {src_wh[0]}x{src_wh[1]}"}
        cands = sorted(d.parent.glob("*__render.json"))
        rj = d.parent / f"{scene}__render.json"
        if not rj.exists():
            rj = cands[0] if cands else None
        if rj is None:
            return {"scene": scene, "ok": False,
                    "err": f"no __render.json under {d.parent}: the 3D ground truth cannot be projected to pixels"}
        shutil.copy2(rj, out / f"{scene}__render.json")
        return {"scene": scene, "ok": True, "bytes": mp4.stat().st_size,
                "src_bytes": sum(p.stat().st_size for p in pngs[:nf])}

    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(one, s): s for s in sorted(full)}
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 10 == 0 or i == len(full):
                print(f"    encoded {i}/{len(full)}", flush=True)

    good = [r for r in rows if r["ok"]]
    bad = [r for r in rows if not r["ok"]]
    src = sum(r.get("src_bytes", 0) for r in good)
    dst = sum(r.get("bytes", 0) for r in good)
    (out / "ENCODE_RECEIPT.json").write_text(json.dumps(
        {"kind": "cmp.encode-receipt.v1", "encoded": len(good), "failed": len(bad),
         "skipped_incomplete": part, "fps": args.fps, "crf": args.crf,
         "frames_fallback": args.frames,
         "frames_per_scene": {s: need[s] for s in sorted(scenes)},
         "frame_tiers": dict(sorted(collections.Counter(need.values()).items())),
         "src_bytes": src, "dst_bytes": dst,
         "compression": round(src / dst, 1) if dst else None,
         "failures": [{"scene": b["scene"], "err": b["err"]} for b in bad],
         "note": "the __render.json next to every mp4 holds the camera intrinsics / extrinsics and per-frame 2D boxes; without it the 3D ground truth cannot be projected to pixels"}, indent=1, ensure_ascii=False))
    print(f"[encode] done {len(good)}/{len(full)}, failed {len(bad)}", flush=True)
    if dst:
        print(f"[encode] {src/1e9:.2f} GB PNG -> {dst/1e6:.0f} MB mp4  (compression {src/dst:.0f}x)",
              flush=True)
    for b in bad[:5]:
        print(f"    failed {b['scene']}: {b['err'][:200]}", flush=True)
    fam = collections.Counter(s.split("__")[0] for s in [r["scene"] for r in good])
    print(f"[encode] by family: {dict(fam)}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
