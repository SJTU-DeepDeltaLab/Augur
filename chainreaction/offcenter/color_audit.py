"""First-frame colour audit of PNG vs decoded video frame 0 (full PC-range decode, as the data loaders do); decoding only."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from chainreaction.offcenter.video_io import ffmpeg_exe, read_mp4


def audit_frame0(png, mp4, decoder=None):
    x = np.asarray(Image.open(png).convert("RGB"), dtype=np.float64)
    y = np.asarray(read_mp4(str(mp4), 1, decoder or ffmpeg_exe())[0], dtype=np.float64)
    if x.shape != y.shape or x.ndim != 3 or x.shape[2] != 3:
        raise ValueError(f"PNG / video frame 0 size mismatch: {x.shape} / {y.shape}")
    png_mean, video_mean = float(x.mean()), float(y.mean())
    delta = video_mean - png_mean
    return {"png_mean_rgb": png_mean, "video0_pc_mean_rgb": video_mean,
            "video0_minus_png_mean_rgb": delta, "abs_mean_delta_le3": abs(delta) <= 3.,
            "video_mean_in_55_115": 55. <= video_mean <= 115.,
            "width": x.shape[1], "height": x.shape[0],
            "decode": "read_mp4: scale=in_color_matrix=bt601:in_range=pc:out_range=pc",
            "mean_definition": "native resolution arithmetic mean of every RGB uint8 channel; no resize/gamma/luma weighting"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--data", type=Path, help="existing assembled root (files from its metadata)")
    group.add_argument("--render-root", type=Path, help="raw render output root of the off-center views")
    p.add_argument("--legacy-only", action="store_true", help="only existing __v views (reference of the encoding protocol)")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--sids", nargs="+")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.legacy_only and not a.data:
        p.error("--legacy-only is only valid with --data")
    pairs = []
    if a.data:
        for row in map(json.loads, (a.data / "metadata.jsonl").read_text().splitlines()):
            if a.legacy_only and ("__v" not in row["sid"] or row.get("v2")):
                continue
            pairs.append((row["sid"], a.data / row["files"]["first_frame"], a.data / row["files"]["mp4"]))
    else:
        for meta in a.render_root.rglob("*__render.json"):
            sid = json.loads(meta.read_text())["scene_id"]
            pairs.append((sid, meta.with_name(sid + "__f0.png"), meta.with_name(sid + ".mp4")))
    pairs.sort(key=lambda r: r[0])
    if a.sids:
        wanted = set(a.sids)
        pairs = [r for r in pairs if r[0] in wanted]
        if {r[0] for r in pairs} != wanted:
            raise ValueError("some requested sids are not in the input list")
    if a.limit:
        if a.limit < 1:
            p.error("--limit must be non-negative")
        pairs = pairs[:a.limit]
    if not pairs:
        raise ValueError("no complete rows to check")
    decoder = ffmpeg_exe()
    rows = [{"sid": sid, "png": str(png.resolve()), "mp4": str(mp4.resolve()), **audit_frame0(png, mp4, decoder)}
            for sid, png, mp4 in pairs]
    report = {"rows": rows, "N": len(rows),
              "delta_pass": sum(r["abs_mean_delta_le3"] for r in rows),
              "brightness_pass": sum(r["video_mean_in_55_115"] for r in rows),
              "video_brightness_p10_p50_p90": np.percentile([r["video0_pc_mean_rgb"] for r in rows], [10,50,90]).tolist(),
              "max_abs_mean_delta": max(abs(r["video0_minus_png_mean_rgb"]) for r in rows),
              "mode": "legacy_reference" if a.legacy_only else "v2_validation"}
    with a.out.open("x") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps({k:v for k,v in report.items() if k!="rows"}, ensure_ascii=False))
    return 0 if report["delta_pass"] == report["N"] and (a.legacy_only or report["brightness_pass"] == report["N"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
