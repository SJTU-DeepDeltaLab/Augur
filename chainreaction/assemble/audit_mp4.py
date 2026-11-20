"""Video acceptance of the side-view delivery: every mp4 of the index is decoded: (1) frame count == video.frames
(render.json) == frames of the ground-truth npz; (2) 1280x720 at 24 fps; (3) the first video frame matches the
lossless first-frame PNG (mean absolute difference of 320x180 luminance; a mismatch means the wrong video is in place).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
RENDERS = "outputs/sideview"
W, H = 320, 180


def _luma(rgb: np.ndarray) -> np.ndarray:
    """RGB -> luminance, 4x4 block mean down to 320x180 (same conversion for mp4 frames and PNGs)."""
    y = rgb[..., :3].astype(np.float32) @ np.asarray([0.299, 0.587, 0.114], np.float32)
    return y.reshape(H, y.shape[0] // H, W, y.shape[1] // W).mean(axis=(1, 3))


def one(args):
    """In-process decoding with PyAV (starting ffmpeg per file costs about a second of CPU)."""
    import av
    from PIL import Image
    sid, root, src_files, frames, n_gt = args
    rec = {"sid": sid}
    try:
        with av.open(os.path.join(root, src_files["mp4"])) as c:
            st = c.streams.video[0]
            st.codec_context.thread_count = 1
            rec["res"] = [st.codec_context.width, st.codec_context.height]; rec["fps"] = str(st.average_rate)
            n, first = 0, None
            for fr in c.decode(st):
                if first is None:
                    first = _luma(fr.to_ndarray(format="rgb24"))
                n += 1
        f0 = _luma(np.asarray(Image.open(os.path.join(root, src_files["first_frame"])).convert("RGB")))
        rec["n_decoded"] = n
        rec["f0_mad"] = round(float(np.abs(first - f0).mean()), 3)
        rec["frames_ok"] = (n == frames == n_gt)
    except Exception as exc:                                   # noqa: BLE001
        rec["err"] = f"{type(exc).__name__}: {exc}"[:200]
    return rec


def nearest(args):
    """For items above the threshold: compare the first video frame with every first-frame PNG of the same directory;
        returns (own difference, smallest difference to another item, most similar item).
    """
    import av
    from PIL import Image
    sid, root, src_files = args
    mp4 = os.path.join(root, src_files["mp4"])
    with av.open(mp4) as c:
        a = _luma(next(c.decode(c.streams.video[0])).to_ndarray(format="rgb24"))
    res = sorted((float(np.abs(a - _luma(np.asarray(Image.open(p).convert("RGB")))).mean()), p.name[: -len("__f0.png")])
                 for p in Path(mp4).parent.glob("*__f0.png"))
    own = next(m for m, s in res if s == sid)
    other = min((m for m, s in res if s != sid), default=float("inf"))
    return {"sid": sid, "own": round(own, 3), "min_other": round(other, 3), "nearest": res[0][1], "n_compared": len(res),
            "ok": res[0][1] == sid and other >= 1.5 * own}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--root", default=RENDERS, help="renders root (the `source` paths of the index are relative to it)")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--f0-thr", type=float, default=8.0, help="mean absolute first-frame difference (0-255) above which the frame does not match (same item about 2.5, other items of the mechanism 24-34)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.index)]
    jobs = [(r["sid"], a.root, r["source"], r["video"]["frames"], r["ground_truth"]["n_frames_video"]) for r in rows]
    recs = []
    with cf.ProcessPoolExecutor(a.workers) as ex:
        for i, rec in enumerate(ex.map(one, jobs, chunksize=16), 1):
            recs.append(rec)
            if i % 5000 == 0:
                print(f"[mp4] {i}/{len(jobs)}", flush=True)
    err = [r for r in recs if "err" in r]
    ok = [r for r in recs if "err" not in r]
    bad_n = [r for r in ok if not r["frames_ok"]]
    bad_res = [r for r in ok if r["res"] != [1280, 720]]
    bad_fps = [r for r in ok if r["fps"] != "24"]
    mad = np.asarray([r["f0_mad"] for r in ok], float)
    over = sorted([r for r in ok if r["f0_mad"] > a.f0_thr], key=lambda r: -r["f0_mad"])
    src_of = {r["sid"]: r["source"] for r in rows}
    with cf.ProcessPoolExecutor(a.workers) as ex:
        nn = list(ex.map(nearest, [(r["sid"], a.root, src_of[r["sid"]]) for r in over]))
    bad_f0 = [x for x in nn if not x["ok"]]
    rep = {"n": len(recs), "decode_errors": len(err), "decode_error_examples": err[:10],
           "frames_mismatch": len(bad_n), "frames_mismatch_examples": bad_n[:10],
           "resolution_not_1280x720": len(bad_res), "fps_not_24": len(bad_fps), "fps_seen": dict(Counter(r["fps"] for r in ok)),
           "first_frame_mad": {"thr": a.f0_thr, "median": round(float(np.median(mad)), 3) if mad.size else None,
                               "p99": round(float(np.percentile(mad, 99)), 3) if mad.size else None, "max": round(float(mad.max()), 3) if mad.size else None,
                               "over_thr": len(over), "over_thr_checked_nearest": nn, "wrong_video": len(bad_f0)},
           "decoded_frames_total": int(sum(r["n_decoded"] for r in ok))}
    rep["all_ok"] = not (err or bad_n or bad_res or bad_fps or bad_f0)
    Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if not k.endswith("examples")}, ensure_ascii=False, indent=1)[:3000], flush=True)
    return 0 if rep["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
