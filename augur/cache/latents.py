"""Latent cache: Wan2.2 VAE latents of every clip in one fixed window.

    torchrun --nproc_per_node <gpus> -m augur.cache.latents --data data --out cache/latents --model <Wan2.2-TI2V-5B-Diffusers>
    # or, split over several runs / machines:
    ... --shard i/n [--shard-weights w0,...,wn-1]   then   python -m augur.cache.merge_latents --shards ... --out cache/latents

Window: every clip is placed in the same window, the largest 4k+1 not exceeding the longest
clip (7 s of simulation -> 165 frames), and padded with its last frame. A fixed window carries
no outcome information (clip length correlates with the outcome) and imposes no duration cap.
Clips whose simulation still moves at the end of the 7-s record (>= 168 frames) are dropped
(``--censored drop``, default).

Video latents: frame 0 = ``first_frames/<sid>.png``, the rest = the mp4 decoded as full-range
YUV; padded to the window with the last frame; PIL Lanczos to W x H; /255*2-1; fp32 VAE
encode -> mode -> (z - latents_mean) / latents_std; stored as bf16 bit patterns.

Output (``--out``): ``vid.u16`` (N,48,F,h,w), ``meta.json``,
``done_*.npy`` (finished rows, the run resumes) and ``done_all.npy``. Rows are the metadata rows
sorted by sid. With ``--shard i/n`` only the i-th contiguous block of rows is written (compact
memmaps); ``merge_latents`` concatenates the blocks into a cache byte-identical to an unsharded run.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

CENSOR_T = 168                                                            # 7 s simulation record = 168 frames; a clip that long was still moving


def win_frames(T: int) -> int:
    """Largest 4k+1 not exceeding T (VAE: 4x temporal, first frame encoded alone)."""
    return 4 * ((int(T) - 1) // 4) + 1


def cache_layout(data: Path, censored: str, height: int, width: int, z_dim: int = 48, sp: int = 16, tp: int = 4, patch: int = 2):
    """Row layout shared by all workers: metadata sorted by sid, censored clips dropped (default);
    window and latent shapes are derived from the metadata.
    """
    with open(data / "metadata.jsonl", encoding="utf-8") as f:
        rows_all = [json.loads(line) for line in f]
    rows_all.sort(key=lambda r: r["sid"])
    nwin = win_frames(min(max(int(r["video"]["frames"]) for r in rows_all), CENSOR_T))
    rows = [r for r in rows_all if censored == "keep" or int(r["video"]["frames"]) < CENSOR_T]
    F = (nwin - 1) // tp + 1
    h, w = height // sp, width // sp
    hg, wg = h // patch, w // patch
    N = len(rows)
    shapes = {"vid": ((N, z_dim, F, h, w), np.uint16), "tr": ((N, z_dim, F, h, w), np.uint16)}
    return rows, nwin, F, (h, w), (hg, wg), shapes


def shard_cuts(N: int, weights: list) -> list:
    """N rows -> n+1 cut points of n contiguous blocks with sizes proportional to ``weights`` (every worker computes the same cuts)."""
    tot = float(sum(weights))
    acc, cut = 0.0, [0]
    for wt in weights[:-1]:
        acc += wt
        cut.append(int(round(N * acc / tot)))
    cut.append(N)
    return cut


def open_cache(out: Path, shapes: dict, create: bool):
    names = {"vid": "vid.u16", "tr": "tr.u16"}
    if create:
        for k, (sh, dt) in shapes.items():
            if not (out / names[k]).exists():
                np.memmap(out / names[k], dtype=dt, mode="w+", shape=sh).flush()
    return {k: np.memmap(out / names[k], dtype=dt, mode="r+", shape=sh) for k, (sh, dt) in shapes.items()}


def done_union(out: Path) -> set:
    s = set()
    for p in out.glob("done_*.npy"):
        if p.name != "done_all.npy":
            s |= set(int(x) for x in np.load(p))
    return s


class Clips:
    """Data-loader dataset: decode and resize the real frames of a clip (the tail is padded in the main process)."""

    def __init__(self, data: Path, rows: list, idx: list, H: int, W: int, nwin: int):
        self.data, self.rows, self.idx, self.H, self.W, self.nwin = data, rows, idx, H, W, nwin
        self.exe = None

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        from PIL import Image

        from augur.data.video_io import ffmpeg_exe, read_mp4
        if self.exe is None:
            self.exe = ffmpeg_exe()
        k = self.idx[i]
        r = self.rows[k]
        n = min(int(r["video"]["frames"]), self.nwin)
        png = Image.open(self.data / r["files"]["first_frame"]).convert("RGB")
        fr = [png] + read_mp4(str(self.data / r["files"]["mp4"]), n, self.exe)[1:]
        if len(fr) < n:
            raise RuntimeError(f"{r['sid']}: mp4 decoded only {len(fr)} frames, metadata says {r['video']['frames']}")
        pix = np.stack([np.asarray(f.resize((self.W, self.H), resample=Image.LANCZOS)) for f in fr[:n]])
        return k, pix


def write_meta(out: Path, rows: list, nwin: int, F: int, shapes: dict, H: int, W: int, grid, censored: str, tr_dtype: str, extra_checks=(), extra=None) -> dict:
    """Write ``done_all.npy`` (union of finished rows) and ``meta.json`` (rows, window, shapes, audit of rollout lengths)."""
    done_all = sorted(done_union(out))
    np.save(out / "done_all.npy", np.array(done_all, np.int64))
    cat = {"short_v9": [], "long_v16": [], "tr_frame0_absmax": [], "npz_len_mismatch": []}
    for p in list(out.glob("check_n*_s*.json")):
        ch = json.loads(p.read_text())
        for key in cat:
            cat[key] += ch.get(key, [])
    for ch in extra_checks:
        for key in cat:
            cat[key] += ch.get(key, [])
    meta = {"N": len(rows), "n_done": len(done_all), "sids": [r["sid"] for r in rows], "clip_frames": [int(r["video"]["frames"]) for r in rows],
            "window_frames": nwin, "F": F, "shape": list(shapes["vid"][0]), "height": H, "width": W, "token_grid": list(grid), "fps": 24,
            "censored": censored, "zgray": "zgray.npy", "tr_dtype": tr_dtype,
            "checks": {"short_v9_mean_abs_max": max((c[1] for c in cat["short_v9"]), default=None), "n_short_v9": len(cat["short_v9"]),
                       "long_v16_mean_abs_max": max((c[1] for c in cat["long_v16"]), default=None), "n_long_v16": len(cat["long_v16"]),
                       "tr_frame0_absmax": max((c[1] for c in cat["tr_frame0_absmax"]), default=None),
                       "npz_len_mismatch": cat["npz_len_mismatch"][:200], "n_npz_len_mismatch": len(cat["npz_len_mismatch"])},
            "protocol": ("video: frame0=PNG, rest=mp4 full-range decode, padded with the last frame, PIL lanczos, /255*2-1, fp32 VAE mode, (z-mean)/std; "
                         + (f"transport latents: {tr_dtype} VAE mode, (z-zgray)/std; bf16 bits" if tr_dtype != "none"
                            else "no transport latents; bf16 bits")),
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    meta.update(extra or {})
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))
    print(f"[latents] meta: {len(done_all)}/{len(rows)} rows done; checks {json.dumps(meta['checks'], ensure_ascii=False)[:500]}", flush=True)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data", help="dataset root (metadata.jsonl, first_frames/, mp4s, rollouts/, render_meta/, specs/)")
    ap.add_argument("--out", default="cache/latents")
    ap.add_argument("--model", required=True, help="Wan2.2-TI2V-5B diffusers directory (its VAE is used; Cosmos3 shares the same VAE)")
    ap.add_argument("--height", type=int, default=352, help="training resolution")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--censored", default="drop", choices=["drop", "keep"])
    ap.add_argument("--window-frames", type=int, default=0, help="override the window (4k+1); 0 = derive from the metadata (165 for ChainReaction-52K)")
    ap.add_argument("--only-sids", default="", help="process only the sids listed in this file (row layout unchanged)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--shard", default="", help="i/n: encode only the i-th contiguous block of the sid-sorted rows (0-based); merge with merge_latents")
    ap.add_argument("--shard-weights", default="", help="block weights, comma separated (n values, default equal)")
    ap.add_argument("--cpu", action="store_true", help="run on CPU (small runs)")
    a = ap.parse_args()

    import torch
    import torch.distributed as dist
    from diffusers import AutoencoderKLWan
    from torch.utils.data import DataLoader

    from augur.geometry import transport_field as T_

    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        from datetime import timedelta
        dist.init_process_group("gloo" if a.cpu else "nccl", timeout=timedelta(hours=8))
    if a.cpu:
        dev = "cpu"
    else:
        torch.cuda.set_device(local)
        dev = f"cuda:{local}"
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    H, W = a.height, a.width
    slot, nslots = rank, world

    def log(msg):
        print(f"[latents r{slot} {time.strftime('%H:%M:%S')}] {msg}", flush=True)

    if rank == 0:
        from augur.data.video_io import ffmpeg_exe
        ffmpeg_exe()
    if world > 1:
        dist.barrier()
    vae = AutoencoderKLWan.from_pretrained(a.model, subfolder="vae", torch_dtype=torch.float32).to(dev).eval()
    sp, tp = int(vae.config.scale_factor_spatial), int(vae.config.scale_factor_temporal)
    if (sp, tp) != (T_.CELL, T_.TSTRIDE):
        raise SystemExit(f"VAE factors {sp}/{tp} differ from the transport-field grid {T_.CELL}/{T_.TSTRIDE}")
    zc = int(vae.config.z_dim)
    rows, nwin, F, (h, w), (hg, wg), shapes = cache_layout(data, a.censored, H, W, zc, sp, tp, T_.PATCH)
    if a.window_frames:
        if a.window_frames % tp != 1:
            raise SystemExit("--window-frames must be 4k+1")
        nwin, F = a.window_frames, (a.window_frames - 1) // tp + 1
        shapes = {"vid": ((len(rows), zc, F, h, w), np.uint16)}
    extra = {}
    if a.shard:
        si, sn = (int(x) for x in a.shard.split("/"))
        wts = [float(x) for x in a.shard_weights.split(",")] if a.shard_weights else [1.0] * sn
        if not (0 <= si < sn and len(wts) == sn and min(wts) > 0):
            raise SystemExit(f"invalid --shard {a.shard} / --shard-weights {a.shard_weights!r}")
        cut = shard_cuts(len(rows), wts)
        extra["shard"] = {"i": si, "n": sn, "weights": wts, "row0": cut[si], "row1": cut[si + 1], "N_global": len(rows)}
        rows = rows[cut[si]: cut[si + 1]]
        shapes = {k: ((len(rows),) + sh[1:], dt) for k, (sh, dt) in shapes.items()}
    shapes = {k: v for k, v in shapes.items() if k != "tr"}
    extra["no_tr"] = True
    N = len(rows)
    mean = torch.tensor(vae.config.latents_mean, device=dev).view(1, zc, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=dev).view(1, zc, 1, 1, 1)
    if rank == 0:
        open_cache(out, shapes, create=True)
    if world > 1:
        dist.barrier()
    mm = open_cache(out, shapes, create=False)
    done = done_union(out)
    done_p = out / f"done_n{nslots}_s{slot}.npy"
    mine_done = set(int(x) for x in np.load(done_p)) if done_p.exists() else set()
    only = set(Path(a.only_sids).read_text().split()) if a.only_sids else None
    mine = [k for k in range(N) if k % nslots == slot and k not in done and (only is None or rows[k]["sid"] in only)]
    log(f"{N} rows (censored {a.censored}); window {nwin} frames = {F} latent frames, {H}x{W}; worker {slot}/{nslots}: "
        f"{len(mine)} rows to do ({len(done)} already done)")

    ck_p = out / f"check_n{nslots}_s{slot}.json"
    checks = json.loads(ck_p.read_text()) if ck_p.exists() else {"short_v9": [], "long_v16": [], "tr_frame0_absmax": [], "npz_len_mismatch": []}

    def bf16(x):
        return x.to(torch.bfloat16).view(torch.uint16).cpu().numpy()

    dl = DataLoader(Clips(data, rows, mine, H, W, nwin), batch_size=1, shuffle=False, num_workers=a.workers,
                    collate_fn=lambda b: b[0], prefetch_factor=2 if a.workers else None)
    t0 = time.time()
    n_new = 0
    with torch.no_grad():
        for k, pix in dl:
            r = rows[k]
            sid = r["sid"]
            n = pix.shape[0]                                              # real frames (<= window)
            x = torch.from_numpy(pix).to(dev).float().div_(255.0).mul_(2.0).sub_(1.0).permute(3, 0, 1, 2)   # (3,n,H,W)
            if n < nwin:
                x = torch.cat([x, x[:, -1:].expand(-1, nwin - n, -1, -1)], 1)
            zv = ((vae.encode(x[None]).latent_dist.mode().float() - mean) / std)[0]
            npz_T = int(np.load(data / "rollouts" / f"{sid}.npz")["positions"].shape[0])
            if npz_T != int(r["video"]["frames"]):
                checks["npz_len_mismatch"].append((sid, npz_T, int(r["video"]["frames"])))
            mm["vid"][k] = bf16(zv)
            mine_done.add(k)
            n_new += 1
            if n_new % 100 == 0:
                for m_ in mm.values():
                    m_.flush()
                np.save(done_p, np.array(sorted(mine_done), np.int64))
                ck_p.write_text(json.dumps(checks, ensure_ascii=False))
            if n_new in (1, 5, 20) or n_new % 250 == 0:
                el = time.time() - t0
                log(f"{n_new}/{len(mine)} rows, {el / n_new:.2f} s/row, about {(len(mine) - n_new) * el / n_new / 60:.0f} min left")
    for m_ in mm.values():
        m_.flush()
    np.save(done_p, np.array(sorted(mine_done), np.int64))
    ck_p.write_text(json.dumps(checks, ensure_ascii=False))
    log(f"finished {n_new} rows; rollout/video length mismatches: {len(checks['npz_len_mismatch'])}")
    if world > 1:
        dist.barrier()
    if rank == 0:
        write_meta(out, rows, nwin, F, shapes, H, W, (hg, wg), a.censored, "none", extra=extra)
    if world > 1:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
