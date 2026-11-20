"""Cells cache: first-frame cells and per-frame object motion of every clip (one ``<sid>.npz`` each).

    torchrun --nproc_per_node <gpus> -m augur.cache.cells --data data --out cache/cells

Per clip (definitions in ``augur.geometry.cells``; trajectories are recomputed in training):
``obj`` (Hc,Wc) int8 (-1 = background), ``rel0`` (Hc,Wc,3) f32, ``z0`` (Hc,Wc) f32 (first-frame
depth / z_ref; background from the table plane), ``pos`` (Tw,K,3) f32, ``M`` (Tw,K,3,3) f32
(last pose held after the clip), ``Kc`` (3,3) / ``E`` (4,4) f64, ``res``, ``z_ref``, ``n_tr``,
``npz_T``, ``frames``, ``table_z``, ``sky``, ``names``, ``shapes``.

Off-centre views with props (metadata rows with a ``v2`` field, rendered ``files.depth0`` and
``files.props0``): cells won by a prop become static objects with the rendered depth
(``augur.geometry.props``); those files also carry ``n_sim``, ``prop_cells``, ``depth_protocol``,
``prop_block_fraction`` and ``rendered_invalid_depth_fraction``.

Checks: for the first ``--check`` moving canonical clips of each worker the map rendered from
the cell trajectories must agree with the exact per-pixel transport field (moving / static
agreement >= 0.99 at cell centres, median displacement error <= 1 px, zero first frame); prop
trajectories must be zero and depths finite and positive. Rank 0 writes ``meta.json`` (row
list, window, statistics over ``--stat-n`` training clips).
The row layout and window match the latent cache (sid order, censored clips dropped).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from augur.losses import group_l1, norm_traj


def write_meta(a, rows, nwin, F, H, W, dev, log) -> dict:
    """Row list + statistics (moving-cell RMS of the displacement encoding; zero-motion and unit-depth loss levels), from ``stat_n`` random training clips (fixed seed)."""
    import torch

    from augur.geometry import cells as C
    from augur.geometry.transport_map import render
    out = Path(a.out)
    have = [r["sid"] for r in rows if (out / f"{r['sid']}.npz").exists()]
    sp = json.loads(Path(a.split).read_text(encoding="utf-8")) if Path(a.split).exists() else {"sids": {"train": have}}
    tr_ids = [s for s in sp["sids"]["train"] if s in set(have)]
    pick = list(np.random.default_rng(1026).permutation(tr_ids)[: a.stat_n]) if tr_ids else []
    ss, nn_, l0, lz = np.zeros(C.N_CH), np.zeros(C.N_CH), [], []
    for sid in pick:
        z = np.load(out / f"{sid}.npz")
        obj = torch.as_tensor(z["obj"].astype(np.int64), device=dev)
        cam = {"K": torch.as_tensor(z["Kc"], device=dev, dtype=torch.float32), "R": torch.as_tensor(z["E"][:3, :3], device=dev, dtype=torch.float32),
               "t": torch.as_tensor(z["E"][:3, 3], device=dev, dtype=torch.float32), "sx": W / float(z["res"][0]), "sy": H / float(z["res"][1])}
        tr = C.trajectories(obj, torch.as_tensor(z["rel0"], device=dev), torch.as_tensor(z["pos"], device=dev), torch.as_tensor(z["M"], device=dev),
                            cam, float(z["z_ref"]))
        ren = render(tr, torch.as_tensor(z["z0"], device=dev))
        enc = C.encode(ren, H, W, [1.0] * C.N_CH)                         # (T,4,Hc,Wc)
        mv = C.moving_cells(ren)[:, None].expand_as(enc)
        ss += (enc ** 2 * mv).sum(dim=(0, 2, 3)).cpu().numpy()
        nn_ += mv.sum(dim=(0, 2, 3)).cpu().numpy()
        tgt = norm_traj(tr[1:], H, W)
        l0.append(float(group_l1(torch.zeros_like(tgt), tgt, obj)))
        zz = torch.as_tensor(z["z0"], device=dev)[None, ..., None]
        lz.append(float(group_l1(torch.ones_like(zz), zz, obj)))
    rms = np.sqrt(ss / np.maximum(nn_, 1))
    meta = {"N": len(rows), "n_done": len(have), "sids": have, "window_frames": nwin, "F": F, "height": H, "width": W, "cell": C.CELL,
            "fps": C.FPS, "n_ch": C.N_CH, "iface_rms": [float(x) if x > 0 else 1.0 for x in rms], "traj_l1_zero": float(np.mean(l0)) if l0 else 1.0,
            "z0_l1_one": float(np.mean(lz)) if lz else 1.0,
            "stat_n": len(pick), "censored": a.censored,
            "protocol": "augur.geometry.cells: 4-px cells owned by the object with most pixels; representative point = mean first-frame ray hit; trajectory = rigid pose x minimal rotation; last pose held after the clip",
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))
    log(f"meta: {len(have)}/{len(rows)} rows; moving-cell RMS per channel {np.round(rms, 4).tolist()}; zero-motion loss {meta['traj_l1_zero']:.5f}; "
        f"unit-depth loss {meta['z0_l1_one']:.5f}")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="cache/cells")
    ap.add_argument("--height", type=int, default=352)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--censored", default="drop", choices=["drop", "keep"])
    ap.add_argument("--window-frames", type=int, default=0, help="override the window (4k+1); 0 = derive from the metadata, as the latent cache")
    ap.add_argument("--only-sids", default="", help="process only the sids listed in this file")
    ap.add_argument("--check", type=int, default=3)
    ap.add_argument("--stat-n", type=int, default=400)
    ap.add_argument("--split", default="splits/split.json", help="split file, relative to --data (statistics use its train list)")
    ap.add_argument("--cpu", action="store_true", help="run on CPU")
    a = ap.parse_args()

    import torch
    import torch.distributed as dist

    from augur.geometry.scene import load_scene
    from augur.geometry import transport_field as T
    from augur.geometry import cells as C
    from augur.geometry.props import first_frame
    from augur.geometry import transport_map as R
    from augur.cache.latents import cache_layout

    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        from datetime import timedelta
        dist.init_process_group("gloo" if a.cpu else "nccl", timeout=timedelta(hours=4))
    if a.cpu:
        dev = "cpu"
    else:
        torch.cuda.set_device(local)
        dev = f"cuda:{local}"
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    H, W = a.height, a.width

    def log(msg):
        print(f"[cells r{rank} {time.strftime('%H:%M:%S')}] {msg}", flush=True)

    rows, nwin, F, (h, w), (hg, wg), _ = cache_layout(data, a.censored, H, W)
    if a.window_frames:
        if a.window_frames % 4 != 1:
            raise SystemExit("--window-frames must be 4k+1")
        nwin, F = a.window_frames, (a.window_frames - 1) // 4 + 1
    only = set(Path(a.only_sids).read_text().split()) if a.only_sids else None
    mine = [r for i, r in enumerate(rows) if i % world == rank and (only is None or r["sid"] in only)]
    todo = [r for r in mine if not (out / f"{r['sid']}.npz").exists()]
    Hc, Wc = H // C.CELL, W // C.CELL
    log(f"{len(rows)} rows (censored {a.censored}); window {nwin} frames = {F} latent frames; image {H}x{W} -> cells {Hc}x{Wc} "
        f"({C.CELL} px); this worker {len(mine)} rows, {len(todo)} to do")

    def scene(r):
        sid = r["sid"]
        zr = np.load(data / "rollouts" / f"{sid}.npz")
        npz_T = int(zr["positions"].shape[0])
        n_tr = min(int(r["video"]["frames"]), npz_T, nwin)
        return load_scene(data, sid, n_tr), n_tr, npz_T, float(zr["table_top_z"])

    def check(r, sc, n_tr, cl, pos, M) -> dict:
        cam = C.camera(sc, H, W, dev)
        tr = C.trajectories(cl["obj"], cl["rel0"], pos, M, cam, cl["z_ref"])
        ren = R.render(tr, cl["z0"])
        fld = T.transport_field(sc, range(n_tr), H, W, dev)
        yc = torch.arange(Hc, device=dev) * C.CELL + C.CELL // 2
        xc = torch.arange(Wc, device=dev) * C.CELL + C.CELL // 2
        De = fld["D"][:, yc][:, :, xc].double()
        re = fld["rev"][:, yc][:, :, xc] > 0.5
        Dr, rr = ren["D"][:n_tr], ren["rev"][:n_tr]
        me, mr = (De.norm(dim=-1) > 0.5) | re, (Dr.norm(dim=-1) > 0.5) | rr
        both = (De.norm(dim=-1) > 0.5) & (Dr.norm(dim=-1) > 0.5) & ~re & ~rr
        e = (Dr - De).norm(dim=-1)[both]
        return {"sid": r["sid"], "agree": float((me == mr).float().mean()), "err_med": float(e.median()) if e.numel() else 0.0,
                "err_p90": float(e.quantile(0.9)) if e.numel() else 0.0, "n": int(e.numel()), "frame0": float(tr[0].abs().max())}

    checks, prop_checks = [], []
    t0 = time.time()
    for c, r in enumerate(todo, 1):
        sid = r["sid"]
        if r.get("v2"):
            # Off-centre view with props: rendered depth for the prop cells.
            row = r
            with np.load(data / row["files"]["rollout_npz"], allow_pickle=False) as zr:
                npz_T, tz = len(zr["positions"]), float(zr["table_top_z"])
            n_tr = min(row["video"]["frames"], npz_T, nwin)
            sc = load_scene(data, sid, n_tr)
            rj = json.loads((data / row["files"]["render_meta"]).read_text())
            depth = np.load(data / row["files"]["depth0"], allow_pickle=False)
            mask = np.load(data / row["files"]["props0"], allow_pickle=False)
            cl = first_frame(sc, depth, mask, rj["v2"]["props"], H, W, dev, tz, nwin)
            tr = C.trajectories(cl["obj"], cl["rel0"], cl["pos"], cl["M"], C.camera(sc, H, W, dev), cl["z_ref"])
            prop = cl["obj"] >= cl["n_sim"]
            prop_max = float(tr[:, prop].abs().max()) if bool(prop.any()) else 0.0
            if float(tr[0].abs().max()) != 0 or prop_max != 0:
                raise AssertionError(f"{sid}: first-frame / prop trajectories are not zero")
            if not bool(torch.isfinite(cl["z0"]).all()) or not bool((cl["z0"] > 0).all()):
                raise AssertionError(f"{sid}: invalid depth values")
            prop_checks.append({"sid": sid, "prop_pixels": cl["prop_pixels"], "prop_cells": cl["prop_cells"], "prop_traj_absmax": prop_max,
                                "depth_source": row["files"]["depth0"], "depth_min": float(cl["z0"].min()), "depth_max": float(cl["z0"].max()),
                                "table_sky_fraction": cl["sky"], "prop_block_fraction": cl["prop_block_fraction"],
                                "rendered_invalid_depth_fraction": cl["rendered_invalid_depth_fraction"]})
            tmp = out / f".{sid}.tmp.npz"
            np.savez_compressed(tmp, obj=cl["obj"].cpu().numpy().astype(np.int8), rel0=cl["rel0"].float().cpu().numpy(),
                                z0=cl["z0"].float().cpu().numpy(), pos=cl["pos"].float().cpu().numpy(), M=cl["M"].float().cpu().numpy(),
                                Kc=sc["K"], E=sc["E"], res=np.asarray(sc["res"]), z_ref=np.float64(cl["z_ref"]),
                                n_tr=np.int64(n_tr), npz_T=np.int64(npz_T), frames=np.int64(row["video"]["frames"]),
                                table_z=np.float64(tz), sky=np.float64(cl["sky"]), names=np.asarray(cl["names"]), shapes=np.asarray(cl["shapes"]),
                                n_sim=np.int64(cl["n_sim"]), prop_cells=np.asarray(cl["prop_cells"]),
                                depth_protocol="non-prop blocks: original analytic/table plane; prop winner blocks: mean rendered axial Z / z_ref",
                                prop_block_fraction=np.float64(cl["prop_block_fraction"]),
                                rendered_invalid_depth_fraction=np.float64(cl["rendered_invalid_depth_fraction"]))
            os.replace(tmp, out / f"{sid}.npz")
        else:
            sc, n_tr, npz_T, tz = scene(r)
            cl = C.first_frame_cells(sc, H, W, dev, tz)
            pos, M = C.object_motion(sc, nwin, dev)
            if len(checks) < a.check and any(float((pos[:n_tr, k] - pos[0, k]).norm(dim=-1).max()) > 0.01 for k in range(pos.shape[1])):
                ck = check(r, sc, n_tr, cl, pos, M)
                checks.append(ck)
                log(f"check {json.dumps(ck, ensure_ascii=False)}")
                if ck["agree"] < 0.99 or ck["err_med"] > 1.0 or ck["frame0"] != 0.0:
                    log(f"rendered cell map disagrees with the exact transport field ({sid}); stopping")
                    return 3
            tmp = out / f".{sid}.tmp.npz"
            np.savez_compressed(tmp, obj=cl["obj"].to(torch.int8).cpu().numpy(), rel0=cl["rel0"].float().cpu().numpy(),
                                z0=cl["z0"].float().cpu().numpy(), pos=pos.float().cpu().numpy(), M=M.float().cpu().numpy(),
                                Kc=np.asarray(sc["K"], np.float64), E=np.asarray(sc["E"], np.float64), res=np.asarray(sc["res"], np.int64),
                                z_ref=np.float64(cl["z_ref"]), n_tr=np.int64(n_tr), npz_T=np.int64(npz_T), frames=np.int64(r["video"]["frames"]),
                                table_z=np.float64(tz), sky=np.float64(cl["sky"]),
                                names=np.array(sc["names"]), shapes=np.array(sc["shapes"]))
            os.replace(tmp, out / f"{sid}.npz")
        if c in (1, 10, 100) or c % 1000 == 0:
            el = time.time() - t0
            log(f"{c}/{len(todo)} rows, {el / c:.3f} s/row, about {(len(todo) - c) * el / c / 60:.0f} min left")
    if prop_checks:
        (out / f"checks_props_r{rank}.json").write_text(json.dumps(prop_checks, ensure_ascii=False, indent=2))
    n_have = sum((out / f"{r['sid']}.npz").exists() for r in mine)
    log(f"finished {len(todo)} rows; {n_have}/{len(mine)} rows of this worker exist; {len(checks)} checks passed")
    if world > 1:
        dist.barrier()
    if rank == 0:
        a.split = str(data / a.split)
        write_meta(a, rows, nwin, F, H, W, dev, log)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
