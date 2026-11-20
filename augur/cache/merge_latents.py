"""Concatenate latent-cache blocks written with ``augur.cache.latents --shard i/n`` into one cache.

    python -m augur.cache.merge_latents --shards cache/latents_s0 cache/latents_s1 ... --out cache/latents [--sha] [--force]

Blocks are contiguous ranges of the sid-sorted row layout, so the full cache is the block files
concatenated in block order (``vid.u16``); ``meta.json`` and
``done_all.npy`` are rewritten with ``latents.write_meta`` (same format as an unsharded run,
audit records of all blocks merged). Everything is checked before anything is written: block
indices, window / image / latent shapes and protocol, contiguity and coverage of the global
range, completeness, strictly increasing sids, and file sizes. The result is byte-identical to
an unsharded run. Existing targets are not overwritten unless ``--force``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from augur.cache.latents import write_meta  # noqa: E402

FILES = {"vid": "vid.u16", "tr": "tr.u16"}
ITEMSIZE = {"vid": 2, "tr": 2}
SAME = ("window_frames", "F", "height", "width", "token_grid", "fps", "censored", "tr_dtype", "protocol")


def log(m: str) -> None:
    print(f"[merge latents {time.strftime('%H:%M:%S')}] {m}", flush=True)


def row_bytes(meta: dict, name: str) -> int:
    """Bytes per row: vid / tr = 48*F*h*w (meta.shape[1:])."""
    return int(np.prod(meta["shape"][1:])) * ITEMSIZE[name]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", nargs="+", required=True, help="block directories written with --shard (any order; sorted by the block index in meta.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sha", action="store_true", help="record the sha256 of every array in meta.merge.sha256")
    ap.add_argument("--force", action="store_true", help="overwrite existing target files")
    ap.add_argument("--chunk-mb", type=int, default=64)
    a = ap.parse_args()
    dirs = [Path(d) for d in a.shards]
    metas = [json.loads((d / "meta.json").read_text(encoding="utf-8")) for d in dirs]
    if any("shard" not in m for m in metas):
        raise SystemExit("a meta.json has no shard information (not written with --shard)")
    order = sorted(range(len(dirs)), key=lambda j: metas[j]["shard"]["i"])
    dirs, metas = [dirs[j] for j in order], [metas[j] for j in order]
    ref, n = metas[0], metas[0]["shard"]["n"]
    no_tr = bool(ref.get("no_tr"))
    names = [k for k in FILES if not (k == "tr" and no_tr)]
    err = []
    if [m["shard"]["i"] for m in metas] != list(range(n)) or any(m["shard"]["n"] != n for m in metas):
        err.append(f"block indices {[m['shard']['i'] for m in metas]} are not 0..{n - 1} once each")
    row0 = 0
    for d, m in zip(dirs, metas):
        sh = m["shard"]
        for k in SAME:
            if m.get(k) != ref.get(k):
                err.append(f"{d.name}: {k} = {m.get(k)} != {ref.get(k)}")
        if bool(m.get("no_tr")) != no_tr or list(m["shape"][1:]) != list(ref["shape"][1:]):
            err.append(f"{d.name}: no_tr / shape {m['shape']} differs from block 0")
        if sh["N_global"] != ref["shard"]["N_global"] or sh["row0"] != row0 or sh["row1"] - sh["row0"] != m["N"] or len(m["sids"]) != m["N"]:
            err.append(f"{d.name}: range [{sh['row0']},{sh['row1']}) / N={m['N']} is not contiguous (should start at {row0})")
        row0 = sh["row1"]
        if m["n_done"] != m["N"] or sorted(int(x) for x in np.load(d / "done_all.npy")) != list(range(m["N"])):
            err.append(f"{d.name}: incomplete (n_done {m['n_done']} / N {m['N']})")
        for k in names:
            p = d / FILES[k]
            if not p.exists() or p.stat().st_size != m["N"] * row_bytes(m, k):
                err.append(f"{d.name}/{FILES[k]}: size {p.stat().st_size if p.exists() else None} != {m['N']} rows x {row_bytes(m, k)}")
    if row0 != ref["shard"]["N_global"]:
        err.append(f"blocks cover {row0} rows != global {ref['shard']['N_global']} rows")
    sids = [s for m in metas for s in m["sids"]]
    if any(x >= y for x, y in zip(sids, sids[1:])):
        err.append("sids are not strictly increasing (duplicates or wrong block order)")
    if not no_tr:
        zs = [np.load(d / "zgray.npy") for d in dirs]
        if any(not np.array_equal(zs[0], z) for z in zs[1:]):
            err.append("zgray.npy differs between blocks")
    if err:
        for e in err:
            log("error: " + e)
        return 2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    clash = [FILES[k] for k in names if (out / FILES[k]).exists()] + [x for x in ("meta.json", "done_all.npy") if (out / x).exists()]
    if clash and not a.force:
        log(f"target {out} already contains {clash}; not overwritten (use --force)")
        return 2
    log(f"{n} blocks -> {out}: {ref['shard']['N_global']} rows, arrays {names}")
    t0, sha = time.time(), {}
    for k in names:
        h = hashlib.sha256() if a.sha else None
        tmp = out / f".{FILES[k]}.merging"
        with open(tmp, "wb") as w:
            for d in dirs:
                with open(d / FILES[k], "rb") as r:
                    while chunk := r.read(a.chunk_mb << 20):
                        w.write(chunk)
                        if h:
                            h.update(chunk)
        os.replace(tmp, out / FILES[k])
        if h:
            sha[FILES[k]] = h.hexdigest()
        log(f"{FILES[k]} merged: {(out / FILES[k]).stat().st_size / 2 ** 30:.2f} GiB, {time.time() - t0:.0f} s")
    if not no_tr:
        np.save(out / "zgray.npy", zs[0])
    for i, d in enumerate(dirs):
        for p in d.glob("check_n*_s*.json"):
            (out / f"check_nm{i}_{p.name[len('check_'):]}").write_text(p.read_text())
    np.save(out / "done_merged.npy", np.arange(len(sids), dtype=np.int64))
    stub = [{"sid": s, "video": {"frames": f}} for m in metas for s, f in zip(m["sids"], m["clip_frames"])]
    shapes = {"vid": ((len(sids),) + tuple(ref["shape"][1:]), np.uint16)}
    meta = write_meta(out, stub, int(ref["window_frames"]), int(ref["F"]), shapes, int(ref["height"]), int(ref["width"]), tuple(ref["token_grid"]),
                      ref["censored"], ref["tr_dtype"], extra={"no_tr": True} if no_tr else None)
    meta["merge"] = {"from": [{"dir": d.name, "i": m["shard"]["i"], "row0": m["shard"]["row0"], "row1": m["shard"]["row1"], "n_done": m["n_done"]}
                              for d, m in zip(dirs, metas)], "sha256": sha, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))
    log(f"done: {meta['N']} rows, n_done {meta['n_done']}, {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
