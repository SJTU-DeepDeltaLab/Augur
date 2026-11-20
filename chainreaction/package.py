"""Turn an assembled data root into a release directory (low-priority helper; the code release ships no data).

    python -m chainreaction.package --data <assembled root> --out <release dir> [--link hard|copy] [--shard-gb 4]

The layout of the assembled root is kept, so the method package and chainreaction.dataset read both the same way:
    videos/<sid>.mp4  first_frames/<sid>.png  rollouts/<sid>.npz  render_meta/<sid>.json  specs/<sid>.json
    depth/<sid>__{depth0,depth0_ray,props0}.npy (off-center views)
    metadata.jsonl                rows without render-output paths and planning fields; `files` relative; `v2` kept
    prompts.jsonl                 sid, short prompt (used for training), long prompt
    annotations/outcome_text.jsonl  outcome-revealing text (prompt_oracle, outcome_clause), kept apart on purpose
    splits/split.json  splits/{train,val,test}.txt  splits/benchmark.txt (+ _A, _B)  LICENSES/  MANIFEST.sha256  [shards/*.tar]
All views of a scene share one trajectory file (hard links when --link hard).

Rows lose the fields that point into the render outputs (`source`, `task`) and the planning fields; everything
else is copied unchanged. Strings with non-ASCII characters are counted in the report (data written by the release
code is plain English; files from older generator versions must be converted before packaging).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tarfile
from pathlib import Path

import numpy as np

FROZEN = Path(__file__).resolve().parent / "frozen"
NON_ASCII = re.compile(r"[^\x00-\x7f]")
DROP_ROW_KEYS = {"obs", "source", "task", "planned_level", "planned_expect", "prompt_oracle", "outcome_clause"}
OUTCOME_TEXT_KEYS = ("prompt_oracle", "outcome_clause")
LICENSE_TEXT = """ChainReaction-52K third-party assets
===================================

Textures and HDR environment maps: Poly Haven (https://polyhaven.com), CC0 1.0 (public domain).
Static everyday props in the off-center views: Google Scanned Objects (Copyright 2020 Google LLC),
CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Attribution: "Google Scanned Objects: A High-Quality
Dataset of 3D Scanned Household Items", Downs et al., ICRA 2022. The per-object list is in props.csv when provided.
Project-made meshes and procedurally drawn plastic patterns: CC0 1.0.
Rendered with Blender (GPL-3.0; not redistributed here). Simulated with Genesis (Apache-2.0).
"""


def clean(obj, stats: dict):
    """Count (but keep) strings with non-ASCII characters in a JSON value."""
    if isinstance(obj, dict):
        return {clean(k, stats) if isinstance(k, str) else k: clean(v, stats) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean(v, stats) for v in obj]
    if isinstance(obj, str) and NON_ASCII.search(obj):
        stats["non_ascii_strings"] = stats.get("non_ascii_strings", 0) + 1
    return obj


def clean_npz(src: Path, dst: Path, stats: dict) -> None:
    z = np.load(src, allow_pickle=True)          # `pendulums` is an object array of names
    arrs = {k: z[k] for k in z.files}
    for k, a in arrs.items():
        if a.dtype.kind in "UO" and any(isinstance(x, str) and NON_ASCII.search(x) for x in a.ravel()):
            stats["non_ascii_strings"] = stats.get("non_ascii_strings", 0) + 1
    with open(dst, "wb") as f:
        np.savez(f, **arrs)


def place(src: Path, dst: Path, link: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if link == "hard":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copyfile(src, dst)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="assembled data root (metadata.jsonl, files, splits/split.json or split_v3_id.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--link", choices=("hard", "copy"), default="hard", help="media files: hard link (same file system) or copy")
    ap.add_argument("--no-short-prompt", action="store_true", help="do not compute the short prompt (faster smoke runs)")
    ap.add_argument("--shard-gb", type=float, default=0.0, help="also write tar shards of about this size (0 = no shards)")
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(s) for s in (data / "metadata.jsonl").read_text().splitlines() if s.strip()]
    stats: dict = {}
    meta_f = open(out / "metadata.jsonl", "w")
    prom_f = open(out / "prompts.jsonl", "w")
    (out / "annotations").mkdir(exist_ok=True)
    outc_f = open(out / "annotations/outcome_text.jsonl", "w")
    for r in rows:
        sid, scene = r["sid"], r["sid"].split("__")[0]
        f = r.get("files") or {}
        files = {}
        for key, rel in f.items():
            src = data / rel
            if not src.exists():
                continue
            if key == "rollout_npz":
                dst = out / rel
                shared = out / "rollouts" / ".scenes" / f"{scene}.npz"
                if not shared.exists():
                    shared.parent.mkdir(parents=True, exist_ok=True)
                    clean_npz(src, shared, stats)
                place(shared, dst, a.link)
            elif key in ("render_meta", "scene_spec"):
                dst = out / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(json.dumps(clean(json.loads(src.read_text()), stats)))
            else:
                dst = out / rel
                place(src, dst, a.link)
            files[key] = str(dst.relative_to(out))
        if not a.no_short_prompt:
            from chainreaction.dataset import short_prompt
            short = short_prompt(r)
        else:
            short = None
        prom_f.write(json.dumps({"sid": sid, "short": short, "long": r.get("prompt_baseline")}) + "\n")
        outc_f.write(json.dumps({"sid": sid, **{k: r.get(k) for k in OUTCOME_TEXT_KEYS}}) + "\n")
        row = {k: v for k, v in r.items() if k not in DROP_ROW_KEYS}
        if isinstance(row.get("group"), str):
            row["group"] = row["group"].split(" ")[0]
        row["files"] = files
        row = clean(row, stats)
        meta_f.write(json.dumps(row) + "\n")
    for fh in (meta_f, prom_f, outc_f):
        fh.close()
    sp_src = next(p for p in (data / "splits/split.json", data / "splits/split_v3_id.json") if p.exists())
    sp = json.loads(sp_src.read_text())
    (out / "splits").mkdir(exist_ok=True)
    (out / "splits/split.json").write_text(json.dumps(clean(sp, stats)))
    for k in ("train", "val", "test"):
        (out / "splits" / f"{k}.txt").write_text("".join(s + "\n" for s in sp["sids"].get(k, [])))
    have = {r["sid"] for r in rows}
    for name in ("benchmark.txt", "benchmark_A.txt", "benchmark_B.txt"):
        src = data / "splits" / name
        lst = [s for s in (src if src.exists() else FROZEN / "benchmark" / name).read_text().split() if s in have]
        (out / "splits" / name).write_text("".join(s + "\n" for s in lst))
    (out / "LICENSES").mkdir(exist_ok=True)
    (out / "LICENSES/ASSETS.txt").write_text(LICENSE_TEXT)
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "MANIFEST.sha256" and "shards" not in p.parts
                   and ".scenes" not in p.parts)
    with open(out / "MANIFEST.sha256", "w") as f:
        for p in files:
            f.write(f"{sha256(p)}  {p.relative_to(out)}\n")
    if a.shard_gb > 0:
        lim, n, cur, tf = a.shard_gb * 1e9, 0, 0.0, None
        (out / "shards").mkdir(exist_ok=True)
        for p in files:
            if tf is None or cur > lim:
                if tf is not None:
                    tf.close()
                tf = tarfile.open(out / "shards" / f"chainreaction-{n:04d}.tar", "w")
                n, cur = n + 1, 0.0
            tf.add(p, arcname=str(p.relative_to(out)))
            cur += p.stat().st_size
        if tf is not None:
            tf.close()
    print(json.dumps({"rows": len(rows), "files": len(files), "cleaning": stats}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
