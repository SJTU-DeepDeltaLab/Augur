"""Lay out the side-view dataset directory from the delivery index: one directory per file kind, file name = sid, hard
links to the render outputs (same file system).

    python -m chainreaction.assemble pack-sideview --index <delivery>/index.jsonl --mirror <renders root> --out data/sideview

Outputs: videos/<sid>.mp4, first_frames/<sid>.png, rollouts/<sid>.npz, specs/<sid>.json, render_meta/<sid>.json,
metadata.jsonl (index rows + files with relative paths), prompts.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
RENDERS = "outputs/sideview"
LAYOUT = {"mp4": ("videos", ".mp4"), "first_frame": ("first_frames", ".png"), "rollout_npz": ("rollouts", ".npz"),
          "scene_spec": ("specs", ".json"), "render_meta": ("render_meta", ".json")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--mirror", default=RENDERS, help="renders root (the `source` paths of the index are relative to it)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=32)
    a = ap.parse_args()
    idx = Path(a.index); out = Path(a.out)
    rows = [json.loads(line) for line in open(idx)]
    sids = [r["sid"] for r in rows]
    assert len(sids) == len(set(sids)), "duplicate sid"
    for d, _ in LAYOUT.values():
        (out / d).mkdir(parents=True, exist_ok=True)
    jobs = [(os.path.join(a.mirror, r["source"][k]), str(out / d / (r["sid"] + ext))) for r in rows for k, (d, ext) in LAYOUT.items()]

    def link(sd):
        src, dst = sd
        if not os.path.exists(src):
            return "source_missing", dst
        if os.path.lexists(dst):
            return ("already_linked", dst) if os.path.samefile(src, dst) else ("target_exists_differs", dst)
        os.link(src, dst)
        return "new_link", dst
    res, bad = Counter(), []
    with ThreadPoolExecutor(a.threads) as ex:
        for i, (st, dst) in enumerate(ex.map(link, jobs), 1):
            res[st] += 1
            if st not in ("new_link", "already_linked"):
                bad.append((st, dst))
            if i % 40000 == 0:
                print(f"[pack] {i}/{len(jobs)} {dict(res)}", flush=True)
    print(f"[pack] links: {dict(res)}", flush=True)
    if bad:
        print(f"[pack] {len(bad)} wrong, e.g. {bad[:5]}", flush=True)
        return 1
    with open(out / "metadata.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps({**r, "files": {k: f"{d}/{r['sid']}{ext}" for k, (d, ext) in LAYOUT.items()}}, ensure_ascii=False) + "\n")
    with open(out / "prompts.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps({"sid": r["sid"], "prompt_version": r.get("prompt_version", "v1"),
                                "prompt_baseline": r["prompt_baseline"], "prompt_oracle": r["prompt_oracle"],
                                "outcome_clause": r["outcome_clause"], "launched": r["released_objects"], "resting": r["resting_objects"]},
                               ensure_ascii=False) + "\n")
    src_dir = idx.parent
    shutil.copy2(src_dir / "summary.json", out / "summary.json")
    shutil.copy2(src_dir / "README.md", out / "README.md")
    acc = out / "acceptance"; (acc / "audit_by_task").mkdir(parents=True, exist_ok=True)
    for name in ("verify.json", "audit_mp4.json"):
        shutil.copy2(src_dir / name, acc / name)
    if (src_dir / "prompts_v2" / "report.json").exists():
        shutil.copy2(src_dir / "prompts_v2" / "report.json", acc / "prompts_v2_report.json")
    if (src_dir / "known_defects.json").exists():
        shutil.copy2(src_dir / "known_defects.json", out / "known_defects.json")
    for p in sorted((src_dir / "audit_by_task").glob("*")):
        shutil.copy2(p, acc / "audit_by_task" / p.name)
    for d, ext in LAYOUT.values():
        names = [p for p in os.scandir(out / d) if p.name.endswith(ext)]
        nl = sum(1 for p in names if p.stat().st_nlink >= 2)
        print(f"[pack] {d}/: {len(names)} files, of which {nl} hard links (index {len(rows)} rows)", flush=True)
        assert len(names) == len(rows) == nl, d
    print(f"[pack] done {out}: {len(rows)} rows x 5 files + metadata.jsonl / prompts.jsonl / summary.json / README.md / acceptance/", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
