"""Last assembly step: write the split and benchmark files under the names read by the method package and the reader.

    python -m chainreaction.assemble finalize --data <assembled root>

Writes into <root>/splits:
    split.json       byte copy of split_v3_id.json ({"sids": {"train": [...], "val": [...], "test": [...]}, ...})
    benchmark.txt    the benchmark videos (514 for ChainReaction-52K), plus benchmark_A.txt / benchmark_B.txt
Existing files are left unchanged unless --force is given.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="assembled data root (metadata.jsonl, splits/split_v3_id.json)")
    ap.add_argument("--force", action="store_true", help="overwrite existing split.json / benchmark lists")
    a = ap.parse_args(argv)
    sp = Path(a.data) / "splits"
    src, dst = sp / "split_v3_id.json", sp / "split.json"
    if a.force or not dst.exists():
        if not src.exists():
            ap.error(f"{src} not found (run the multiview / offcenter / merge assembly first)")
        shutil.copyfile(src, dst)
        print(f"[finalize] {dst}")
    if a.force or not (sp / "benchmark.txt").exists():
        from chainreaction.assemble import benchmark
        rc = benchmark.main(["--data", str(a.data)])
        if rc:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
