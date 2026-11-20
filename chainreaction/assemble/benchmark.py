"""Benchmark selection: one held-out new-view video per base test scene.

The 515 base scenes (frozen/benchmark/base_scenes.txt) cover every test mechanism with at least one uncensored clip
(test scenes whose canonical clip is shorter than 168 frames). For each base scene the benchmark takes the new view
`<scene>__v<k>` with the smallest k that exists in the test split of the assembled data; the canonical side view is used
only if a scene has no new view, and a scene with neither is skipped. ChainReaction-52K yields 514 videos from
368 mechanisms (one base scene, N118_fx_058, has no accepted view). The halves A/B follow the frozen halves of the base
scenes.

    python -m chainreaction.assemble benchmark --data <assembled root>     # writes <root>/splits/benchmark*.txt

Outputs (default directory <root>/splits): benchmark.txt (all videos), benchmark_A.txt / benchmark_B.txt (halves) and
the diagnostic lists benchmark_{side,new,E}.txt.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

FROZEN = Path(__file__).resolve().parents[1] / "frozen" / "benchmark"


def read_list(p: Path) -> list:
    return [s for s in p.read_text().split() if s]


def write_list(p: Path, sids: list) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(s + "\n" for s in sids))


def select(rows: dict, test: set, base: list, halves: list) -> tuple:
    """The 515 base scenes -> [(scene, side-view sid or None, new-view sid or None, half)]; new view = the test-split view
        <scene>__v<k> with the smallest k.
    """
    views = defaultdict(list)
    for s in test:
        if "__v" in s:
            o, k = s.rsplit("__v", 1)
            if k.isdigit():
                views[o].append((int(k), s))
    half_of = {c: h for h, lst in enumerate(halves) for c in lst}
    out = []
    for c in base:
        side = c if c in test else None
        nv = min(views[c])[1] if views.get(c) else None
        out.append((c, side, nv, half_of.get(c)))
    return out


def build_lists(sel: list, with_side: bool = False, early_n: int = 100) -> tuple:
    """Turn select() output into the benchmark lists (same rule as the original evaluation-pack builder)."""
    lists = {"all": [], "A": [], "B": [], "side": [], "new": [], "E": []}
    n_e = 0
    none_both = []
    for c, side, nv, h in sel:
        got = [s for s in (side, nv) if s] if with_side else [nv or side] if (nv or side) else []
        if not got:
            none_both.append(c)
            continue
        lists["all"] += got
        lists["AB"[h]] += got
        if h == 0 and n_e < early_n:
            lists["E"] += got
            n_e += 1
        lists["side"] += [s for s in got if "__v" not in s]
        lists["new"] += [s for s in got if "__v" in s]
    return lists, none_both


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="assembled data root (metadata.jsonl + splits/split.json or splits/split_v3_id.json)")
    ap.add_argument("--base", default=str(FROZEN / "base_scenes.txt"))
    ap.add_argument("--halves", default=str(FROZEN / "base_scenes_A.txt") + "," + str(FROZEN / "base_scenes_B.txt"))
    ap.add_argument("--early-n", type=int, default=100, help="subset E = the first N base scenes of half A")
    ap.add_argument("--with-side", action="store_true", help="also take the canonical side view of each base scene")
    ap.add_argument("--out", default="", help="output directory (default: <data>/splits)")
    a = ap.parse_args(argv)
    data = Path(a.data)
    out_dir = Path(a.out) if a.out else data / "splits"
    rows = {}
    with open(data / "metadata.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows[r["sid"]] = r
    sp_path = data / "splits/split.json"
    if not sp_path.exists():
        sp_path = data / "splits/split_v3_id.json"
    split = json.loads(sp_path.read_text(encoding="utf-8"))
    test = set(split["sids"]["test"]) & set(rows)
    base = read_list(Path(a.base))
    halves = [read_list(Path(p)) for p in a.halves.split(",")]
    if sorted(base) != sorted(s for h in halves for s in h):
        print("[benchmark] the two halves do not add up to the base scenes")
        return 2
    lists, none_both = build_lists(select(rows, test, base, halves), a.with_side, a.early_n)
    for k, v in lists.items():
        write_list(out_dir / ("benchmark.txt" if k == "all" else f"benchmark_{k}.txt"), v)
    print(json.dumps({"n": {k: len(v) for k, v in lists.items()}, "scenes_without_view": none_both}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
