"""Input packs for generation outside the dataset (your own first frames and prompts).

A pack is a directory with ``items.jsonl`` (one JSON object per line with at least ``id``,
``prompt`` and ``first_frame``, a path relative to the pack) and the first-frame images.
Seeds: seed index k -> ``k * 100003 + sum(bytes(id))``; output name ``<id>.mp4`` for k = 0
and ``<id>__s<k>.mp4`` otherwise.
"""
from __future__ import annotations

import json
from pathlib import Path


def load_items(pack: Path, ids_file: str = "") -> list:
    """Items of one pack, optionally restricted to (and ordered by) the ids in ``ids_file``."""
    items = [json.loads(ln) for ln in (pack / "items.jsonl").read_text().splitlines() if ln.strip()]
    if ids_file:
        want = [s for s in Path(ids_file).read_text().split() if s]
        by = {it["id"]: it for it in items}
        bad = [s for s in want if s not in by]
        if bad:
            raise KeyError(f"{len(bad)} ids of the list are not in the input pack, e.g. {bad[:3]}")
        items = [by[s] for s in want]
    return items


def ext_combos(packs: str, seeds: str, ids_file: str = "") -> list:
    """Comma-separated pack directories + seed indices -> [(pack dir, item, seed index)] in a fixed order (ranks take ``[rank::world]``)."""
    ids = set(Path(ids_file).read_text().split()) if ids_file else None
    ks = [int(x) for x in seeds.split(",") if x.strip()]
    return [(Path(p), it, k) for p in packs.split(",") if p for k in ks for it in load_items(Path(p)) if ids is None or it["id"] in ids]


def out_name(iid: str, k: int) -> str:
    """File name for seed index k: k = 0 -> ``<id>.mp4``, otherwise ``<id>__s<k>.mp4``."""
    return f"{iid}.mp4" if k == 0 else f"{iid}__s{k}.mp4"


def seed_of(iid: str, k: int) -> int:
    """Per-item seed: k * 100003 + byte sum of the id (same rule as the dataset path)."""
    return k * 100003 + sum(iid.encode())
