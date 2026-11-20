"""Whole-mechanism re-render plan after the main side-view run: for affected mechanisms, all items of the main plan
(unchanged) plus newly expanded candidates (batch "fx"). Runs locally, no simulation.

    python -m chainreaction.sampling.plan_fixup --mids <mechanisms> --configs <expansion configs.json> \\
        --physics-changed V003,V008,V018 --out data/plans/plan_fixup.json

Whole mechanisms are re-rendered because the framing is the union over all rendered items of a mechanism: rendering
only the new items would change the camera with the batch (the camera could leak the outcome). Deduplication happens
in the render driver's finalisation (frame-aligned, in batch order). --physics-changed: mechanisms whose scene code
changed the physics; their old level / expect values are cleared (labels always come from the final-round simulation).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def _key(mid, cfg, t):
    return (mid, json.dumps(cfg, sort_keys=True), None if t is None else round(float(t), 6))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mids", required=True, help="comma-separated mechanism ids, or @file")
    ap.add_argument("--configs", nargs="+", required=True, help="configs.json of the local expansion (expand_driver output)")
    ap.add_argument("--base-plan", default=str(REPO / "data/plans/plan_sideview.json"))
    ap.add_argument("--physics-changed", default="", help="mechanisms whose scene code changed the physics: level / expect of old items are cleared")
    ap.add_argument("--fill", action="append", default=[],
                    help="mechanisms with a new axis: missing keys of old items are filled with the original geometry, e.g. 'N051,N052:xb=0.0' (repeatable); afterwards every item's keys must match the mechanism's axes")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mids = (Path(a.mids[1:]).read_text() if a.mids.startswith("@") else a.mids).replace("\n", ",").split(",")
    mids = [m.strip() for m in mids if m.strip()]
    changed = {m.strip() for m in a.physics_changed.split(",") if m.strip()}
    assert changed <= set(mids), f"--physics-changed contains mechanisms not in --mids: {sorted(changed - set(mids))}"
    from chainreaction.sim.lint_names import check as lint_names
    bad = lint_names(mids)
    assert not bad, f"mechanism names do not match the built bodies, fix them first: {bad}"

    fill = {}
    for f in a.fill:
        ms, kv = f.split(":"); k, v = kv.split("=")
        for m in ms.split(","):
            fill.setdefault(m.strip(), {})[k.strip()] = float(v)
    base = json.loads(Path(a.base_plan).read_text())["items"]
    items = []
    for it in base:
        if it["mid"] in mids:
            it = dict(it)
            if it["mid"] in changed:
                it["level"] = None; it["expect"] = None
            if it["mid"] in fill:
                it["cfg"] = {**fill[it["mid"]], **it["cfg"]}
            items.append(it)
    taken = {_key(it["mid"], it["cfg"], it["table_mu_r"]) for it in items}
    C = []
    for p in a.configs:
        C.extend(json.loads(Path(p).read_text()))
    stray = sorted({c["mid"] for c in C} - set(mids))
    assert not stray, f"expansion candidates of mechanisms not in --mids: {stray[:5]}"
    seen: Counter = Counter(); n_dup = 0
    for c in C:
        if _key(c["mid"], c["cfg"], c.get("table_mu_r")) in taken:
            n_dup += 1; continue
        k = seen[c["mid"]]; seen[c["mid"]] += 1
        items.append({"sid": f"{c['mid']}_fx_{k:03d}", "mid": c["mid"], "cfg": c["cfg"], "table_mu_r": c.get("table_mu_r"),
                      "level": c.get("level"), "expect": c.get("expect"), "batch": "fx", "w": 1.0})
    assert max(seen.values(), default=0) <= 999, "more than 999 new candidates for one mechanism; three-digit ids are not enough"
    sids = [it["sid"] for it in items]
    assert len(sids) == len(set(sids)), "duplicate sid"
    from chainreaction.sim.spec import REGISTRY, load_all
    load_all()
    bad = [(it["sid"], sorted(set(it["cfg"]) ^ set(REGISTRY[it["mid"]].axes))) for it in items if set(it["cfg"]) != set(REGISTRY[it["mid"]].axes)]
    assert not bad, f"{len(bad)} configurations whose keys do not match the mechanism's axes (use --fill for new keys of old items): {bad[:5]}"
    from chainreaction.sim.gates import b10_props_on_table
    from chainreaction.sim.world import World
    off = [it["sid"] for it in items if not b10_props_on_table(REGISTRY[it["mid"]].build(dict(it["cfg"]), World()))[0]]
    if off:
        print(f"{len(off)} items have props extending beyond the table and are left out: {off[:8]}")
        items = [it for it in items if it["sid"] not in set(off)]
    miss = [m for m in mids if not any(it["mid"] == m for it in items)]
    assert not miss, f"these mechanisms have neither old items nor new candidates: {miss}"
    assert all(it.get("table_mu_r") is not None for it in items), "items without a table friction tier (the visual layer chooses the table by it)"

    by = Counter((it["mid"], it["batch"]) for it in items)
    out = Path(a.out) if Path(a.out).is_absolute() else REPO / a.out
    out.write_text(json.dumps({"kind": "chainreaction.sideview.plan", "round": "fx", "mids": mids, "physics_changed": sorted(changed),
                               "note": "re-render after the main run: affected mechanisms re-rendered as a whole (old items 5k/r1/r2/r3 + newly expanded fx); frame-aligned deduplication in the finalisation, no water level",
                               "items": items}, ensure_ascii=False))
    print(f"{len(mids)} mechanisms: old items {sum(1 for it in items if it['batch'] != 'fx')}, new candidates {sum(seen.values())} (identical to old items, skipped {n_dup}) -> {len(items)} items -> {out}")
    for m in mids:
        print(f"  {m}: " + " ".join(f"{b} {by[(m, b)]}" for b in ("5k", "r1", "r2", "r3", "fx") if by[(m, b)]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
