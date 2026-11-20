"""Side-view delivery index: combines the outputs of several side-view render runs into one index, with metadata and
prompt fields per row. Reads only the small files (npz / spec / render.json / meta) of each render output directory.

    python -m chainreaction.assemble deliver-sideview --cache <renders root> --main <main run dir name> \\
        --layers <run>:<plan>,<run>:<plan>,... --out <delivery dir>

Whole mechanisms are taken from one run (= one framing): the first layer (highest priority first) whose plan lists
the mechanism, otherwise the main run. Excluded: the N10 family (physically impossible smooth plates) and items whose
props extend beyond the table (chainreaction/frozen/sideview/exclude_props_off_table.json). Each row records its source
files relative to the renders root (`source`). Afterwards run regen-prompts (five checks), label-recheck and
apply-prompts, then remove-rows for placement defects.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
N10 = {f"N10{i}" for i in range(10)}


def _row(args):
    sid, mid, task, shard, it, vdir, description, group = args
    import numpy as np
    from chainreaction.prompts.sideview import one as prompt
    from chainreaction.assemble.contacts import _is_obj_contact
    rj = json.loads((vdir / f"{sid}__render.json").read_text())
    sp = json.loads((vdir / f"{sid}__spec.json").read_text())
    z = np.load(vdir / f"{sid}.npz", allow_pickle=True)
    names = [str(x) for x in z["names"]]
    try:
        fc = json.loads(str(z["frame_contacts"]))
    except Exception:                                          # noqa: BLE001
        fc = []
    pairs, n_cf = set(), 0
    for fr in fc:
        hit = [k for k in fr if _is_obj_contact(k)]
        if hit:
            n_cf += 1; pairs.update(hit)
    hinged = sorted({str(v) for v in z["pendulums"]} - {o["logical_id"] for o in sp["objects"] if o.get("real_world_role") == "pendulum_bob"}) \
        if "pendulums" in z.files else []
    by = {o.get("logical_id"): o for o in sp.get("objects", [])}
    objs = [{"id": nm, "shape": by.get(nm, {}).get("shape"), "role": ("hinged_plate" if nm in hinged else by.get(nm, {}).get("real_world_role")),
             "material": by.get(nm, {}).get("contact_role"), "mass_kg": round(float(z["mass"][i]), 6),
             "size_xyz_m": by.get(nm, {}).get("size_xyz_m"), "radius_m": by.get(nm, {}).get("radius_m"),
             "start_position_m": by.get(nm, {}).get("position_m"), "pivot_m": by.get(nm, {}).get("pivot_m")} for i, nm in enumerate(names)]
    pr = prompt(sid, spec_path=vdir / f"{sid}__spec.json", npz_path=vdir / f"{sid}.npz")
    base = f"{task}/videos/{mid}/{sid}"
    return {"sid": sid, "mechanism": mid, "mechanism_description": description, "group": group, "task": task, "batch": it.get("batch"),
            "dose": it.get("cfg"), "table_mu_r": it.get("table_mu_r"), "outcome": it.get("outcome"),
            "planned_level": it.get("level"), "planned_expect": it.get("expect"), "t_main_s": it.get("t_main"),
            "video": {"frames": int(rj.get("frames") or 0), "fps": 24, "duration_s": round(int(rj.get("frames") or 0) / 24, 3),
                      "resolution": rj.get("resolution")},
            "camera": rj.get("camera"), "visual_layer": sp.get("visual_layer"), "objects": objs,
            "ground_truth": {"n_frames_video": int(z["positions"].shape[0]),
                             "n_frames_full": int(z["full_positions"].shape[0]) if "full_positions" in z.files else None,
                             "contact_pairs": sorted(pairs), "n_frames_with_contact": n_cf, "hinged_plates": hinged},
            "prompt_version": pr["prompt_version"],
            "prompt_baseline": pr["prompt_baseline"], "prompt_oracle": pr["prompt_oracle"], "outcome_clause": pr["outcome_clause"],
            "released_objects": pr["launched"], "resting_objects": pr["resting"],
            "known_issues": (["target_falls_by_itself"] if pr.get("self_fall") else []) + (["target_moves_by_itself"] if pr.get("self_move") else [])
            + (["target_placed_off_board"] if "tgt_at" in (it.get("cfg") or {}) and "run" in (it.get("cfg") or {})
               and it["cfg"]["tgt_at"] > it["cfg"]["run"] else []),
            "source": {"mp4": base + ".mp4", "first_frame": base + "__f0.png", "rollout_npz": base + ".npz",
                    "scene_spec": base + "__spec.json", "render_meta": base + "__render.json"}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="main")
    ap.add_argument("--layers", default="", help="layers above the main run, highest priority first: 'run:plan,run:plan,...'")
    ap.add_argument("--cache", default=str(REPO / "outputs/sideview"))
    ap.add_argument("--exclude-sids", default=str(REPO / "chainreaction/frozen/sideview/exclude_props_off_table.json"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from chainreaction.sim.spec import REGISTRY, load_all
    load_all()
    layers = []
    for x in [x.strip() for x in a.layers.split(",") if x.strip()]:
        tid, plan = x.split(":", 1)
        layers.append((tid, set(json.loads((REPO / plan if not Path(plan).is_absolute() else Path(plan)).read_text())["mids"])))
    tids = [a.main] + [t for t, _ in layers]
    assert len(tids) == len(set(tids)), f"duplicate run names: {tids}"
    excl = set(json.loads(Path(a.exclude_sids).read_text())) if Path(a.exclude_sids).exists() else set()
    metas = defaultdict(dict)
    for tid in tids:
        for mp in Path(a.cache).glob(f"{tid}/meta/*.json"):
            metas[tid][mp.stem] = (tid, json.loads(mp.read_text()))
    jobs, drop = [], Counter()
    for mid in sorted(set().union(*[set(metas[t]) for t in tids])):
        if mid in N10:
            drop["N10 family"] += sum(1 for _ in metas[a.main].get(mid, (None, {"items": []}))[1]["items"]); continue
        tid = next((t for t, ms in layers if mid in ms), a.main)
        if mid not in metas[tid]:
            drop[f"{tid} does not contain this mechanism (not rendered yet)"] += 1; continue
        shard, m = metas[tid][mid]
        vdir = Path(a.cache) / tid / "videos" / mid
        M = REGISTRY.get(mid)
        for it in m.get("items", []):
            sid = it["sid"]
            if sid in excl:
                drop["prop_off_table"] += 1; continue
            if not (vdir / f"{sid}.npz").exists():
                drop["small files not available locally (maybe not rendered yet)"] += 1; continue
            jobs.append((sid, mid, tid, shard, it, vdir, getattr(M, "description", ""), getattr(M, "group", "")))
    print(f"[deliver] {len(jobs)} items taken; not taken {dict(drop)}", flush=True)
    rows, bad = [], []
    with cf.ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(_row, j): j[0] for j in jobs}
        for f in cf.as_completed(futs):
            try:
                rows.append(f.result())
            except Exception as exc:                           # noqa: BLE001
                bad.append((futs[f], f"{type(exc).__name__}: {exc}"[:200]))
    rows.sort(key=lambda r: r["sid"])
    from chainreaction.prompts.regen_sideview import LEAK
    leak = [(r["sid"], w) for r in rows for w in LEAK if w in (r["prompt_baseline"] or "")]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "index.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    per = Counter(r["mechanism"] for r in rows)
    summ = {"n_videos": len(rows), "n_mechanisms": len(per), "layers": {"main": a.main, "above_main_high_to_low": [x.strip() for x in a.layers.split(",") if x.strip()]},
            "by_task": dict(Counter(r["task"] for r in rows)),
            "by_batch": dict(Counter(str(r["batch"]) for r in rows)), "per_mechanism": dict(sorted(per.items())),
            "per_mechanism_lt10": sorted(m for m, n in per.items() if n < 10), "tiers": dict(Counter(str(r["table_mu_r"]) for r in rows)),
            "outcomes_per_mechanism": {m: dict(Counter(r["outcome"] for r in rows if r["mechanism"] == m)) for m in sorted(per)},
            "not_included": dict(drop), "row_errors": bad[:20], "baseline_prompt_leaks": leak[:20], "n_baseline_leaks": len(leak)}
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    print(f"[deliver] wrote {len(rows)} rows / {len(per)} mechanisms -> {out}; errors {len(bad)}; baseline prompts revealing the outcome {len(leak)}", flush=True)
    if bad:
        print("  e.g.:", bad[:3])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
