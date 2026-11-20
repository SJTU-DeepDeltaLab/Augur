"""Train / validation / test split of the side-view scenes. Deterministic: same index + same seed -> same split.

    python -m chainreaction.assemble split --mode id --seed v30k-split-v3-id --version split_v3_id --label recheck \\
        --meta <side-view metadata.jsonl> --out chainreaction/frozen/splits/split_sideview.json

Mode "id" (used for ChainReaction-52K): within every mechanism and outcome (outcome_recheck where present, otherwise
outcome), the scenes are ordered by a seeded hash and an offset; 5% go to test, 3% to validation, the rest to
training. Mode "ood" additionally holds out whole design groups (not used). Tags (multi-contact, long, no contact,
single-outcome mechanisms, small mechanisms) are recorded for reporting only. All views of a scene inherit its split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

CATS = {
    "collision chains": ["v2-9", "v2-10", "v2-11", "v2-12", "v2-13", "v2-14", "v2-19", "v2-20", "v2-22", "v3-N2"],
    "single collisions and rear-end hits": ["v2-1", "v2-2", "v2-3", "v2-4", "v2-5", "v3-N7"],
    "track geometry": ["v2-6", "v2-7", "v2-8", "v2-21", "v3-N6", "v3-N12", "v3-N13", "v3-N14"],
    "basins and ridges": ["v3-N1", "v3-N3", "v3-N4", "v3-N21", "v3-N24"],
    "hanging plates and gates": ["v3-N11", "v3-N17", "v3-N19", "v3-N20", "v3-N22", "v3-N23"],
    "pendulums": ["v2-15", "v2-16", "v2-17", "v2-18", "v3-N5"],
    "standing posts": ["v3-N8", "v3-N9"],
    "blocks on ramps": ["v3-N18"],
    "launch ramps (legacy set)": ["Legacy"],
}
TEST_CATS = ["collision chains", "single collisions and rear-end hits", "track geometry", "basins and ridges", "hanging plates and gates", "pendulums"]
VAL_CATS = ["collision chains", "track geometry", "hanging plates and gates"]
MIN_GROUP = 300
VAL_MAX_GROUP = 900
P_TEST, P_VAL = 0.05, 0.03


def u01(*parts) -> float:
    """Deterministic pseudo-random number in [0, 1) depending only on the seed and the strings."""
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:15], 16) / float(16 ** 15)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--seed", default="v30k-split-v1")
    ap.add_argument("--mode", default="ood", choices=["ood", "id"],
                    help="ood = whole design groups held out + stratified split of the seen mechanisms; id = all groups in training, stratified within mechanisms only")
    ap.add_argument("--p-test", type=float, default=P_TEST)
    ap.add_argument("--p-val", type=float, default=P_VAL)
    ap.add_argument("--version", default="", help="version name written into the file (default: split_v1 for ood, split_v2_id for id)")
    ap.add_argument("--label", default="recheck", choices=["recheck", "outcome"],
                    help="outcome used for stratification: recheck = outcome_recheck where present (re-labelled families), otherwise outcome")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.meta)]
    lab = (lambda r: r.get("outcome_recheck", r["outcome"])) if a.label == "recheck" else (lambda r: r["outcome"])
    gkey = lambda r: r["group"].split(" ")[0]
    by_g = defaultdict(list)
    for r in rows:
        by_g[gkey(r)].append(r)
    listed = [g for gs in CATS.values() for g in gs]
    assert sorted(listed) == sorted(by_g), f"category table and index design groups differ: extra {sorted(set(listed) - set(by_g))}, missing {sorted(set(by_g) - set(listed))}"
    assert len(listed) == len(set(listed))

    held_test, held_val = {}, {}
    for cat in (CATS if a.mode == "ood" else []):
        cands = sorted((g for g in CATS[cat] if len(by_g[g]) >= MIN_GROUP), key=lambda g: u01(a.seed, "group", g))
        if cat in TEST_CATS:
            held_test[cat] = cands.pop(0)
        if cat in VAL_CATS:
            held_val[cat] = next(g for g in cands if len(by_g[g]) <= VAL_MAX_GROUP)
    held = {g: "test_heldout" for g in held_test.values()} | {g: "val_heldout" for g in held_val.values()}
    name_test, name_val = ("test_seen", "val_seen") if a.mode == "ood" else ("test", "val")

    split = {}
    by_mc = defaultdict(list)
    for r in rows:
        g = gkey(r)
        if g in held:
            split[r["sid"]] = held[g]
        else:
            by_mc[(r["mechanism"], lab(r))].append(r["sid"])
    for (mid, oc), sids in by_mc.items():
        sids = sorted(sids, key=lambda s: u01(a.seed, "sid", s))
        off = u01(a.seed, "offset", mid, oc)
        for rank, s in enumerate(sids):
            q = (rank + off) / len(sids)
            split[s] = name_test if q < a.p_test else (name_val if q < a.p_test + a.p_val else "train")
    assert len(split) == len(rows)

    per_mech = Counter(r["mechanism"] for r in rows)
    outs_mech = defaultdict(set)
    for r in rows:
        outs_mech[r["mechanism"]].add(lab(r))
    tags = defaultdict(list)
    for r in rows:
        npair = len(r["ground_truth"]["contact_pairs"])
        if npair >= 2:
            tags["multihop"].append(r["sid"])
        if npair == 0:
            tags["no_contact"].append(r["sid"])
        if r["video"]["duration_s"] - 0.3 > 3.0:
            tags["long"].append(r["sid"])
        if len(outs_mech[r["mechanism"]]) < 2:
            tags["single_outcome_mech"].append(r["sid"])
        if per_mech[r["mechanism"]] < 10:
            tags["small_mech"].append(r["sid"])
    sids_by = defaultdict(list)
    for s, sp in sorted(split.items()):
        sids_by[sp].append(s)
    mech_split = defaultdict(set)
    for r in rows:
        mech_split[r["mechanism"]].add(split[r["sid"]])
    heldout_mechs = sorted(m for m, sp in mech_split.items() if sp & {"test_heldout", "val_heldout"})
    assert all(len(mech_split[m]) == 1 for m in heldout_mechs), "a held-out group's mechanism appears in another split"
    cnt = {sp: len(v) for sp, v in sorted(sids_by.items())}
    tag_cnt = {sp: {t: len(set(v) & set(sids_by[sp])) for t, v in tags.items()} for sp in sids_by}
    out = {"version": a.version or ("split_v1" if a.mode == "ood" else "split_v2_id"), "mode": a.mode, "seed": a.seed, "source": str(a.meta),
           "n_rows": len(rows), "stratify_label": ("outcome_recheck if present, else outcome" if a.label == "recheck" else "outcome"),
           "rules": {"categories": CATS, "test_heldout_from": TEST_CATS, "val_heldout_from": VAL_CATS, "min_group_size": MIN_GROUP, "val_max_group_size": VAL_MAX_GROUP,
                     "seen_test_frac": a.p_test, "seen_val_frac": a.p_val,
                     "note": ("held-out groups are excluded from training entirely; " if a.mode == "ood" else "in-distribution: all design groups and mechanisms are in training; validation / test held out within every mechanism, stratified by outcome; ") + "validation only for model selection, test only once at the end; the fixed clip length (121 frames) is applied in the training / evaluation code, independent of the split."},
           "heldout_groups": {"test": held_test, "val": held_val},
           "heldout_mechanisms": {"test": sorted(m for m in heldout_mechs if "test_heldout" in mech_split[m]),
                                  "val": sorted(m for m in heldout_mechs if "val_heldout" in mech_split[m])},
           "counts": cnt, "tag_counts": tag_cnt, "sids": dict(sids_by), "tags": {t: sorted(v) for t, v in tags.items()}}
    p = Path(a.out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False))
    print(json.dumps({k: out[k] for k in ("heldout_groups", "counts", "tag_counts")}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
