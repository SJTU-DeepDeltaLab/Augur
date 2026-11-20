"""Full side-view re-render plan: the earlier 5k batch + round 1 + round 2 + a top-up batch (round-2 candidates that were
not in the round-2 plan), rendered in one run. Runs locally, no simulation.

    python -m chainreaction.sampling.plan_sideview --target 31000 --audit data/audit/audit_report_2026-09-24b.json \\
        --out data/plans/plan_sideview.json

Everything is re-rendered in one run so that every mechanism has one framing (union over all its items; separate
batches would change the camera and could leak the outcome) and deduplication happens on the final-round trajectories.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def _key(mid, cfg, t):
    return (mid, json.dumps(cfg, sort_keys=True), None if t is None else round(float(t), 6))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, required=True, help="total after deduplication (with a margin for estimation error)")
    ap.add_argument("--audit", required=True, help="audit report (read together with its _rows.jsonl and _lookalike_drop.txt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--r3-keep-old", type=float, default=None,
                    help="measured keep rate of the top-up batch for older mechanisms (measure_topup_keep.py); default: the keep rate of round-2 items of older mechanisms")
    a = ap.parse_args()
    v5k = [json.loads(ln) for ln in open(REPO / "data/batch5k/metadata.jsonl")]
    r1 = json.loads((REPO / "data/plans/plan_round1_dedup.json").read_text())["items"]
    r2 = json.loads((REPO / "data/plans/plan_round2.json").read_text())["items"]
    C = []
    for p in sorted(glob.glob(str(REPO / "data/expand/round2/*/configs.json"))):
        C.extend(json.loads(Path(p).read_text()))

    items = []
    for r in v5k:
        assert r["sid"].startswith(r["mechanism"] + "_d"), r["sid"]
        items.append({"sid": r["mechanism"] + "_5k_d" + r["sid"][len(r["mechanism"]) + 2:], "orig_sid": r["sid"], "mid": r["mechanism"],
                      "cfg": r["dose"], "table_mu_r": r.get("table_mu_r"), "level": r.get("level"), "expect": r.get("expect_outcome"), "batch": "5k"})
    for it in r1:
        items.append({**{k: it[k] for k in ("sid", "mid", "cfg", "table_mu_r", "level", "expect")}, "batch": "r1"})
    for it in r2:
        items.append({**{k: it[k] for k in ("sid", "mid", "cfg", "table_mu_r", "level", "expect")}, "batch": "r2"})
    taken = {_key(it["mid"], it["cfg"], it["table_mu_r"]) for it in items}
    seen: dict = {}
    n_r3_skip = 0
    for c in sorted(C, key=lambda r: r["mid"]):
        k = seen.get(c["mid"], 0); seen[c["mid"]] = k + 1
        if _key(c["mid"], c["cfg"], c.get("table_mu_r")) in taken:
            n_r3_skip += 1; continue
        items.append({"sid": f"{c['mid']}_r3_{k:03d}", "mid": c["mid"], "cfg": c["cfg"], "table_mu_r": c.get("table_mu_r"),
                      "level": c.get("level"), "expect": c.get("expect"), "batch": "r3"})
    sids = Counter(it["sid"] for it in items)
    assert max(sids.values()) == 1, f"sid collision: {[s for s, n in sids.items() if n > 1][:5]}"

    ap_ = Path(a.audit)
    rows = [json.loads(ln) for ln in open(str(ap_).replace(".json", "_rows.jsonl"))]
    dropped = set(Path(str(ap_).replace(".json", "_lookalike_drop.txt")).read_text().split())
    v5_by = Counter(r["mechanism"] for r in v5k)
    kept5 = Counter(r["mechanism"] for r in v5k if r["sid"] not in dropped)
    rend = defaultdict(lambda: [0, 0])
    for r in rows:
        b = "r1" if r["rnd"] == 1 else "r2"
        rend[(b, r["mid"])][0] += 1
        rend[(b, r["mid"])][1] += int(r["sid"] not in dropped)
    new_m = {m for m in {it["mid"] for it in items} if v5_by[m] == 0 and not rend.get(("r1", m))}

    def rate(b, m):
        n, k = rend.get((b, m), (0, 0))
        if n >= 10:
            return k / n
        fam = [(nn, kk) for (bb, mm), (nn, kk) in rend.items() if bb == b and mm[:3] == m[:3]]
        if sum(x for x, _ in fam) >= 20:
            return sum(y for _, y in fam) / sum(x for x, _ in fam)
        grp = [(nn, kk) for (bb, mm), (nn, kk) in rend.items() if bb == b and ((mm in new_m) == (m in new_m))]
        return sum(y for _, y in grp) / max(sum(x for x, _ in grp), 1)

    c1 = Counter(it["mid"] for it in r1); c2 = Counter(it["mid"] for it in r2)
    c3 = Counter(it["mid"] for it in items if it["batch"] == "r3")
    mids = sorted({it["mid"] for it in items})
    base = {}
    for m in mids:
        k1 = rend[("r1", m)][1] if rend.get(("r1", m)) else c1[m] * rate("r1", m)
        base[m] = kept5[m] + k1 + c2[m] * rate("r2", m)
    r2_old = [(rend[k][0], rend[k][1]) for k in rend if k[0] == "r2" and k[1] not in new_m]
    r2_new = [(rend[k][0], rend[k][1]) for k in rend if k[0] == "r2" and k[1] in new_m]
    q_old = sum(y for _, y in r2_old) / max(sum(x for x, _ in r2_old), 1)
    if a.r3_keep_old is not None:
        q_old = a.r3_keep_old
    q_new = sum(y for _, y in r2_new) / max(sum(x for x, _ in r2_new), 1)
    sup3 = {m: c3[m] * (q_new if m in new_m else q_old) for m in mids}
    tot_base = sum(base.values())
    need = a.target - tot_base

    def fill(W):
        return sum(min(sup3[m], max(0.0, W - base[m])) for m in mids)
    W = 0
    while fill(W) < need and W < 1000:
        W += 1
    for it in items:
        m = it["mid"]
        if it["batch"] == "r3":
            it["w"] = round(min(1.0, max(0.0, W - base[m]) / c3[m]) * (q_new if m in new_m else q_old), 4) if c3[m] else 0.0
        elif it["batch"] == "5k":
            it["w"] = round(kept5[m] / max(v5_by[m], 1), 4)
        else:
            it["w"] = round(rate(it["batch"], m), 4)
    est_total = tot_base + fill(W)
    out = Path(a.out) if Path(a.out).is_absolute() else REPO / a.out
    out.write_text(json.dumps({"kind": "chainreaction.sideview.plan", "round": "all", "water_level_r3": W, "target": a.target,
                               "note": "5k + round 1 + round 2 + top-up batch re-rendered in one run; frame-aligned deduplication in the finalisation (5k -> r1 -> r2 -> r3); top-up batch filled up to the water level",
                               "items": items}, ensure_ascii=False))
    rep = {"items_by_batch": dict(Counter(it["batch"] for it in items)), "r3_skipped_exact_dup": n_r3_skip,
           "keep_rate": {"r1_measured": round(sum(v[1] for k, v in rend.items() if k[0] == "r1") / max(sum(v[0] for k, v in rend.items() if k[0] == "r1"), 1), 4),
                         "5k_measured": round(sum(kept5.values()) / len(v5k), 4), "r3_old (top-up batch, older mechanisms)": round(q_old, 4), "r2_new (round-2 new mechanisms; also used for new mechanisms of the top-up batch)": round(q_new, 4)},
           "est_kept_before_r3": round(tot_base), "water_level_r3": W, "est_r3_fill": round(fill(W)), "est_total": round(est_total),
           "est_render_weight_sum": round(sum(it["w"] for it in items)), "mechs": len(mids), "new_mechs": len(new_m)}
    Path(str(out).replace(".json", "_report.json")).write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps(rep, ensure_ascii=False))
    print(f"plan {len(items)} items -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
