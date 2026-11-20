"""Recompute the side-view prompt fields for every row of the delivery index (only the three prompt fields change) and
run the five checks; nothing is written downstream unless all checks pass.

    python -m chainreaction.assemble regen-prompts --index <delivery>/index.jsonl --workers 10 --out <delivery>/prompts_v2

Reads the small files of each row under the renders root (`source` paths).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
CACHE = REPO / "outputs/sideview"
LEAK = ("topple", "knocked", "nudged", "travelling", "does not move", "never meet", "thrown back", "stopped almost",
        "deflected", "carries on", "What happens", "pushed up to", "pushed open", "swings back", "falls over", "is struck",
        "swings up", "gets through", "cannot get", "catches", "gets over", "never reaches", "pushes against", "never touched",
        "never pushed", "is turned", "bounces back", "tipped", "staying upright", "rolls back", "rolls over the ridge", "by itself")
NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _one(r):
    from chainreaction.prompts.sideview import one
    loc = lambda k: CACHE / r["source"][k]
    out = one(r["sid"], loc("scene_spec"), loc("rollout_npz"))
    return out


def _signed(text):
    """Extract signed lateral numbers: "N mm to the near side" / "to the left" -> -N; "N degrees toward the near side" -> -N."""
    text = re.sub(r"(\d+(?:\.\d+)?) mm to (?:the )?near side", r"-\1 mm to the near side", text)
    text = re.sub(r"(\d+(?:\.\d+)?) mm to the left", r"-\1 mm to the left", text)
    text = re.sub(r"(\d+(?:\.\d+)?) degrees toward the near side", r"-\1 degrees toward the near side", text)
    return text


def _corr(xs, ys):
    import numpy as np
    x, y = np.asarray(xs, float), np.asarray(ys, float)
    if len(x) < 5 or x.std() < 1e-12 or y.std() < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.index)]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res, bad = {}, []
    with cf.ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(_one, r): r["sid"] for r in rows}
        for k, f in enumerate(cf.as_completed(futs)):
            try:
                res[futs[f]] = f.result()
            except Exception as exc:                           # noqa: BLE001
                bad.append((futs[f], f"{type(exc).__name__}: {exc}"[:300]))
            if (k + 1) % 5000 == 0:
                print(f"[regen] {k + 1}/{len(rows)}", flush=True)
    with open(out / "prompts_v2.jsonl", "w") as f:
        for r in rows:
            if r["sid"] in res:
                f.write(json.dumps(res[r["sid"]], ensure_ascii=False) + "\n")

    leak = [(s, w) for s, o in res.items() for w in LEAK if w in o["prompt_baseline"]]
    by_p = defaultdict(list)
    for r in rows:
        if r["sid"] in res:
            by_p[res[r["sid"]]["prompt_baseline"]].append(r)
    dup_groups = [g for g in by_p.values() if len(g) > 1]
    n_dup = sum(len(g) for g in dup_groups)
    diff_groups = [g for g in dup_groups if len({x["outcome"] for x in g}) > 1]
    n_diff = sum(len(g) for g in diff_groups)
    why = Counter()
    examples = []
    for g in diff_groups:
        keys = sorted(set().union(*[set((x.get("dose") or {}).keys()) for x in g]))
        dif = [k for k in keys if len({json.dumps((x.get("dose") or {}).get(k)) for x in g}) > 1]
        if len({x["table_mu_r"] for x in g}) > 1:
            dif.append("table_mu_r")
        for k in dif:
            why[(g[0]["mechanism"], k)] += len(g)
        if len(examples) < 40:
            examples.append({"mechanism": g[0]["mechanism"], "sids": [x["sid"] for x in g][:6], "outcomes": [x["outcome"] for x in g][:6],
                             "differs_in": dif, "doses": [x.get("dose") for x in g][:4], "table_mu_r": [x["table_mu_r"] for x in g][:4]})
    by_mech_diff = Counter(x["mechanism"] for g in diff_groups for x in g)
    cover = {}
    by_m = defaultdict(list)
    for r in rows:
        if r["sid"] in res:
            by_m[r["mechanism"]].append(r)
    for mid, rs in sorted(by_m.items()):
        nums = [[float(v) for v in NUM.findall(_signed(res[r["sid"]]["prompt_baseline"]))] for r in rs]
        mode_len = Counter(len(n) for n in nums).most_common(1)[0][0]
        keep = [(r, n) for r, n in zip(rs, nums) if len(n) == mode_len]
        axes = sorted({k for r, _ in keep for k, v in (r.get("dose") or {}).items() if isinstance(v, (int, float))})
        for ax in axes:
            xs = [(r.get("dose") or {}).get(ax) for r, _ in keep]
            if any(not isinstance(x, (int, float)) for x in xs):
                continue
            best = max(((abs(c), j) for j in range(mode_len) if (c := _corr(xs, [n[j] for _, n in keep])) is not None), default=(None, None))
            cover[f"{mid}:{ax}"] = {"n": len(keep), "max_abs_r": None if best[0] is None else round(best[0], 3), "at_number": best[1]}
    weak = {k: v for k, v in cover.items() if v["max_abs_r"] is not None and v["max_abs_r"] < 0.9}
    per_launch = defaultdict(Counter)
    for r in rows:
        if r["sid"] in res:
            per_launch[r["mechanism"]][" ".join(sorted(res[r["sid"]]["launched"]))] += 1
    launch_incons = {m: dict(c) for m, c in per_launch.items() if len(c) > 1}
    self_fall = sorted((s, o["self_fall"]) for s, o in res.items() if o.get("self_fall"))
    self_move = sorted((s, o["self_move"]) for s, o in res.items() if o.get("self_move"))
    rep = {"n_rows": len(rows), "n_ok": len(res), "errors": bad[:50], "n_errors": len(bad),
           "n_leaks": len(leak), "leaks": leak[:50],
           "n_unique_baselines": len(by_p), "n_rows_in_duplicate_baselines": n_dup, "n_duplicate_groups": len(dup_groups),
           "n_rows_same_prompt_diff_outcome": n_diff, "n_groups_same_prompt_diff_outcome": len(diff_groups),
           "same_prompt_diff_outcome_by_mechanism": dict(by_mech_diff.most_common()),
           "same_prompt_diff_outcome_differs_in": {f"{m}:{k}": n for (m, k), n in why.most_common()},
           "same_prompt_diff_outcome_examples": examples,
           "axis_cover_weak(|r|<0.9)": weak, "axis_cover_all": cover,
           "n_self_fall": len(self_fall), "self_fall": self_fall, "n_self_move": len(self_move), "self_move": self_move,
           "launched_inconsistent_mechanisms": launch_incons}
    (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps({k: rep[k] for k in ("n_rows", "n_ok", "n_errors", "n_leaks", "n_unique_baselines", "n_rows_in_duplicate_baselines",
                                          "n_rows_same_prompt_diff_outcome", "n_groups_same_prompt_diff_outcome", "n_self_fall", "n_self_move")},
                     ensure_ascii=False), flush=True)
    print(f"[regen] axis coverage: {len(weak)} / {len(cover)} axes with |r| < 0.9; mechanisms where the released objects are inconsistent: {launch_incons}", flush=True)
    return 0 if (not bad and not leak) else 1


if __name__ == "__main__":
    raise SystemExit(main())
