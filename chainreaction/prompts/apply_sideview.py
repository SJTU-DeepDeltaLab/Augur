"""Write the recomputed prompt fields and the known issues back into the side-view delivery index; the previous prompts
are saved, all other fields of the index are unchanged.

    python -m chainreaction.assemble apply-prompts --delivery <delivery dir>

Reads index.jsonl, prompts_v2/{prompts_v2.jsonl, report.json} (regen-prompts) and known_defects.json (label-recheck);
writes index.jsonl (prompt fields, outcome_recheck, known_issues) and the check counts of summary.json.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

HIST_NAME = "prompts_v1_2026-09-27.jsonl"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delivery", required=True)
    a = ap.parse_args()
    D = Path(a.delivery)
    rows = [json.loads(line) for line in open(D / "index.jsonl")]
    rep = json.loads((D / "prompts_v2/report.json").read_text())
    assert rep["n_errors"] == 0 and rep["n_leaks"] == 0 and rep["n_ok"] == len(rows), "the regen report did not pass; not writing back"
    v2 = {json.loads(line)["sid"]: json.loads(line) for line in open(D / "prompts_v2/prompts_v2.jsonl")}
    assert set(v2) == {r["sid"] for r in rows}, "sids of the new prompts and of the index differ"
    kd = json.loads((D / "known_defects.json").read_text())

    hist = D / "_history" / HIST_NAME
    if hist.exists():
        assert all(r.get("prompt_version") == "v2" for r in rows[:50]), f"{hist} exists but the index is not yet updated; check first"
    else:
        assert all("prompt_version" not in r for r in rows), "the index already has prompt_version; it is not the first version and cannot be saved as such"
        hist.parent.mkdir(parents=True, exist_ok=True)
        with open(hist, "w") as f:
            for r in rows:
                f.write(json.dumps({"sid": r["sid"], "prompt_version": "v1", "prompt_baseline": r["prompt_baseline"],
                                    "prompt_oracle": r["prompt_oracle"], "outcome_clause": r["outcome_clause"],
                                    "released_objects": r["released_objects"], "resting_objects": r["resting_objects"]},
                                   ensure_ascii=False) + "\n")

    issues = {r["sid"]: [] for r in rows}
    for code in ("target_falls_by_itself", "target_moves_by_itself", "target_placed_off_board"):
        for s in kd[code]["sids"]:
            if s in issues:
                issues[s].append(code)
    recheck = {}
    for code, key in (("outcome_label_final_velocity_noise", "outcome_label_unreliable"), ("outcome_label_net_degenerate", "outcome_label_degenerate")):
        for s, v in kd[code]["recheck"].items():
            if s not in issues:
                continue
            recheck[s] = v
            if v not in ("miss", "no_meet"):
                issues[s].append(key)
    out = []
    for r in rows:
        p = v2[r["sid"]]
        r = dict(r)
        r.update({"prompt_version": p["prompt_version"], "prompt_baseline": p["prompt_baseline"], "prompt_oracle": p["prompt_oracle"],
                  "outcome_clause": p["outcome_clause"], "released_objects": p["launched"], "resting_objects": p["resting"],
                  "known_issues": issues[r["sid"]]})
        if r["sid"] in recheck:
            r["outcome_recheck"] = recheck[r["sid"]]
        out.append(r)
    tmp = D / "index.jsonl.tmp"
    with open(tmp, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(D / "index.jsonl")

    from chainreaction.prompts.regen_sideview import LEAK
    summ = json.loads((D / "summary.json").read_text())
    leak = [(r["sid"], w) for r in out for w in LEAK if w in r["prompt_baseline"]]
    summ["baseline_prompt_leaks"], summ["n_baseline_leaks"] = leak[:20], len(leak)
    summ["prompt_version"] = "v2"
    summ["prompt_checks"] = {k: rep[k] for k in ("n_errors", "n_leaks", "n_unique_baselines", "n_rows_in_duplicate_baselines",
                                                 "n_rows_same_prompt_diff_outcome", "n_groups_same_prompt_diff_outcome")}
    summ["prompt_checks"]["axis_cover_weak(|r|<0.9)"] = len(rep["axis_cover_weak(|r|<0.9)"])
    summ["prompt_checks"]["axis_cover_total"] = len(rep["axis_cover_all"])
    summ["known_issues"] = dict(Counter(c for v in issues.values() for c in v))
    summ["n_rows_with_known_issues"] = sum(1 for v in issues.values() if v)
    (D / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    print(json.dumps({"rows": len(out), "leaks": len(leak), "known_issues": summ["known_issues"],
                      "rows_with_issues": summ["n_rows_with_known_issues"], "history": str(hist)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
