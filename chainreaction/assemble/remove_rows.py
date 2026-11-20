"""Remove rows from the side-view delivery index by known_issues code; removed rows are saved, the index and summary are
recomputed.

    python -m chainreaction.assemble remove-rows --delivery <delivery dir> \\
        --codes target_falls_by_itself,target_moves_by_itself,target_placed_off_board \\
        --tag placement_defects --expect 534 --reason "placement defects"
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
from collections import Counter
from pathlib import Path


def summarize(rows: list, old: dict) -> dict:
    """Recompute the count fields with the same rules as deliver_sideview's summary; provenance fields are kept."""
    per = Counter(r["mechanism"] for r in rows)
    out = dict(old)
    out.update({"n_videos": len(rows), "n_mechanisms": len(per),
                "by_task": dict(Counter(r["task"] for r in rows)),
                "by_batch": dict(Counter(str(r["batch"]) for r in rows)),
                "per_mechanism": dict(sorted(per.items())),
                "per_mechanism_lt10": sorted(m for m, n in per.items() if n < 10),
                "tiers": dict(Counter(str(r["table_mu_r"]) for r in rows)),
                "outcomes_per_mechanism": {m: dict(Counter(r["outcome"] for r in rows if r["mechanism"] == m)) for m in sorted(per)}})
    ki = Counter(c for r in rows for c in (r.get("known_issues") or []))
    out["known_issues"] = dict(ki)
    out["n_rows_with_known_issues"] = sum(1 for r in rows if r.get("known_issues"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delivery", required=True)
    ap.add_argument("--codes", required=True, help="comma-separated known_issues codes; rows matching any of them are removed")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--reason", required=True)
    ap.add_argument("--expect", type=int, default=None)
    a = ap.parse_args()
    D = Path(a.delivery)
    codes = {c.strip() for c in a.codes.split(",") if c.strip()}
    rows = [json.loads(line) for line in open(D / "index.jsonl")]
    log_p = D / "removed.json"
    log = json.loads(log_p.read_text()) if log_p.exists() else []
    assert a.tag not in {e["tag"] for e in log}, f"tag {a.tag} was already removed once (see removed.json)"
    seen = Counter(c for r in rows for c in (r.get("known_issues") or []))
    assert codes <= set(seen), f"codes not present in the index: {sorted(codes - set(seen))}"
    drop = [r for r in rows if codes & set(r.get("known_issues") or [])]
    keep = [r for r in rows if not codes & set(r.get("known_issues") or [])]
    assert len(drop) + len(keep) == len(rows)
    if a.expect is not None:
        assert len(drop) == a.expect, f"{len(drop)} rows would be removed, --expect is {a.expect}; nothing written"
    hist = D / "_history" / f"removed_{a.tag}.jsonl"
    assert not hist.exists(), f"{hist} already exists"
    hist.parent.mkdir(parents=True, exist_ok=True)
    with open(hist, "w") as f:
        for r in drop:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    entry = {"tag": a.tag, "date_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "reason": a.reason, "codes": sorted(codes),
             "n": len(drop), "n_before": len(rows), "n_after": len(keep),
             "by_mechanism": dict(Counter(r["mechanism"] for r in drop).most_common()),
             "by_code": {c: sum(1 for r in drop if c in (r.get("known_issues") or [])) for c in sorted(codes)},
             "rows_file": str(hist.relative_to(D)), "sids": sorted(r["sid"] for r in drop)}
    log.append(entry)
    log_p.write_text(json.dumps(log, ensure_ascii=False, indent=1))
    tmp = D / "index.jsonl.tmp"
    with open(tmp, "w") as f:
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(D / "index.jsonl")
    summ = json.loads((D / "summary.json").read_text())
    summ = summarize(keep, summ)
    summ.setdefault("not_included", {})[f"removed:{a.tag}"] = len(drop)
    summ["removed_log"] = "removed.json"
    (D / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    print(json.dumps({k: entry[k] for k in ("tag", "n", "n_before", "n_after", "by_mechanism", "by_code")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
