"""Final-round simulation before rendering: one chunk of plan items per process.

    python chainreaction/sim/roll_chunk.py --items <chunk.json> --seconds 7.0 --out <receipt.json>

Every item goes through chainreaction.sim.rollout.roll (build -> simulate -> cut -> save npz -> gates -> outcome).
The label comes from this rollout, i.e. the one that produced the video, not from the expansion run.

One process per chunk because Genesis occasionally segfaults (rc=-11): a crash loses only this chunk, and the driver
re-runs a chunk whose receipt is missing. Output directories come from CHAINREACTION_ROLL_DIR / CHAINREACTION_SPEC_DIR
(set by the driver).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--seconds", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert os.environ.get("CHAINREACTION_ROLL_DIR"), "CHAINREACTION_ROLL_DIR is not set (the driver sets the rollout output directory)"
    from chainreaction.sim import engine, rollout
    # dt is a calibrated quantity (1/4800; 1/800 makes collisions create energy); any other value invalidates the trajectories
    assert abs(engine.DT - 1.0 / 4800.0) < 1e-12, f"the simulation step was changed to {engine.DT}; it must be 1/4800"
    items = json.loads(Path(a.items).read_text())
    t0 = time.time(); recs = []
    for it in items:
        rec = rollout.roll((it["sid"], it["mid"], it["cfg"], a.seconds, it.get("table_mu_r")))
        recs.append(rec)
    tmp = Path(a.out + ".tmp")
    tmp.write_text(json.dumps(recs, ensure_ascii=False))
    tmp.replace(a.out)                                        # write then rename: the driver treats an existing receipt as a finished chunk
    bad = sum(1 for r in recs if r.get("error") or r.get("gate_fail"))
    print(f"[roll] {len(recs)} items, {bad} rejected, {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
