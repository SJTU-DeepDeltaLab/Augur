"""Name check: the material + shape words in a mechanism's description (e.g. steel ball, wooden block, plastic hinged
plate) must match the dynamic bodies that are actually built. Builds scenes only, no simulation.

    python -m chainreaction.sim.lint_names                    # all mechanisms in chainreaction/frozen/sampling/mids_round2.txt
    python -m chainreaction.sim.lint_names --only V004,N111
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

MAT = {"steel": "steel", "glass": "glass", "rubber": "rubber", "plastic": "nylon", "nylon": "nylon", "wood": "wood",
       "wooden": "wood"}
SHAPE = {"pendulum bob": "pend", "hinged plate": "hinge", "gate": "hinge", "cylinder": "cylinder", "disc": "cylinder",
         "ring": "cylinder", "ball": "sphere", "block": "box", "domino": "box"}
# one modifier word may sit between the material and the shape word (large / small / lying / standing ...)
PAT = re.compile(r"\b(steel|glass|rubber|plastic|nylon|wooden|wood)\s+"
                 r"(?:(?:large|small|long|longer|lying|standing|wide|short|low|resting|sliding|thin|tall|narrow)\s+)?"
                 r"(pendulum bob|hinged plate|gate|cylinder|disc|ring|ball|block|domino)(?:e?s)?\b")


def check(mids) -> list:
    """Returns [(mechanism, description, matched words, problem, actual bodies)]; empty = everything matches."""
    from chainreaction.sim.spec import REGISTRY, load_all
    from chainreaction.sim.world import World
    load_all()
    bad = []
    for mid in mids:
        m = REGISTRY[mid]
        description = getattr(m, "description", "") or ""
        try:
            w = m.build({k: ax.at(0.5) for k, ax in m.axes.items()}, World())
        except Exception as exc:                               # noqa: BLE001
            bad.append((mid, description, "", f"cannot build at the axis midpoints: {str(exc)[:80]}", [])); continue
        objs = ([(b.shape, b.mat, b.name) for b in w.bodies] + [("pend", p.mat, p.name) for p in w.pendulums]
                + [("hinge", h.mat, h.name) for h in w.hinges])
        for mm in PAT.finditer(description):
            mat, sh = MAT[mm.group(1)], SHAPE[mm.group(2)]
            cand = [o for o in objs if o[0] == sh]
            if not cand:
                bad.append((mid, description, mm.group(0), "no dynamic body of this shape", objs))
            elif not any(o[1] == mat for o in cand):
                bad.append((mid, description, mm.group(0), "material mismatch", cand))
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    mids = [x.strip() for x in (a.only or (REPO / "chainreaction/frozen/sampling/mids_round2.txt").read_text()).split(",") if x.strip()]
    bad = check(mids)
    for b in bad:
        print(b)
    print(f"[lint_names] {len(mids)} mechanisms, {len(bad)} name/body mismatches")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
