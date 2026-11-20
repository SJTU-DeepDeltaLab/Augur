"""Lint of the outcome classifiers: direction / net momentum must not be judged from the velocity in the last frame of
the full simulation.

    python -m chainreaction.sim.lint_classifiers          # non-zero exit with file:line on problems

After 7 s objects have long stopped and the last-frame velocity is residual noise (< 3 cm/s). Two label families were
affected and are re-labelled by chainreaction/assemble/label_recheck.py; directions must be judged from the
displacement over a period after the collision or the velocity at a time shortly after it.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BAD = re.compile(r"""(\bV\[-1\s*,|lin_vel"\]\s*\)?\s*\[-1|\bvel\[-1\s*,|lin_vel"\]\[-1)""")


def main() -> int:
    hits = []
    for p in sorted(HERE.glob("mech_*.py")):
        for i, line in enumerate(p.read_text().splitlines(), 1):
            if BAD.search(line) and "lint: ok" not in line:
                hits.append(f"{p.name}:{i}: {line.strip()[:120]}")
    for h in hits:
        print(h)
    print(f"[lint_classifiers] {len(hits)} uses of the last-frame velocity" + (" (known cases are handled by label_recheck; historical classifiers are unchanged, new mechanisms must not do this)" if hits else ""))
    return 1 if hits else 0


if __name__ == "__main__":
    raise SystemExit(main())
