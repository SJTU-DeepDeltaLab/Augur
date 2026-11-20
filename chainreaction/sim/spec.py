"""Mechanism template contract: how the scene programs are written and how they expand into many scenes.

Every mechanism is written once, and its variation is delegated to declared expansion axes:

    mechanism template = topology (how objects are placed) + expansion axes (which quantities vary and over which range)
                         + outcome classifier (which outcome class a trajectory belongs to)

With these three parts, expansion is mechanical:
  1. bisect along the *decision axis* to find where the outcome flips;
  2. sample Easy / Near / Boundary levels on both sides of the boundary, so outcomes are balanced;
  3. spread the remaining axes with a Latin hypercube and deduplicate in parameter space (Poisson disk);
  4. after simulation, deduplicate again by event graph and trajectory.

## Example

    @mechanism(
        mid="M001", bodies=2,
        description="<short description>",
        observables=["C", "T", "D"],
        axes={
            "m_ratio": Axis(0.25, 4.0, scale="log", why="mass ratio decides who recoils"),
            "v_ratio": Axis(0.4, 2.5, why="speed ratio shifts the collision point"),
            "e_pair":  Axis(0.20, 0.95, why="restitution sets the separation speed"),
            "delta":   Axis(0.0, 0.85, unit="R", decision=True,
                            why="offset: 0 is head-on, close to 1 is a graze"),
        },
    )
    def m001(p, w):
        w.ball("A", x=-0.18, v=(+p.vA, 0, 0), r=p.rA, e=p.e_pair)
        w.ball("B", x=+0.18, v=(-p.vB, 0, 0), r=p.rB, e=p.e_pair,
               y=p.delta * (p.rA + p.rB))
        return w

    @classifier("M001")
    def _(tr):
        return "separate" if tr.rel_speed_after > 0.05 else "together"

## Hard constraints (all checked automatically by the gates)

  * at most 4 dynamic rigid bodies; static environment parts do not count
  * no intervention during the clip (no hands, motors or sustained external forces)
  * main event within 0.8-3.2 s, secondary events <= 4.5 s
  * table restitution <= 0.03; no bouncing back into the air after landing
  * no walls around the scene; side walls only where a mechanism needs them
  * heavier objects must not be knocked away by lighter ones; objects must not change lane without cause;
    struck objects must move; cylinders get spin damping (5-15 rad/s^2) so they do not keep spinning
  * balls and cylinders carry a visible surface pattern so that rolling is visible

`description` is a short English description of the mechanism; lint_names checks its material and shape words
against the bodies that are actually built.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal


@dataclass(frozen=True)
class Axis:
    """One expansion axis.

        lo/hi      value range; must be a range measured to matter (ranges chosen by intuition are often flat).
        scale      "lin" | "log"; use log for quantities spanning orders of magnitude (mass or inertia ratios).
        unit       documentation only, e.g. "R" = in units of the object radius.
        decision   whether this is a *decision axis*: changing it monotonically flips the outcome. Every mechanism has
                   at least one; automatic expansion bisects along it and samples Easy/Near/Boundary on both sides.
        why        why the axis matters.
    """
    lo: float
    hi: float
    scale: Literal["lin", "log"] = "lin"
    unit: str = ""
    decision: bool = False
    why: str = ""

    def at(self, u: float) -> float:
        """u in [0,1] -> actual value."""
        u = min(1.0, max(0.0, float(u)))
        if self.scale == "log":
            return math.exp(math.log(self.lo) + u * (math.log(self.hi) - math.log(self.lo)))
        return self.lo + u * (self.hi - self.lo)

    def u_of(self, v: float) -> float:
        if self.scale == "log":
            return (math.log(v) - math.log(self.lo)) / (math.log(self.hi) - math.log(self.lo))
        return (v - self.lo) / (self.hi - self.lo)


@dataclass
class Mechanism:
    mid: str
    bodies: int
    description: str
    axes: dict[str, Axis]
    observables: list[str]
    build: Callable
    classify: Callable | None = None
    group: str = ""
    notes: str = ""
    # Expected outcome classes (2 for binary mechanisms, all of them for multi-class ones).
    outcomes: list[str] = field(default_factory=list)
    # Geometric variant of a parent mechanism: variants get their own base video but share the parent fingerprint,
    # so first-level deduplication treats them as the same mechanism.
    variant_of: str = ""
    # Explicit gate waivers {gate name: reason}; the reason is mandatory. Some mechanisms test exactly what a gate assumes
    # should not happen (e.g. a thin disc rolling on its edge must curve, which the "unexplained lane change" gate would
    # flag), so waivers are declared per mechanism instead of loosening the gate for everyone.
    #
    waive_gates: dict = field(default_factory=dict)
    # Claims (gate G9): what the mechanism says happens must actually happen in the trajectory. Grammar and verbs:
    # see claims.py. The other gates only check that forbidden things do not happen.
    claims: list[str] = field(default_factory=list)
    # Per-mechanism gate thresholds (not a waiver: the gate still runs with a different threshold), e.g. a pendulum hitting
    # a fixed target has its impact time fixed at T/4 by physics.
    gate_kwargs: dict = field(default_factory=dict)

    def fingerprint(self) -> str:
        return self.variant_of or self.mid

    def check_waivers(self) -> None:
        for g, why in (self.waive_gates or {}).items():
            if not str(why).strip():
                raise ValueError(f"{self.mid} waives {g} without a reason; empty waiver reasons are not allowed")

    def decision_axis(self) -> str:
        for k, a in self.axes.items():
            if a.decision:
                return k
        raise ValueError(f"{self.mid}: no decision axis declared; automatic expansion cannot find a boundary. Declare at least one Axis(decision=True)")


REGISTRY: dict[str, Mechanism] = {}

# Mechanisms written before claims became mandatory; this list may only shrink.
_GF_FILE = Path(__file__).resolve().parents[1] / "frozen/claims_grandfathered.txt"
_GRANDFATHERED = frozenset(
    ln.strip() for ln in (_GF_FILE.read_text().splitlines() if _GF_FILE.exists() else [])
    if ln.strip() and not ln.startswith("#"))


def mechanism(*, mid: str, bodies: int, description: str, axes: dict[str, Axis],
              observables: list[str], outcomes: list[str] | None = None,
              group: str = "", notes: str = "", variant_of: str = "",
              waive_gates: dict | None = None, claims: list[str] | None = None,
              gate_kwargs: dict | None = None):
    """Register a mechanism template.

        `claims` is mandatory for new mechanisms; older mechanisms are exempted through `_GRANDFATHERED`,
        a list that may only shrink.
    """
    def deco(fn):
        if mid in REGISTRY:
            raise ValueError(f"mechanism {mid} registered twice")
        if not claims and mid not in _GRANDFATHERED:
            raise ValueError(
                f"{mid}: no claims. Without stating what the mechanism claims to happen, no gate can check that it really happens. Syntax: see chainreaction/sim/claims.py, e.g. claims=['touch A B', 'topple B']")
        if bodies > 4:
            raise ValueError(f"{mid}: {bodies} dynamic rigid bodies; the limit is 4")
        if not any(a.decision for a in axes.values()):
            raise ValueError(f"{mid}: at least one Axis(decision=True) is required for automatic boundary search")
        REGISTRY[mid] = Mechanism(mid=mid, bodies=bodies, description=description, axes=axes,
                                  observables=list(observables), build=fn,
                                  outcomes=list(outcomes or []), group=group,
                                  notes=notes, variant_of=variant_of,
                                  waive_gates=dict(waive_gates or {}),
                                  claims=list(claims or []),
                                  gate_kwargs=dict(gate_kwargs or {}))
        REGISTRY[mid].check_waivers()
        return fn
    return deco


def classifier(mid: str):
    """Attach an outcome classifier to a mechanism: input Trace, output class name (string)."""
    def deco(fn):
        if mid not in REGISTRY:
            raise ValueError(f"classifier refers to unregistered mechanism {mid}")
        REGISTRY[mid].classify = fn
        return fn
    return deco


# ==================================================== list of mechanism modules (the only copy)
#
# Add new mechanism modules here only.
MECH_MODULES = (
    "mech_legacy", "mech_g01", "mech_g02a", "mech_g02b",
    "mech_g03", "mech_g04", "mech_g05",
    "mech_series2_g01", "mech_series2_g02", "mech_series2_g03",
    "mech_series2_g04", "mech_series2_g05", "mech_series2_g06",
    "mech_series3_g01", "mech_series3_g19", "mech_series3_basin", "mech_series3_flat", "mech_series3_track", "mech_series3_hinge", "mech_series3_combo",                                  # free-fall families (F prefix)
)


def load_all() -> int:
    """Import all mechanism modules so that REGISTRY is filled. Returns the number of registered mechanisms."""
    import importlib
    for m in MECH_MODULES:
        try:
            importlib.import_module(f"chainreaction.sim.{m}")
        except ModuleNotFoundError:
            pass
    return len(REGISTRY)
