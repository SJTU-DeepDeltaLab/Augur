"""Third series, group XIX: F381-F390, falling objects hit hanging targets (F prefix, numbers follow the design catalogue)."""
from __future__ import annotations

import numpy as np

from .mech_series2_lib import new_world
from .mech_series3_lib import delta_min, drop_between_two_hanging, drop_hanging_hits_ground, drop_on_hanging, pick_bob
from .spec import Axis, classifier, mechanism

G19 = "v3-19 falling body hits a hanging target"


def _mk(kind, drop_mat):
    bob_mat, bob_r = pick_bob(kind, drop_mat)

    def build(p, w):
        w = new_world()
        return drop_on_hanging(w, kind, L=p["L"], dH=p["dH"], delta=p["delta"], drop_mat=drop_mat, bob_mat=bob_mat, bob_r=bob_r)
    return build


def _axes(kind, bob_r):
    lo = round(delta_min(kind, bob_r) + 0.03, 3)
    return {"delta": Axis(lo, 1.12, unit="R_sum", decision=True,
                          why=f"horizontal offset of the drop line from the target ball centre (lower bound {lo} so that the drop line does not cross the rod); larger offsets hit more obliquely, > 1.0 misses; the outcome flips here"),
            "dH": Axis(0.0, 0.07, unit="m",
                       why="extra drop above the minimum (minimum = length - target radius + 21 mm; total 0.10-0.21 m, impact 1.4-2.0 m/s; upper bound keeps the deflected ball on the table)"),
            "L": Axis(0.11, 0.15, unit="m",
                      why="pendulum length (short because the chute must lie entirely above the pivot; period 0.67-0.78 s)")}


def swing_deg(tr, who="P") -> float:
    """Largest swing angle of the bob from its rest point (deg), computed from the trajectory: along the arc the horizontal
        displacement dx and rise dz of the extreme frame satisfy L = (dx^2 + dz^2) / (2 dz), angle = atan2(dx, L - dz).
    """
    import math
    names = [str(x) for x in tr["names"]]
    P = np.asarray(tr["positions"], float); k = names.index(who)
    d = P[:, k] - P[0, k]
    dxy = np.linalg.norm(d[:, :2], axis=1)
    f = int(dxy.argmax()); dx, dz = float(dxy[f]), float(max(d[f, 2], 0.0))
    if dx < 1e-4:
        return 0.0
    if dz < 1e-5:
        return math.degrees(math.atan2(dx, 0.13))
    L = (dx * dx + dz * dz) / (2.0 * dz)
    return math.degrees(math.atan2(dx, max(L - dz, 1e-6)))


def _cls_hang(tr, ev):
    """How far the target swings after the hit (largest swing angle); no contact = miss. An angle, not a displacement,
        because the length is an axis.
    """
    hit = False
    for d in (tr.get("frame_contacts") or []):
        for key in d:
            ks = key.split("|")
            if "A" in ks and "P" in ks:
                hit = True; break
        if hit:
            break
    if not hit:
        return "miss"
    ang = swing_deg(tr, "P")
    return "swings_high" if ang >= 30.0 else ("swings" if ang >= 8.0 else "barely_moves")


_T19 = [("F381", "ball", "steel", "a falling ball hits a hanging ball at rest off-center -> the hanging ball starts to swing"),
        ("F382", "block", "nylon", "a falling cube hits a hanging ball with its bottom face or a corner -> the hanging ball swings, the cube flips and lands"),
        ("F383", "cylinder", "nylon", "a falling cylinder with a horizontal axis hits a hanging ball -> the cylinder spins and rolls away, the hanging ball swings to one side"),
        ("F384", "disc", "steel", "an upright disc grazes a hanging ball with its rim -> the disc falls to one side, the hanging ball swings")]


def _register():
    for mid, kind, dm, description in _T19:
        bm, br = pick_bob(kind, dm)
        mechanism(mid=mid, bodies=2, group=G19, description=description, observables=["C", "T", "A", "D"],
                  outcomes=["swings_high", "swings", "barely_moves", "miss"], axes=_axes(kind, br),
                  claims=["touch A P"], gate_kwargs={"G6_main_event_window": {"lo": 0.10}},
                  notes=f"falling={kind}({dm}) target=hanging ball({bm}, r={br}); mechanism M{mid[1:]} of the design catalogue")(_mk(kind, dm))
        classifier(mid)(_cls_hang)



def _hit_pairs(tr):
    """Body pairs that appear in the per-frame contacts (who was hit)."""
    out = set()
    for d in (tr.get("frame_contacts") or []):
        for key in d:
            a, b = key.split("|")
            if not a.startswith(("prop", "_env")) and not b.startswith(("prop", "_env")):
                out.add(frozenset((a, b)))
    return out


def _cls_two_drops_unused(tr, ev):
    """F388: whether the second ball still reaches the target."""
    hp = _hit_pairs(tr)
    first, second = frozenset(("A", "P")) in hp, frozenset(("C", "P")) in hp
    if not first and not second:
        return "miss"
    return "two_hits" if (first and second) else "one_hit"


def _cls_between(tr, ev):
    """F389: how far each target swings: pushed apart symmetrically / only one side / not reached."""
    hp = _hit_pairs(tr)
    hb, hc = frozenset(("A", "B")) in hp, frozenset(("A", "C")) in hp
    if not hb and not hc:
        return "miss"
    ab, ac = swing_deg(tr, "B"), swing_deg(tr, "C")
    big = max(ab, ac)
    if hb and hc:
        return "both_swing_high" if min(ab, ac) >= 20.0 else ("both_swing" if min(ab, ac) >= 8.0 else "both_barely")
    return "one_side" if big >= 8.0 else "both_barely"


def _cls_relay(tr, ev):
    """F390: falling ball -> hanging ball -> ground ball: how far the transfer gets."""
    hp = _hit_pairs(tr)
    if frozenset(("A", "P")) not in hp:
        return "miss"
    if frozenset(("P", "C")) not in hp:
        return "P_only"
    names = [str(x) for x in tr["names"]]
    P = np.asarray(tr["positions"], float); k = names.index("C")
    d = float(np.linalg.norm(P[:, k, :2] - P[0, k, :2], axis=1).max())
    return "C_rolls_far" if d > 0.15 else "C_nudged"


def _register_multi():
    dm = round(delta_min("ball", pick_bob("ball", "steel")[1]) + 0.03, 3)
    gk = {"G6_main_event_window": {"lo": 0.10}}
    ax_L = Axis(0.11, 0.15, unit="m", why="pendulum length (short: the chute must lie entirely above the pivot)")
    ax_dH = Axis(0.0, 0.07, unit="m", why="extra drop above the minimum, sets the impact speed (1.4-2.0 m/s)")
    # F389
    def b389(p, w):
        return drop_between_two_hanging(new_world(), L=p["L"], dH=p["dH"], sep=p["sep"], off=p["off"])
    mechanism(mid="F389", bodies=3, group=G19, description="a falling ball drops between two hanging balls side by side -> pushes them apart",
              observables=["C", "T", "A", "D"], outcomes=["both_swing_high", "both_swing", "both_barely", "one_side", "miss"],
              axes={"sep": Axis(0.012, 0.042, unit="m", decision=True,
                                why="surface gap between the two target balls (falling ball diameter 44 mm): small gaps wedge deep and push both apart, gaps close to 44 mm only graze; the outcome (swing class) flips here"),
                    "off": Axis(-0.6, 0.6, unit="clearance",
                                why="offset of the drop line from the centre, in units of the clearance between the pivot arms (+-0.8 does not change the outcome class, only makes the swings unequal)"),
                    "dH": ax_dH, "L": ax_L},
              claims=["touch A B"], gate_kwargs=gk, notes="mechanism M389; the right pendulum's stand is mirrored to the back right to keep the centre drop line clear")(b389)
    classifier("F389")(_cls_between)
    # F390
    def b390(p, w):
        return drop_hanging_hits_ground(new_world(), L=p["L"], dH=p["dH"], delta=p["delta"], gap=p["gap"])
    mechanism(mid="F390", bodies=3, group=G19, description="a falling ball hits a hanging ball, which swings out and hits a resting ball on the table -> the ball on the table rolls away",
              observables=["C", "T", "O", "P"], outcomes=["C_rolls_far", "C_nudged", "P_only", "miss"],
              axes={"delta": Axis(dm, 1.12, unit="R_sum", decision=True,
                                  why="offset of the drop line: larger offsets give the hanging ball less horizontal impulse, > 1 misses; with too little impulse it does not reach the ground ball; the outcome flips here"),
                    "gap": Axis(0.004, 0.040, unit="m", why="surface gap from the hanging ball's rest point to the ground ball"),
                    "dH": ax_dH, "L": ax_L},
              claims=["touch A P"], gate_kwargs=gk, notes="mechanism M390; clip length comes from the ground ball's roll after the hit")(b390)
    classifier("F390")(_cls_relay)


_register()
_register_multi()
