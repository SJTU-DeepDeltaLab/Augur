"""The short text prompt of ChainReaction-52K (used for training and evaluation).

short prompt = one action sentence (chainreaction.prompts.action_sentence, "s1") + descriptions of things visible in the
first frame that carry no outcome information, all generated from the metadata row: camera (height and distance, binned
with frozen cut points), wall, environment (HDRI), and the arrangement sentence (numbers and reach hints removed). It never
contains numbers, distances, heights, angles, sizes, "can reach / almost / in its way" or any outcome word; violations
raise ValueError. The table is not described (table material = rolling friction, a leak found by the leak test below).
Wording varies per sid; cut points are frozen (FROZEN_CUTS) so that the text of every row is reproducible.

    from chainreaction.prompts.short_prompt import rich_prompt, cuts_from_rows
    text = rich_prompt(row, cuts_from_rows(None))
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from chainreaction.prompts.action_sentence_offcenter import HINT, NUM, OUTCOME, build, split_sents, strip_numbers  # noqa: E402

ENV = {"artist_workshop_1k": "an artist's workshop", "anniversary_lounge_1k": "a lounge", "art_studio_1k": "an art studio",
       "abandoned_workshop_1k": "an old, abandoned workshop", "aircraft_workshop_01_1k": "an aircraft workshop", "ballroom_1k": "a ballroom"}
WALL = {"beige_wall_001": "a beige wall", "blue_plaster_wall": "a blue plaster wall", "castle_brick_02_white": "a white brick wall",
        "brushed_concrete": "a brushed concrete wall"}
PLACE = re.compile(r"\b(in (?:its|the ball's|the) (?:path|way|lane|line)|over the lane|in line with|lined up with|close to|next to|nearly|nearby|"
                   r"near(?!\s+side)|far from|touching|gap|spacing|apart|just short|almost)\b", re.I)


def _bins(vals: list, q: int = 3) -> tuple:
    """q-quantile cut points over the whole metadata (camera binning; depends only on the metadata)."""
    v = sorted(x for x in vals if x is not None)
    return tuple(v[i * len(v) // q] for i in range(1, q)) if v else tuple([0.0] * (q - 1))


FROZEN_CUTS = {"elev": (22.0, 26.0), "lens": (45.0, 58.0), "elev5": (22.0, 26.0, 26.0, 30.0), "lens5": (45.0, 50.0, 50.0, 58.0)}


def cuts_from_rows(rows, recompute: bool = False) -> dict:
    """Camera cut points. By default the frozen FROZEN_CUTS (3 / 5 quantiles of the full side-view metadata: elev5 (22, 26,
        26, 30), lens5 (45, 50, 50, 58)), independent of `rows`; recompute=True computes them from rows (for checks only).
    """
    if not recompute:
        return {k: tuple(v) for k, v in FROZEN_CUTS.items()}
    rows = list(rows)
    ev = [(r.get("visual_layer") or {}).get("elevation_deg") for r in rows]
    lv = [(r.get("visual_layer") or {}).get("lens_mm") for r in rows]
    return {"elev": _bins(ev), "lens": _bins(lv), "elev5": _bins(ev, 5), "lens5": _bins(lv, 5)}


def _bin(x, cuts: tuple) -> int:
    return sum(x >= c for c in cuts)


ELEV5 = ("from a low angle", "from slightly above", "from above", "from higher above", "from high above")
LENS5 = ("in a wide shot", "in a fairly wide shot", "in a medium shot", "in a fairly close shot", "in a close shot")
CAM_T = ("A fixed camera looks at a tabletop physics setup {cam}.", "The camera stays still and films a tabletop physics setup {cam}.",
         "A static camera shows a physics setup on a table, {cam}.", "Filmed with a fixed camera {cam}: a physics setup on a tabletop.",
         "We look at a tabletop physics setup through a fixed camera, {cam}.")
ROOM_T = ("Behind it is {wall}, in {env}.", "The setup stands in {env}, with {wall} behind it.", "In the background is {wall}, inside {env}.",
          "It is set in {env}, and {wall} stands behind the table.")
ROOM_T0 = ("The room around it is {env}.", "The setup is in {env}.", "It is set in {env}.")


def _pick(sid: str, salt: str, n: int) -> int:
    import hashlib
    return int(hashlib.md5(f"{sid}|{salt}".encode()).hexdigest(), 16) % n


def components(row: dict, cuts: dict) -> dict:
    """The descriptive components of the prompt (each a short English phrase or empty)."""
    vl = row.get("visual_layer") or {}
    sents = split_sents(row["prompt_baseline"])
    surface = strip_numbers(sents[1]) if len(sents) > 1 and "sits on" in sents[1] else ""
    el, ln = vl.get("elevation_deg"), vl.get("lens_mm")
    e0, e1 = cuts["elev"]
    l0, l1 = cuts["lens"]
    elev = "" if el is None else ("from a low angle" if el < e0 else ("from slightly above" if el < e1 else "from higher above"))
    lens = "" if ln is None else ("in a wide shot" if ln < l0 else ("in a medium shot" if ln < l1 else "in a close shot"))
    wall = WALL.get((vl.get("wall") or {}).get("pbr_set"), "")
    env = ENV.get(vl.get("hdri"), "")
    v2 = row.get("v2") or {}
    if v2:
        bg = v2.get("background") or {}
        category = str(bg.get("category", "room"))
        env = {"living_room":"a living room", "kitchen":"a kitchen", "office":"an office", "studio":"a studio", "workshop":"a workshop", "dining_room":"a dining room", "restaurant":"a restaurant", "hall":"an indoor hall", "bedroom":"a bedroom", "garage":"a garage", "bathroom":"a bathroom"}.get(category, "an indoor room")
        wall = "a textured wall" if bg.get("mode") == "wall" else ""
    r = build(row)
    if not r["ok"]:
        raise ValueError(f"{row['sid']}: invalid action sentence: {r['why']}")
    cause = [s for s in sents if re.search(r"\b(?:is|are) (?:released|let go)\b", s)]
    setup = [strip_numbers(s, whole=True) for s in sents[2:] if s not in cause and not s.startswith(("Waiting", "Continue", "Keep", "It has", "At the"))
             and not HINT.search(s) and not PLACE.search(s)]
    setup = [s for s in setup if s and len(s.split()) >= 4][:2]
    elev5 = "" if el is None else ELEV5[_bin(el, cuts["elev5"])]
    lens5 = "" if ln is None else LENS5[_bin(ln, cuts["lens5"])]
    sid = row["sid"]
    looks = list(dict.fromkeys(v["name"] for v in (v2.get("reskin") or {}).values()))
    appearance = "The setup includes " + (looks[0] if len(looks)==1 else ", ".join(looks[:-1]) + " and " + looks[-1]) + "." if looks else ""
    tmpl = (_pick(sid, "cam", len(CAM_T)), _pick(sid, "room", len(ROOM_T)), _pick(sid, "room0", len(ROOM_T0)), _pick(sid, "order", 2))
    return {"sid": sid, "s1": r["s1"], "s2": r["s2"], "cam": " ".join(x for x in (elev, lens) if x), "elev": elev, "lens": lens,
            "elev5": elev5, "lens5": lens5, "tmpl": "/".join(map(str, tmpl)),
            "table": surface, "wall": wall, "env": env, "setup": " ".join(setup),
            "appearance": appearance, "props": "A few household items stand on the table." if v2 and int(v2["seed"]) % 2 == 0 else ""}


INSTR = "Continue the video from this first frame and show what happens next. Keep the camera fixed and the lighting unchanged."


def compose2(c: dict, instr: bool = False) -> str:
    """Second version (after the leak check): no table sentence (table material = friction leaked outcome information within
        mechanisms); camera in 5 bins; wording and order (description or action first) vary by sid. instr=True appends the
        two fixed instruction sentences of the long prompt (continue from the first frame; camera and lighting unchanged).
    """
    ti = [int(x) for x in c["tmpl"].split("/")]
    cam = " ".join(x for x in (c["elev5"], c["lens5"]) if x)
    parts = [CAM_T[ti[0]].format(cam=cam).replace(" .", ".").replace(" ,", ",").replace(" :", ":")]
    if c["wall"] and c["env"]:
        parts.append(ROOM_T[ti[1]].format(wall=c["wall"], env=c["env"]))
    elif c["env"]:
        parts.append(ROOM_T0[ti[2]].format(env=c["env"]))
    if c["setup"]:
        parts.append(c["setup"])
    if c.get("appearance"):
        parts.append(c["appearance"])
    if c.get("props"):
        parts.append(c["props"])
    desc = " ".join(parts)
    s = (desc + " " + c["s1"]) if ti[3] == 0 else (c["s1"] + " " + desc)
    if instr:
        s += " " + INSTR
    s = re.sub(r"\s{2,}", " ", s).strip()
    if NUM.search(s) or OUTCOME.search(s) or PLACE.search(s) or HINT.search(s):
        raise ValueError(f"short prompt contains numbers / outcome words / position hints: {s[:200]}")
    return s


def compose(c: dict, drop: tuple = ()) -> str:
    """camera + table + room + arrangement + action sentence; components in `drop` are left out."""
    g = lambda k: "" if k in drop else c[k]  # noqa: E731
    cam = g("cam")
    out = ["A fixed camera looks at a tabletop physics setup" + (" " + cam if cam else "") + "."]
    if g("table"):
        out.append(g("table"))
    wall, env = g("wall"), g("env")
    if wall and env:
        out.append(f"Behind it is {wall}, in {env}.")
    elif wall:
        out.append(f"Behind it is {wall}.")
    elif env:
        out.append(f"The room around it is {env}.")
    if g("setup"):
        out.append(g("setup"))
    out.append(c["s1"])
    s = re.sub(r"\s{2,}", " ", " ".join(out)).strip()
    if NUM.search(s) or OUTCOME.search(s) or PLACE.search(s) or HINT.search(s):
        raise ValueError(f"short prompt contains numbers / outcome words / position hints: {s[:200]}")
    return s


def rich_prompt(row: dict, cuts: dict, instr: bool = False) -> str:
    """The short prompt used for training and generation = second version (no table sentence); instr=True adds the two fixed
        instruction sentences. cuts: the frozen camera cut points.
    """
    return compose2(components(row, cuts), instr=instr)


def leak_test(rows: list, comp: list, split: dict, keys: list, seed: int = 1015, n_boot: int = 2000) -> dict:
    """Leak test: within a mechanism, does a component predict the outcome better than the mechanism alone (majority on the
        training split, evaluated on validation + test); with a shuffled control.
    """
    rng = random.Random(seed)
    tr = [i for i, r in enumerate(rows) if split.get(r["sid"]) == "train"]
    ho = [i for i, r in enumerate(rows) if split.get(r["sid"]) in ("val", "test")]
    mech = [r["mechanism"] for r in rows]
    y = [str(r.get("outcome")) for r in rows]

    def fit_pred(vals: list) -> list:
        m_cnt, mv_cnt = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
        for i in tr:
            m_cnt[mech[i]][y[i]] += 1
            mv_cnt[(mech[i], vals[i])][y[i]] += 1
        out = []
        for i in ho:
            c = mv_cnt.get((mech[i], vals[i]))
            if c and sum(c.values()) >= 5:
                out.append(c.most_common(1)[0][0])
            elif m_cnt.get(mech[i]):
                out.append(m_cnt[mech[i]].most_common(1)[0][0])
            else:
                out.append("")
        return out

    def shuffled(vals: list) -> list:
        v = list(vals)
        by = collections.defaultdict(list)
        for i in range(len(rows)):
            by[mech[i]].append(i)
        for idx in by.values():
            vv = [v[i] for i in idx]
            rng.shuffle(vv)
            for i, x in zip(idx, vv):
                v[i] = x
        return v

    base = fit_pred([""] * len(rows))
    hit0 = [int(p == y[i]) for p, i in zip(base, ho)]
    res = {"n_heldout": len(ho), "mechanism_only": round(sum(hit0) / len(ho), 4)}

    import numpy as np
    nrng = np.random.default_rng(seed)

    def diff_ci(h1: list) -> tuple:
        d = np.asarray(h1, float) - np.asarray(hit0, float)
        n = len(d)
        bs = np.sort(d[nrng.integers(0, n, size=(n_boot, n))].mean(1))
        return round(float(d.mean()), 4), [round(float(bs[int(0.025 * n_boot)]), 4), round(float(bs[int(0.975 * n_boot)]), 4)]

    for k in keys:
        vals = [c[k] for c in comp]
        h = [int(p == y[i]) for p, i in zip(fit_pred(vals), ho)]
        hs = [int(p == y[i]) for p, i in zip(fit_pred(shuffled(vals)), ho)]
        d, ci = diff_ci(h)
        ds, cis = diff_ci(hs)
        res[k] = {"n_values": len(set(vals)), "accuracy": round(sum(h) / len(ho), 4), "vs_mechanism_only": d, "95%": ci,
                  "shuffled_within_mechanism": ds, "shuffled_95%": cis, "carries_outcome_information": ci[0] > 0}
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="data/sideview/metadata.jsonl")
    ap.add_argument("--split", default="chainreaction/frozen/splits/split_sideview.json")
    ap.add_argument("--out", default=os.path.join("outputs", "short_prompts"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(ln) for ln in open(a.meta)]
    sp = json.load(open(a.split))["sids"]
    split = {s: k for k, v in sp.items() for s in v}
    cuts = cuts_from_rows(rows)
    print(f"[short prompt] metadata {len(rows)} rows; split {collections.Counter(split.values())}; camera cut points {cuts}", flush=True)
    comp, bad = [], []
    for r in rows:
        try:
            c = components(r, cuts)
            c["s3"] = compose(c)
            c["s3_notable"] = compose(c, drop=("table",))
            c["s3_final"] = compose2(c)
            comp.append(c)
        except ValueError as e:
            bad.append((r["sid"], str(e)[:160]))
            comp.append(None)
    print(f"[short prompt] generated: valid {sum(c is not None for c in comp)}, invalid {len(bad)}", flush=True)
    for s, w in bad[:8]:
        print("   ✗", s, w, flush=True)
    keep = [i for i, c in enumerate(comp) if c is not None]
    rows_k, comp_k = [rows[i] for i in keep], [comp[i] for i in keep]
    uniq = {}
    for k in ("s1", "s2", "s3", "s3_notable", "s3_final"):
        cnt = collections.Counter(c[k] for c in comp_k)
        uniq[k] = {"n_distinct_sentences": len(cnt), "share": round(len(cnt) / len(comp_k), 4),
                   "share_of_unique_clips": round(sum(v for v in cnt.values() if v == 1) / len(comp_k), 4), "max_same_sentence": cnt.most_common(1)[0][1]}
        print(f"[short prompt] {k}: {uniq[k]}", flush=True)
    LK = ["s1", "setup", "table", "wall", "env", "elev", "lens", "elev5", "lens5", "tmpl", "s3", "s3_final"]
    leak = leak_test(rows_k, comp_k, split, LK)
    print("[short prompt] leak test (within mechanisms, does a component predict the outcome better than the mechanism alone):", flush=True)
    print(f"   mechanism only: {leak['mechanism_only']} ({leak['n_heldout']} held-out rows)", flush=True)
    for k in LK:
        v = leak[k]
        print(f"   {k:6s} {v['n_values']:5d} values accuracy {v['accuracy']} difference {v['vs_mechanism_only']:+.4f} {v['95%']} | shuffled control {v['shuffled_within_mechanism']:+.4f} {v['shuffled_95%']} {'! carries outcome information' if v['carries_outcome_information'] else ''}", flush=True)
    random.seed(7)
    for i in random.sample(range(len(comp_k)), 4):
        print(f"   example {rows_k[i]['sid']}: {comp_k[i]['s3_final']}", flush=True)
    with open(out / "rich_prompts.jsonl", "w") as fh:
        for r, c in zip(rows_k, comp_k):
            fh.write(json.dumps({"sid": r["sid"], "s1": c["s1"], "s2": c["s2"], "s3": c["s3"], "s3_notable": c["s3_notable"], "s3_final": c["s3_final"]},
                                ensure_ascii=False) + "\n")
    (out / "summary.json").write_text(json.dumps({"cuts": cuts, "bad": bad, "unique": uniq, "leak": leak}, ensure_ascii=False, indent=1))
    print(f"[short prompt] done -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
