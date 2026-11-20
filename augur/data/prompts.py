"""Prompt construction from dataset metadata (the prompt used for training and generation).

``rich_prompt(row, cuts)`` composes, deterministically from the metadata row:
* a camera sentence (elevation and focal length in five frozen bins, ``FROZEN_CUTS``),
* the room (wall and environment, or the furnished-room category of off-centre views),
* up to two set-up sentences of ``prompt_baseline`` with all numbers removed,
* everyday-texture names and a props sentence for off-centre views,
* the action sentence ("<released object> is released ..., toward <waiting objects>").

It never states numbers, distances, outcomes or "will it reach" hints and raises
``ValueError`` if one would appear. Template variants and sentence order are picked from the
md5 of the sid (not from Python's per-process ``hash``), so every clip gets a stable prompt.
The camera bins are frozen to the quantiles of the original canonical-view metadata, so the
prompt of a clip does not depend on which other clips are in the metadata file.

Metadata fields read: ``sid``, ``prompt_baseline``, ``released_objects``,
``visual_layer.{elevation_deg, lens_mm, wall.pbr_set, hdri}`` and, for off-centre views,
``v2.{background.{category, mode}, reskin.<object>.name, seed}``.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

NUM = re.compile(r"\d")
UNIT = re.compile(r"\b(?:about\s+)?\d+(?:\.\d+)?(?:\s*x\s*\d+(?:\.\d+)?)*\s*(?:mm|cm|m|degrees?|°)\b", re.I)
OUTCOME = re.compile(r"\b(hit|hits|strike|strikes|struck|collid\w*|knock\w*|toppl\w*|topple|falls?|fell|tips? over|bounce\w*|reach\w*|stops?|stopped|"
                     r"rolls? back|comes? to rest|pushes|pushed|nudg\w*|shift\w*|chain reaction|end up|ends up|before it)\b", re.I)


HINT = re.compile(r"\b(reach\w*|short of|just touches|clear space|before it)\b", re.I)


def split_sents(t: str) -> list:
    """Sentences of a metadata prompt with all parenthesised size remarks removed."""
    t = re.sub(r"\s*\([^)]*\)", "", t)
    return [s.strip() for s in re.split(r"(?<=\.)\s+", t) if s.strip()]


def strip_numbers(s: str, whole: bool = False) -> str:
    """Drop every comma/semicolon clause that contains a digit, then leftover "about N mm" units.

    With ``whole=True`` a sentence whose main clause contains a digit is dropped entirely.
    """
    parts = re.split(r"([,;])", s)
    if whole and NUM.search(parts[0]):
        return ""
    keep, i = [], 0
    while i < len(parts):
        seg = parts[i]
        sep = parts[i + 1] if i + 1 < len(parts) else ""
        if not NUM.search(seg):
            keep.append(seg + sep)
        i += 2
    out = "".join(keep).strip().rstrip(",;").strip()
    out = UNIT.sub("", out)
    out = re.sub(r"\s{2,}", " ", out).replace(" ,", ",").strip()
    out = re.sub(r";\s*and\b", " and", out)
    out = re.sub(r"\s+and they are on the same line", "", out)
    if out and not out.endswith("."):
        out += "."
    return out


def noun_phrase(s: str) -> str:
    """"a 60 mm blue nylon plastic ball, on the returning lane, ..." -> "a blue nylon plastic ball"."""
    head = s.split(",")[0]
    head = UNIT.sub("", head)
    head = re.sub(r"\b\d+(?:x\d+)*\s*mm\b", "", head)
    head = re.sub(r"\s{2,}", " ", head).strip()
    return head


def fix_article(np_: str) -> str:
    """Re-pick a / an after numbers were removed: "an 45x45 mm hardwood block" -> "a hardwood block"."""
    m = re.match(r"(a|an)\s+(\S+)(.*)", np_, re.I)
    if not m:
        return np_
    art = "an" if m.group(2)[0].lower() in "aeiou" else "a"
    return (art if m.group(1).islower() else art.capitalize()) + " " + m.group(2) + m.group(3)


NUMW = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


def plural(np_: str, n: int) -> str:
    """"a hardwood block", 3 -> "three hardwood blocks"."""
    body = re.sub(r"^(a|an)\s+", "", np_, flags=re.I)
    w = body.split()
    last = w[-1]
    w[-1] = last + ("es" if last.endswith(("o", "s", "x", "ch", "sh")) else "s")
    return f"{NUMW.get(n, str(n))} " + " ".join(w)


def join_objects(nps: list) -> str:
    """Merge identical phrases into plurals ("three hardwood blocks") and list the rest in order."""
    out, i = [], 0
    while i < len(nps):
        j = i
        while j + 1 < len(nps) and nps[j + 1] == nps[i]:
            j += 1
        out.append(nps[i] if j == i else plural(nps[i], j - i + 1))
        i = j + 1
    return out[0] if len(out) == 1 else ", ".join(out[:-1]) + " and " + out[-1]


def released_phrase(sents: list, subj: str) -> str:
    """Replace the subject of the release sentence ("The ball") by its full description in the scene ("a glass ball")."""
    noun = subj.split()[-1].lower()
    for s in sents:
        m = re.search(r"\b(?:A|An)\s+(?:\d+(?:\s*x\s*\d+)*\s*mm\s+)?((?:[a-z-]+\s+){0,4}" + re.escape(noun) + r")\b", s)
        if m and "Waiting" not in s:
            return fix_article("a " + m.group(1).strip())
    return subj[0].lower() + subj[1:]


def build(row: dict) -> dict:
    """Action sentence ``s1`` (and the plain description ``s2``) of a metadata row; ``ok`` is False when it cannot be built."""
    sents = split_sents(row["prompt_baseline"])
    cause = [s for s in sents if re.search(r"\b(?:is|are) (?:released|let go)\b", s)]
    waits = []
    for s in sents:
        if s.startswith("Waiting at rest:"):
            for part in s[len("Waiting at rest:"):].split(";"):
                np_ = noun_phrase(part.strip().rstrip("."))
                if np_:
                    waits.append(fix_article(re.sub(r"\b(a|an)\s+(a|an)\b", r"\1", np_)))
    if not cause:
        return {"sid": row["sid"], "ok": False, "why": "no release sentence"}
    c = strip_numbers(cause[0])
    m = re.match(r"(The .+?|Both|They)\s+(is|are)\s+(released|let go)(.*)", c)
    if not m:
        return {"sid": row["sid"], "ok": False, "why": f"unrecognised release sentence: {c}"}
    subj, verb, how, rest = m.group(1), m.group(2), m.group(3), m.group(4).rstrip(".")
    who = released_phrase(sents, subj) if subj.startswith("The ") else ("both objects" if subj == "Both" else "they")
    released = row.get("released_objects") or []
    reskin = (row.get("v2") or {}).get("reskin") or {}
    if len(released) == 1 and released[0] in reskin:
        who = reskin[released[0]]["name"]
    rest = re.sub(r"\s+onto the tabletop$", " onto the table", rest)
    s1 = f"{who[0].upper() + who[1:]} {verb} {how}{rest}"
    if waits:
        s1 += ", toward " + join_objects(waits)
    s1 += "."
    surface = strip_numbers(sents[1]) if len(sents) > 1 and "sits on" in sents[1] else ""
    setup = [strip_numbers(s, whole=True) for s in sents[2:] if s not in cause and not s.startswith(("Waiting", "Continue", "Keep", "It has", "At the"))
             and not HINT.search(s)]
    setup = [s for s in setup if s and len(s.split()) >= 4][:2]
    s2 = " ".join(["A fixed camera looks at a tabletop physics setup." + (" " + surface if surface else "")] + setup + [s1])
    art = lambda t: re.sub(r"\b(a|an|A|An)\s+(?=(\w))", lambda m: (("an" if m.group(2)[0].lower() in "aeiou" else "a")
                                                                    if m.group(1)[0] == "a" else ("An" if m.group(2)[0].lower() in "aeiou" else "A")) + " ", t)
    s1, s2 = art(s1), art(s2)
    bad = [p for p in (s1, s2) if NUM.search(p) or OUTCOME.search(p)]
    return {"sid": row["sid"], "ok": not bad, "why": ("contains a number or an outcome word: " + bad[0]) if bad else "", "s1": s1, "s2": s2}


ENV = {"artist_workshop_1k": "an artist's workshop", "anniversary_lounge_1k": "a lounge", "art_studio_1k": "an art studio",
       "abandoned_workshop_1k": "an old, abandoned workshop", "aircraft_workshop_01_1k": "an aircraft workshop", "ballroom_1k": "a ballroom"}
WALL = {"beige_wall_001": "a beige wall", "blue_plaster_wall": "a blue plaster wall", "castle_brick_02_white": "a white brick wall",
        "brushed_concrete": "a brushed concrete wall"}

PLACE = re.compile(r"\b(in (?:its|the ball's|the) (?:path|way|lane|line)|over the lane|in line with|lined up with|close to|next to|nearly|nearby|"
                   r"near(?!\s+side)|far from|touching|gap|spacing|apart|just short|almost)\b", re.I)


def _bins(vals: list, q: int = 3) -> tuple:
    """q-quantile cut points of a list of values (only for ``cuts_from_rows(recompute=True)``)."""
    v = sorted(x for x in vals if x is not None)
    return tuple(v[i * len(v) // q] for i in range(1, q)) if v else tuple([0.0] * (q - 1))


FROZEN_CUTS = {"elev": (22.0, 26.0), "lens": (45.0, 58.0), "elev5": (22.0, 26.0, 26.0, 30.0), "lens5": (45.0, 50.0, 50.0, 58.0)}


def cuts_from_rows(rows, recompute: bool = False) -> dict:
    """Camera bin cut points. Returns the frozen ``FROZEN_CUTS`` regardless of ``rows``; ``recompute=True``
    recomputes them from ``rows`` (inspection only).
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
    """The descriptive components of the prompt (each a short English phrase or an empty string)."""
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
    """Compose the prompt from ``components``: no table-surface sentence (surface material leaks the
    friction), five camera bins, template variant and order chosen by the sid. ``instr`` appends two
    fixed instructions (unused by Augur).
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
        raise ValueError(f"prompt contains a number / outcome word / position hint: {s[:200]}")
    return s


def rich_prompt(row: dict, cuts: dict, instr: bool = False) -> str:
    """The training / generation prompt of one metadata row."""
    return compose2(components(row, cuts), instr=instr)


def prompt_tokens(model_dir: str, sids: list, data_root: Path, num_frames: int, H: int, W: int, fps: float) -> dict:
    """sid -> Cosmos3 token ids: ``Cosmos3OmniPipeline.tokenize_prompt(rich_prompt(row, cuts), num_frames, H, W, fps)``.

    The pipeline is loaded with the tokenizer only (no transformer), i.e. the same function and
    arguments the pipeline uses at generation time.
    """
    import torch
    from diffusers import Cosmos3OmniPipeline

    rows = {}
    with open(Path(data_root) / "metadata.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows[r["sid"]] = r
    cuts = cuts_from_rows(rows.values())
    pipe = Cosmos3OmniPipeline.from_pretrained(model_dir, transformer=None, sound_tokenizer=None, enable_safety_checker=False, torch_dtype=torch.bfloat16)
    txt_of = lambda s_: rich_prompt(rows[s_], cuts)  # noqa: E731
    out = {s: list(pipe.tokenize_prompt(txt_of(s), None, num_frames=num_frames, height=H, width=W, fps=float(fps))[0])
           for s in dict.fromkeys(sids)}
    del pipe
    return out
