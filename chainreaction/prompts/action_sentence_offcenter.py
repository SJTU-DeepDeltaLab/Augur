"""Action sentence of the short prompt and helpers: the release sentence of the long prompt with numbers, clauses with
numbers and outcome hints removed ("s1"), or with the arrangement ("s2"). Invalid results raise ValueError instead of
silently falling back to the long prompt.

    from chainreaction.prompts.action_sentence import short_prompt;  short_prompt(row, "s1")
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

NUM = re.compile(r"\d")
UNIT = re.compile(r"\b(?:about\s+)?\d+(?:\.\d+)?(?:\s*x\s*\d+(?:\.\d+)?)*\s*(?:mm|cm|m|degrees?|°)\b", re.I)
OUTCOME = re.compile(r"\b(hit|hits|strike|strikes|struck|collid\w*|knock\w*|toppl\w*|topple|falls?|fell|tips? over|bounce\w*|reach\w*|stops?|stopped|"
                     r"rolls? back|comes? to rest|pushes|pushed|nudg\w*|shift\w*|chain reaction|end up|ends up|before it)\b", re.I)


HINT = re.compile(r"\b(reach\w*|short of|just touches|clear space|before it)\b", re.I)


def split_sents(t: str) -> list:
    t = re.sub(r"\s*\([^)]*\)", "", t)
    return [s.strip() for s in re.split(r"(?<=\.)\s+", t) if s.strip()]


def strip_numbers(s: str, whole: bool = False) -> str:
    """Remove clauses containing numbers (split at commas / semicolons) and leftover "about N mm"; whole=True drops the whole
        sentence when its main clause contains a number.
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
    """Re-pick the article after removing numbers: "an 45x45 mm hardwood block" -> "a hardwood block"."""
    m = re.match(r"(a|an)\s+(\S+)(.*)", np_, re.I)
    if not m:
        return np_
    art = "an" if m.group(2)[0].lower() in "aeiou" else "a"
    return (art if m.group(1).islower() else art.capitalize()) + " " + m.group(2) + m.group(3)


NUMW = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


def plural(np_: str, n: int) -> str:
    body = re.sub(r"^(a|an)\s+", "", np_, flags=re.I)
    w = body.split()
    last = w[-1]
    w[-1] = last + ("es" if last.endswith(("o", "s", "x", "ch", "sh")) else "s")
    return f"{NUMW.get(n, str(n))} " + " ".join(w)


def join_objects(nps: list) -> str:
    """Merge identical descriptions into a plural ("three hardwood blocks"); list the rest in order."""
    out, i = [], 0
    while i < len(nps):
        j = i
        while j + 1 < len(nps) and nps[j + 1] == nps[i]:
            j += 1
        out.append(nps[i] if j == i else plural(nps[i], j - i + 1))
        i = j + 1
    return out[0] if len(out) == 1 else ", ".join(out[:-1]) + " and " + out[-1]


def released_phrase(sents: list, subj: str) -> str:
    """Replace the subject of the release sentence ("The ball") with its full description from the scene ("a glass ball")."""
    noun = subj.split()[-1].lower()
    for s in sents:
        m = re.search(r"\b(?:A|An)\s+(?:\d+(?:\s*x\s*\d+)*\s*mm\s+)?((?:[a-z-]+\s+){0,4}" + re.escape(noun) + r")\b", s)
        if m and "Waiting" not in s:
            return fix_article("a " + m.group(1).strip())
    return subj[0].lower() + subj[1:]


def build(row: dict) -> dict:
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
        return {"sid": row["sid"], "ok": False, "why": f"unknown release sentence format: {c}"}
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
    return {"sid": row["sid"], "ok": not bad, "why": ("contains numbers or outcome words: " + bad[0]) if bad else "", "s1": s1, "s2": s2}


def short_prompt(row: dict, style: str) -> str:
    """style: long (the original prompt_baseline) / s1 / s2."""
    if style == "long":
        return row["prompt_baseline"]
    r = build(row)
    if not r["ok"]:
        raise ValueError(f"{row['sid']}: invalid short prompt: {r['why']}")
    return r[style]


def main() -> int:
    meta = Path(sys.argv[1])
    sids = set(Path(sys.argv[2]).read_text().split())
    out = Path(sys.argv[3])
    rows = [json.loads(ln) for ln in open(meta)]
    res = [build(r) for r in rows if r["sid"] in sids]
    with open(out, "w") as fh:
        for r in res:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    bad = [r for r in res if not r["ok"]]
    print(f"[short prompt] {len(res)} rows, valid {len(res) - len(bad)}, invalid {len(bad)} -> {out}")
    for r in bad[:8]:
        print("   ✗", r["sid"], r["why"][:200])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
