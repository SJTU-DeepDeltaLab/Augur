"""Assembly of the multiview data root: side-view data root + render output directories + render plans -> one complete
data root (same layout as the side-view root: videos/, first_frames/, render_meta/, specs/, rollouts/, metadata.jsonl,
splits/split_v3_id.json, mention_order.jsonl).

    python -m chainreaction.assemble multiview --orig data/sideview \\
        --plan data/plans/plan_multiview.json data/plans/plan_multiview_extra.json --drop <canonical drops.json> \\
        --orig-vis <canonical visibility result.json> --render-roots <render outputs, newest first> \\
        --out <multiview root> --link hard --workers 32

Canonical views listed in --drop are removed; every new view becomes a row with the prompt fields of its camera
(chainreaction.prompts.multiview), the camera of its render_meta, files under the standard names, view / mv fields, and
a copy of the configuration's rollout. Each new view inherits the split of its configuration.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

CENSOR_T = 168
VIEW_WH = (640, 360)
SUFFIX = {"mp4": ".mp4", "f0": "__f0.png", "render": "__render.json", "spec": "__spec.json"}
VAL_SEED = 1026
MEM_ORDER = REPO / "chainreaction/frozen/sideview/mention_order.jsonl"


def log(m: str) -> None:
    print(f"[assemble multiview {time.strftime('%H:%M:%S')}] {m}", flush=True)


def std_files(sid: str) -> dict:
    """All rows of the side-view root use these file names; new sids use them as well."""
    return {"mp4": f"videos/{sid}.mp4", "first_frame": f"first_frames/{sid}.png", "rollout_npz": f"rollouts/{sid}.npz",
            "scene_spec": f"specs/{sid}.json", "render_meta": f"render_meta/{sid}.json"}


def sha256_of(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def probe_mp4(path: str) -> tuple:
    """(frames, width, height): from the container header with cv2 if available, otherwise by decoding with ffmpeg (no
        scaling, no output); None if unreadable.
    """
    try:
        import cv2
        cap = cv2.VideoCapture(path)
        n, w, h = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        return (n, w, h) if n > 0 and w > 0 else None
    except ImportError:
        import re
        import subprocess

        from chainreaction.assemble.video_tools import ffmpeg_exe
        r = subprocess.run([ffmpeg_exe(), "-hide_banner", "-v", "info", "-stats", "-i", path, "-map", "0:v:0", "-f", "null", "-"],
                           capture_output=True, text=True)
        wh = re.search(r"Stream #0:0.*?Video:.*?[,\s](\d{2,5})x(\d{2,5})(?=[\s,\[])", r.stderr)
        fr = re.findall(r"frame=\s*(\d+)", r.stderr)
        return (int(fr[-1]), int(wh.group(1)), int(wh.group(2))) if wh and fr else None


_PM = None


def _pm():
    global _PM
    if _PM is None:
        from chainreaction.prompts import multiview
        _PM = multiview
    return _PM


def s3_error(row: dict) -> str:
    """Can the short prompt (rich_prompt with the frozen cut points) be generated for this row? Rows where it cannot (numbers,
        outcome words, position hints, unknown release sentence) would stop the text-cache builder, so they are rejected
        here. Empty string = fine.
    """
    from chainreaction.prompts.short_prompt import cuts_from_rows, rich_prompt
    try:
        rich_prompt(row, cuts_from_rows([]))
        return ""
    except Exception as e:                                                # noqa: BLE001
        return f"{type(e).__name__}: {str(e)[:100]}"


def build_new_row(t: dict) -> dict:
    """One new view -> metadata row + checks; rows with issues (hard errors) are not assembled, warnings are kept."""
    M = _pm()
    item, orow, F = t["item"], t["orig_row"], t["files"]
    sid = item["sid"]
    issues, warn = [], []
    try:
        rj = json.loads(Path(F["render"]).read_text())
        sp = json.loads(Path(F["spec"]).read_text())
        cam = rj["camera"]
        E, intr = cam["extrinsics_world_to_camera"], cam["intrinsics"]
        K = np.asarray(intr["K"], float)
        cp = sp["camera"]
        el, lens = float(cp["elevation_deg"]), float(cp["lens_mm"])
    except Exception as e:                                                # noqa: BLE001
        return {"sid": sid, "row": None, "issues": [f"render.json / spec.json unreadable or fields missing: {type(e).__name__} {str(e)[:80]}"], "warn": []}
    if sp.get("scene_id") != sid or rj.get("scene_id") != sid:
        issues.append(f"scene_id mismatch (spec {sp.get('scene_id')}, render {rj.get('scene_id')})")
    if list(intr.get("resolution_px") or []) != list(VIEW_WH) or list(rj.get("resolution") or []) != list(VIEW_WH):
        issues.append(f"resolution is not {VIEW_WH} (K resolution_px {intr.get('resolution_px')}, render {rj.get('resolution')})")
    if int(rj.get("frames", -1)) != int(item["frames"]) or int(orow["video"]["frames"]) != int(item["frames"]):
        issues.append(f"frame count mismatch: render.json {rj.get('frames')}, plan {item['frames']}, original metadata {orow['video']['frames']}")
    if int(rj.get("fps", 0)) != int(orow["video"]["fps"]):
        warn.append(f"fps {rj.get('fps')} != original {orow['video']['fps']}")
    if t["probe"]:
        pr = probe_mp4(F["mp4"])
        if pr is None:
            warn.append("cannot read mp4 frame count / size (probe failed)")
        elif pr != (int(item["frames"]), VIEW_WH[0], VIEW_WH[1]):
            issues.append(f"mp4 (frames, width, height) = {pr}, expected ({item['frames']}, {VIEW_WH[0]}, {VIEW_WH[1]})")
        try:
            from PIL import Image
            with Image.open(F["f0"]) as im:
                if im.size != VIEW_WH:
                    issues.append(f"first-frame PNG size {im.size} != {VIEW_WH}")
        except Exception as e:                                            # noqa: BLE001
            issues.append(f"first-frame PNG unreadable: {type(e).__name__}")
    Rm = np.asarray(E, float).reshape(4, 4)
    if abs(np.linalg.det(Rm[:3, :3]) - 1.0) > 1e-3 or np.abs(Rm[:3, :3] @ Rm[:3, :3].T - np.eye(3)).max() > 1e-3 or np.abs(Rm[3] - [0, 0, 0, 1]).max() > 1e-6:
        issues.append("extrinsics are not a rigid transform / last row is not [0,0,0,1]")
    if abs(K[0, 0] - K[1, 1]) > 1e-3 * K[0, 0] or abs(K[0, 2] - VIEW_WH[0] / 2) > 1.0 or abs(K[1, 2] - VIEW_WH[1] / 2) > 1.0:
        warn.append(f"K does not have square pixels / principal point not at the image centre: {K.tolist()}")
    vis = rj.get("visibility") or {}
    if float(vis.get("excess_max", 0.0)) > float(vis.get("threshold_excess", 0.2)) or float(vis.get("occ_max", 0.0)) > float(vis.get("threshold_abs", 0.6)):
        warn.append(f"occlusion above the limit (excess_max {vis.get('excess_max')}, occ_max {vis.get('occ_max')})")
    geo = {"n": 0, "outside": 0, "max_err_px": 0.0}
    try:
        z = np.load(Path(t["orig_root"]) / orow["files"]["rollout_npz"], allow_pickle=False)
        names, p0 = [str(n) for n in z["names"]], np.asarray(z["positions"][0], float)
        po = (rj.get("tracks_2d") or {}).get("per_object") or {}
        if set(po) != set(names):
            warn.append(f"tracks_2d objects {sorted(po)} != objects of the original npz {sorted(names)}")
        for nm, p in zip(names, p0):
            if nm not in po or not po[nm] or len(po[nm]) != int(item["frames"]):
                if nm in po:
                    warn.append(f"tracks_2d[{nm}] length {len(po[nm])} != frames {item['frames']}")
                continue
            pc = Rm[:3, :3] @ p + Rm[:3, 3]
            if pc[2] <= 0:
                continue
            u, v = (K @ pc)[:2] / pc[2]
            x0, y0, x1, y1 = po[nm][0][:4]
            geo["n"] += 1
            tol = 0.01
            if not (x0 - tol <= u / VIEW_WH[0] <= x1 + tol and y0 - tol <= v / VIEW_WH[1] <= y1 + tol):
                geo["outside"] += 1
            geo["max_err_px"] = max(geo["max_err_px"], float(np.hypot(u - (x0 + x1) / 2 * VIEW_WH[0], v - (y0 + y1) / 2 * VIEW_WH[1])))
    except Exception as e:                                                # noqa: BLE001
        warn.append(f"camera / 2D box consistency could not be checked: {type(e).__name__} {str(e)[:60]}")
    if geo["outside"]:
        warn.append(f"in frame 0, {geo['outside']}/{geo['n']} object centres project outside their tracks_2d boxes")
    if issues:
        return {"sid": sid, "row": None, "issues": issues, "warn": warn}
    try:
        f, V = M.prompt_fields_for_view(orow, E, intr, root=t["orig_root"], motion_axis_deg=item.get("motion_axis_deg"), elevation_deg=el, lens_mm=lens,
                                        return_view=True)
    except Exception as e:
        return {"sid": sid, "row": None, "issues": [f"prompt recomputation failed: {type(e).__name__} {str(e)[:80]}"], "warn": warn}
    bad_claims = [c for c in M.check_claims(V.claims, E, K) if not c["ok"]]
    if bad_claims:
        warn.append(f"left/right / near/far claims failed projection checks for {len(bad_claims)}/{len(V.claims)}: {[(c['word'], c['tag']) for c in bad_claims[:3]]}")
    r = copy.deepcopy(orow)
    for k in M.PROMPT_FIELDS + ("visual_layer",):
        r[k] = f[k]
    for k in ("hdri_rotation_deg", "azimuth_deg", "target_fill"):
        if k in (sp.get("visual_layer") or {}):
            r["visual_layer"][k] = sp["visual_layer"][k]
    r["camera"] = copy.deepcopy(cam)
    r["view"] = f["view"]
    r["sid"] = sid
    r.pop("obs", None)
    r.pop("source", None)
    r["video"] = dict(orow["video"], resolution=list(VIEW_WH))
    r["files"] = std_files(sid)
    rc = t.get("receipt") or {}
    r["mv"] = {"orig": item["orig"], "k": int(sid.rsplit("__v", 1)[1]), "plan": item.get("plan"), "src": t["src_name"], "cand": rc.get("cand"),
               "camera_param": rc.get("camera_param") or {k: cp.get(k) for k in ("azimuth_deg", "elevation_deg", "lens_mm", "target_fill")},
               "vis": {k: vis.get(k) for k in ("excess_max", "occ_max", "floor_clip")}}
    es = s3_error(r)
    if es:
        return {"sid": sid, "row": None, "issues": [f"short prompt generation failed {es}"], "warn": warn}
    mo = t.get("mention")
    if mo and (r["released_objects"] + r["resting_objects"]) != list(mo["order"])[: len(r["released_objects"]) + len(r["resting_objects"])]:
        warn.append("order of released + resting objects in the recomputed prompt != first entries of mention_order")
    return {"sid": sid, "row": r, "issues": [], "warn": warn, "geo": geo, "claims": [len(V.claims), len(bad_claims)]}


def build_orig_row(t: dict) -> dict:
    """Kept canonical views: recompute the prompt fields with the original camera. Only rows whose camera does not look from
        -y towards +y (where the world-frame left/right/near/far of the original prompt is wrong) are replaced; for the others
        the recomputed text must equal the stored one (differences are counted, not applied).
    """
    M = _pm()
    row = t["row"]
    cam = row["camera"]
    f, V = M.prompt_fields_for_view(row, cam["extrinsics_world_to_camera"], cam["intrinsics"], root=t["orig_root"], return_view=True)
    diff = [k for k in M.PROMPT_FIELDS if f[k] != row[k]]
    out = {"sid": row["sid"], "side": bool(V.is_original_side()), "diff": diff}
    if not out["side"]:
        out["fields"] = {k: f[k] for k in M.PROMPT_FIELDS}
        out["claims_bad"] = sum(not c["ok"] for c in M.check_claims(V.claims, cam["extrinsics_world_to_camera"], cam["intrinsics"]["K"]))
        es = s3_error(dict(row, **out["fields"]))
        if es:
            out["s3_error"] = es
    return out


class RenderIndex:
    def __init__(self, roots):
        self.roots = [Path(r) for r in roots]
        self._ls = {}
        self.receipts = defaultdict(list)
        for root in self.roots:
            for rp in sorted(root.glob("receipts_*.jsonl")):
                for ln in open(rp, encoding="utf-8", errors="replace"):
                    try:
                        rec = json.loads(ln)
                        self.receipts[rec["sid"]].append((root, rec))
                    except Exception:
                        pass

    def names(self, root: Path, mid: str) -> set:
        k = (root, mid)
        if k not in self._ls:
            d = root / "videos" / mid
            self._ls[k] = {e.name for e in os.scandir(d) if e.is_file()} if d.is_dir() else set()
        return self._ls[k]

    def find(self, mid: str, sid: str) -> tuple:
        """-> (root, dict of the four file paths, other directories that also contain the item [{root, same_size}], notes on
            partial directories); root = None if no directory is complete.
        """
        done, partial = [], []
        for root in self.roots:
            nm = self.names(root, mid)
            have = {k: f"{sid}{suf}" in nm for k, suf in SUFFIX.items()}
            if all(have.values()):
                paths = {k: root / "videos" / mid / f"{sid}{suf}" for k, suf in SUFFIX.items()}
                if all(p.stat().st_size > 0 for p in paths.values()):
                    done.append((root, paths))
                    continue
                partial.append(f"{root.name}: zero-byte files")
            elif any(have.values()):
                partial.append(f"{root.name}: only {[k for k, v in have.items() if v]}")
        if not done:
            return None, None, [], partial
        sz = lambda ps: [ps[k].stat().st_size for k in ("mp4", "render")]  # noqa: E731
        also = [{"root": r.name, "same_size": sz(ps) == sz(done[0][1])} for r, ps in done[1:]]
        return done[0][0], done[0][1], also, partial

    def why_missing(self, sid: str) -> str:
        recs = [r for _, r in self.receipts.get(sid, [])]
        if not recs:
            return "no receipt (not rendered yet / receipt not available)"
        if any(r.get("ok") for r in recs):
            return "receipt says ok but files are incomplete (sync unfinished?)"
        if any(r.get("visfail_all") for r in recs):
            return "no candidate camera passed the visibility check (should not occur here)"
        return "render error: " + str(recs[-1].get("err") or (recs[-1].get("tries") or [{}])[-1].get("err") or "?")[:80]


def place(src: Path, dst: Path, link: str) -> str:
    ss = os.stat(src)
    if dst.exists() and os.stat(dst).st_size == ss.st_size:
        return "skip"
    tmp = dst.with_name(f".{dst.name}.tmp{os.getpid()}")
    if link == "hard":
        try:
            os.link(src, tmp)
            os.replace(tmp, dst)
            return "hard"
        except OSError:
            if tmp.exists():
                tmp.unlink()
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)
    return "copy"


def place_all(pairs: list, link: str, workers: int) -> Counter:
    for d in {dst.parent for _, dst in pairs}:
        d.mkdir(parents=True, exist_ok=True)
    cnt = Counter()
    with ThreadPoolExecutor(workers) as ex:
        for r in ex.map(lambda p: place(p[0], p[1], link), pairs):
            cnt[r] += 1
    return cnt


def old_val_order(orig: Path, rows: dict, split: dict) -> list:
    """Validation order used when training without --val-sids: the val split (without censored clips and rows whose npz is
        shorter than the video) shuffled with seed 1026.
    """
    val = []
    for s in split["sids"]["val"]:
        fr = int(rows[s]["video"]["frames"])
        if fr >= CENSOR_T:
            continue
        if int(np.load(orig / rows[s]["files"]["rollout_npz"])["positions"].shape[0]) < fr:
            continue
        val.append(s)
    return [val[i] for i in np.random.default_rng(VAL_SEED).permutation(len(val))]


def main() -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Assembly of the multiview data root")
    ap.add_argument("--orig", required=True)
    ap.add_argument("--plan", nargs="+", required=True)
    ap.add_argument("--drop", default="")
    ap.add_argument("--render-roots", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--link", default="hard", choices=["hard", "copy"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--mention-order", default=str(MEM_ORDER))
    ap.add_argument("--orig-vis", default="", help="canonical visibility result (optional; occlusion statistics of the kept canonical views in the report)")
    ap.add_argument("--no-probe", action="store_true", help="do not check frame counts and sizes of mp4 / PNG (only for very slow disks)")
    ap.add_argument("--dry-run", action="store_true", help="compute rows, run checks and write the report to --out/mv_report.json without placing any media files")
    a = ap.parse_args()
    orig, out = Path(a.orig), Path(a.out)
    if out.resolve() == orig.resolve() or orig.resolve() in out.resolve().parents:
        raise SystemExit("--out must not be the side-view root or inside it (files may be hard links to the originals)")

    rows_list = [json.loads(ln) for ln in open(orig / "metadata.jsonl", encoding="utf-8")]
    by_sid = {r["sid"]: r for r in rows_list}
    split0 = json.loads((orig / "splits" / "split_v3_id.json").read_text(encoding="utf-8"))
    split_of = {s: k for k, v in split0["sids"].items() for s in v}
    from chainreaction.prompts.short_prompt import FROZEN_CUTS, cuts_from_rows
    cuts_ok = cuts_from_rows(rows_list, recompute=True) == {k: tuple(v) for k, v in FROZEN_CUTS.items()}
    log(f"side-view root {len(rows_list)} rows; frozen camera cut points == cut points computed from the side-view metadata: {cuts_ok}")
    if not cuts_ok:
        raise SystemExit("rich_prompt.FROZEN_CUTS differs from the cut points of the side-view metadata; the short prompts of the canonical views would change, stopping")
    mention = {}
    for ln in open(a.mention_order, encoding="utf-8"):
        o = json.loads(ln)
        mention[o["sid"]] = o

    items, keep_plan, seen = [], [], set()
    for pp in a.plan:
        pj = json.loads(Path(pp).read_text(encoding="utf-8"))
        keep_plan += pj.get("keep_orig", [])
        for it in pj["items"]:
            if it["sid"] in seen:
                raise SystemExit(f"duplicate sid in the plans: {it['sid']} (in {pp})")
            seen.add(it["sid"])
            items.append(dict(it, plan=Path(pp).name))
    dropj = json.loads(Path(a.drop).read_text(encoding="utf-8")) if a.drop else {"summary": {}, "drop": {}}
    drop = set(dropj["drop"])
    keep_set = set(keep_plan)
    miss_orig = sorted((keep_set | {it["orig"] for it in items}) - set(by_sid))
    if miss_orig:
        raise SystemExit(f"the plans contain sids that are not in the side-view root, e.g. {miss_orig[:3]}")
    kept = [r["sid"] for r in rows_list if r["sid"] in keep_set and r["sid"] not in drop]
    log(f"plans: kept canonical views {len(keep_set)}, drop list {len(drop)} (of which kept {len(drop & keep_set)}), remaining canonical views {len(kept)}; planned new views {len(items)} (from {len(a.plan)} plans)")
    bad_split = [it["sid"] for it in items if it["split"] != split_of.get(it["orig"])]
    if bad_split:
        raise SystemExit(f"split in the plans differs from the side-view split, e.g. {bad_split[:3]}")
    not_in_drop = [it["sid"] for it in items if it["orig"] not in keep_set and it["orig"] not in drop]
    if not_in_drop:
        raise SystemExit(f"a configuration with new views is neither kept nor dropped, e.g. {not_in_drop[:3]}")

    ri = RenderIndex(a.render_roots)
    log(f"{len(ri.roots)} render output directories, {sum(len(v) for v in ri.receipts.values())} receipts")
    tasks, missing, dups, partial_all = [], [], [], []
    for it in items:
        root, paths, also, partial = ri.find(it["mid"], it["sid"])
        if partial:
            partial_all.append({"sid": it["sid"], "partial": partial})
        if root is None:
            missing.append({"sid": it["sid"], "orig": it["orig"], "mid": it["mid"], "split": it["split"],
                            "reason": f"files incomplete (partially present): {partial}" if partial else ri.why_missing(it["sid"])})
            continue
        if also:
            dups.append({"sid": it["sid"], "used": root.name, "also": also})
        rc = [r for rt, r in ri.receipts.get(it["sid"], []) if rt == root and r.get("ok")]
        tasks.append({"item": it, "orig_row": by_sid[it["orig"]], "files": {k: str(v) for k, v in paths.items()}, "orig_root": str(orig),
                      "probe": not a.no_probe, "src_name": root.name, "receipt": rc[-1] if rc else None, "mention": mention.get(it["orig"])})
    log(f"new views: complete {len(tasks)}, missing {len(missing)}, in several places {len(dups)}, partially complete {len(partial_all)}")

    with ProcessPoolExecutor(a.workers) as ex:
        t1 = time.time()
        res_new = list(ex.map(build_new_row, tasks, chunksize=16))
        log(f"checked new views and recomputed prompts: {len(res_new)} rows, {time.time() - t1:.0f} s")
        t1 = time.time()
        res_orig = list(ex.map(build_orig_row, [{"row": by_sid[s], "orig_root": str(orig)} for s in kept], chunksize=32))
        log(f"recomputed prompts of kept canonical views with their camera: {len(res_orig)} rows, {time.time() - t1:.0f} s")
    new_rows, invalid = {}, []
    item_by_sid = {x["sid"]: x for x in items}
    task_by_sid = {x["item"]["sid"]: x for x in tasks}
    for r in res_new:
        if r["row"] is None:
            it = item_by_sid[r["sid"]]
            invalid.append({"sid": r["sid"], "orig": it["orig"], "mid": it["mid"], "split": it["split"], "reason": "checks failed: " + ";".join(r["issues"])})
        else:
            new_rows[r["sid"]] = r
    missing += invalid
    regen, unexpected, regen_s3_fail = {}, [], []
    for r in res_orig:
        if not r["side"] and r.get("s3_error"):
            regen_s3_fail.append({"sid": r["sid"], "error": r["s3_error"]})
        elif not r["side"]:
            regen[r["sid"]] = r
        elif r["diff"]:
            unexpected.append({"sid": r["sid"], "diff": r["diff"]})
    final_orig = []
    for s in kept:
        row = by_sid[s]
        if s in regen:
            row = dict(row)
            row.update(regen[s]["fields"])
        final_orig.append(row)
    final_new = [new_rows[s]["row"] for s in sorted(new_rows)]
    all_rows = final_orig + final_new
    log(f"data root rows {len(all_rows)} = canonical {len(final_orig)} (prompts recomputed {len(regen)}) + new views {len(final_new)}")

    sid_split = {r["sid"]: split_of[r["sid"]] if r["sid"] in split_of else split_of[r["mv"]["orig"]] for r in all_rows}
    in_d = set(sid_split)
    orig_of = {r["sid"]: (r["mv"]["orig"] if "mv" in r else r["sid"]) for r in all_rows}
    sp1 = {k: v for k, v in split0.items() if k not in ("sids", "tags", "counts", "tag_counts")}
    sp1.update(version=f"{split0['version']}_mv", mode="id+mv", n_rows=len(all_rows))
    sp1["sids"] = {k: sorted(s for s in in_d if sid_split[s] == k) for k in split0["sids"]}
    tag_of = defaultdict(set)
    for t_, lst in split0["tags"].items():
        for s in lst:
            tag_of[s].add(t_)
    sp1["tags"] = {t_: sorted(s for s in in_d if t_ in tag_of.get(orig_of[s], ())) for t_ in split0["tags"]}
    sp1["counts"] = {k: len(v) for k, v in sp1["sids"].items()}
    sp1["tag_counts"] = {k: {t_: sum(1 for s in sp1["sids"][k] if t_ in tag_of.get(orig_of[s], ())) for t_ in split0["tags"]} for k in sp1["sids"]}
    sp1["mv"] = {"orig_version": split0["version"], "rule": "new-view sids inherit the split and labels of their configuration; dropped canonical views are in no split",
                 "plans": [Path(p).name for p in a.plan], "drop": Path(a.drop).name if a.drop else None}
    val_old = old_val_order(orig, by_sid, split0)
    kept_set = set(kept)
    val_side = [s for s in val_old if s in kept_set]

    no_mention = sorted({orig_of[s] for s in in_d} - set(mention))
    if no_mention:
        raise SystemExit(f"mention_order.jsonl lacks {len(no_mention)} configurations, e.g. {no_mention[:3]}")

    link_cnt, n_missing_files = Counter(), 0
    if not a.dry_run:
        out.mkdir(parents=True, exist_ok=True)
        pairs = []
        for r in final_orig:
            for k, rel in r["files"].items():
                pairs.append((orig / rel, out / rel))
        for sid, rn in new_rows.items():
            t_ = task_by_sid[sid]
            F, st = t_["files"], std_files(sid)
            pairs += [(Path(F["mp4"]), out / st["mp4"]), (Path(F["f0"]), out / st["first_frame"]), (Path(F["render"]), out / st["render_meta"]),
                      (Path(F["spec"]), out / st["scene_spec"]), (orig / by_sid[t_["item"]["orig"]]["files"]["rollout_npz"], out / st["rollout_npz"])]
        miss_src = [str(src) for src, _ in pairs if not src.exists()]
        if miss_src:
            raise SystemExit(f"{len(miss_src)} source files missing (incomplete side-view root?), e.g. {miss_src[:3]}; no files placed")
        t1 = time.time()
        link_cnt = place_all(pairs, a.link, a.workers)
        log(f"placed {len(pairs)} files: {dict(link_cnt)}, {time.time() - t1:.0f} s")
        n_missing_files = sum(1 for r in all_rows for rel in r["files"].values() if not (out / rel).exists())
        (out / "splits").mkdir(exist_ok=True)

        def wtext(p: Path, text: str):
            tmp = p.with_name(f".{p.name}.tmp{os.getpid()}")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, p)
        wtext(out / "metadata.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_rows))
        wtext(out / "splits" / "split_v3_id.json", json.dumps(sp1, ensure_ascii=False))
        wtext(out / "splits" / "val_side.txt", "".join(s + "\n" for s in val_side))
        mo_rows = []
        for r in all_rows:
            o = dict(mention[orig_of[r["sid"]]])
            o["sid"] = r["sid"]
            mo_rows.append(o)
        wtext(out / "mention_order.jsonl", "".join(json.dumps(o, ensure_ascii=False) + "\n" for o in mo_rows))

    per_mech = defaultdict(lambda: {"orig": 0, "views": 0, "configs": set()})
    for r in all_rows:
        m = per_mech[r["mechanism"]]
        m["views" if "mv" in r else "orig"] += 1
        m["configs"].add(orig_of[r["sid"]])
    pm = {k: {"orig": v["orig"], "views": v["views"], "configs": len(v["configs"])} for k, v in sorted(per_mech.items())}
    cfg_views = Counter(orig_of[s] for s in new_rows)
    cfgs_all = {orig_of[r["sid"]] for r in all_rows}
    planned_cfg = {it["orig"] for it in items} | set(kept)
    lost_cfg = sorted(planned_cfg - cfgs_all)
    vis_stat = {}
    if a.orig_vis:
        ov = json.loads(Path(a.orig_vis).read_text())
        ex = [ov[s]["excess_max"] for s in kept if s in ov]
        vis_stat = {"kept_orig_with_vis_result": len(ex), "kept_orig_excess_max_p50_p90_max": [round(float(np.percentile(ex, 50)), 3), round(float(np.percentile(ex, 90)), 3), round(float(max(ex)), 3)] if ex else None,
                    "dropped_with_vis_result": sum(1 for s in drop if s in ov)}
    warns = Counter()
    for r in res_new:
        for w in r["warn"]:
            warns[w.split(":")[0].split("(")[0][:40]] += 1
    report = {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": round(time.time() - t0, 1), "dry_run": a.dry_run,
        "inputs": {"orig": str(orig), "plans": a.plan, "drop": a.drop, "render_roots": a.render_roots, "link": a.link},
        "cuts_frozen_equals_recomputed_on_orig": cuts_ok,
        "orig": {"rows": len(rows_list), "kept_in_plans": len(keep_set), "dropped": len(drop & keep_set), "kept_final": len(final_orig),
                 "kept_by_split": dict(Counter(sid_split[s] for s in kept)), "dropped_by_split": dict(Counter(split_of[s] for s in drop & keep_set)),
                 "prompt_regenerated": len(regen), "prompt_regenerated_by_mechanism": dict(Counter(by_sid[s]["mechanism"][:4] for s in regen)),
                 "prompt_regenerated_claims_bad": sum(r["claims_bad"] for r in regen.values()), "prompt_regen_kept_old_text_s3_fail": regen_s3_fail,
                 "unexpected_prompt_diff_on_canonical_camera": unexpected, "vis": vis_stat},
        "views": {"planned": len(items), "assembled": len(final_new), "missing_or_invalid": len(missing),
                  "missing_by_reason": dict(Counter(m["reason"].split(":")[0].split(";")[0] for m in missing)),
                  "assembled_by_split": dict(Counter(sid_split[r["sid"]] for r in final_new)), "planned_by_split": dict(Counter(it["split"] for it in items)),
                  "duplicates_in_several_roots": dups[:20], "n_duplicates": len(dups), "n_duplicates_with_different_files": sum(1 for d in dups if not all(x["same_size"] for x in d["also"])), "partial_files": partial_all[:20], "n_partial": len(partial_all),
                  "from_root": dict(Counter(r["mv"]["src"] for r in final_new)), "warnings": dict(warns),
                  "views_per_config": dict(sorted(Counter(cfg_views.values()).items()))},
        "configs": {"total_in_D": len(cfgs_all), "planned": len(planned_cfg), "lost_all_rows": lost_cfg[:50], "n_lost": len(lost_cfg),
                    "orig_only": len({orig_of[r["sid"]] for r in final_orig} - set(cfg_views)),
                    "views_only": len(set(cfg_views) - {r["sid"] for r in final_orig})},
        "split_counts": sp1["counts"], "per_mechanism": pm,
        "claims_checked": [sum(r["claims"][0] for r in res_new if r.get("claims")), sum(r["claims"][1] for r in res_new if r.get("claims"))],
        "geometry": {"objects_checked": sum(r["geo"]["n"] for r in res_new if r.get("geo")), "outside_box": sum(r["geo"]["outside"] for r in res_new if r.get("geo")),
                     "max_center_err_px": round(max([r["geo"]["max_err_px"] for r in res_new if r.get("geo")] or [0.0]), 2)},
        "files": {"placed": dict(link_cnt), "rows_with_missing_files": n_missing_files},
        "val_side": {"n": len(val_side), "old_order_n": len(val_old), "dropped_from_val": len(val_old) - len(val_side)},
    }
    if not a.dry_run:
        h = {"metadata.jsonl": sha256_of(out / "metadata.jsonl"), "splits/split_v3_id.json": sha256_of(out / "splits/split_v3_id.json"),
             "mention_order.jsonl": sha256_of(out / "mention_order.jsonl"), "splits/val_side.txt": sha256_of(out / "splits/val_side.txt")}
        report["sha256"] = h
        (out / "mv_missing_views.jsonl").write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in missing), encoding="utf-8")
    else:
        out.mkdir(parents=True, exist_ok=True)
    (out / "mv_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"report -> {out / 'mv_report.json'}")
    print(json.dumps({k: report[k] for k in ("orig", "views", "configs", "split_counts", "claims_checked", "geometry", "files", "val_side")}, ensure_ascii=False, indent=1), flush=True)
    bad = n_missing_files or unexpected
    if bad:
        log(f"{n_missing_files} rows lack files and {len(unexpected)} canonical views have recomputed prompts that differ under the standard camera (should be 0); see the report")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
