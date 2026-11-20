"""Read-only acceptance summary of the off-center renders (standard library only; existing receipts are not modified).
Writes acceptance.jsonl and returns a summary. Frame counts come from ffprobe, or from Blender's movieclip probe when
ffprobe is not available; colour readings come from the full-range decode audit.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import struct
import subprocess
import time

WEIGHTS = {"0": 1}
SUFFIXES = (".mp4", "__render.json", "__f0.png", "__spec.json", "__depth0.npy", "__depth0_ray.npy", "__props0.npy")


def _json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def _quantile(values, p):
    values = sorted(values)
    if not values:
        return None
    index = (len(values) - 1) * p
    lo, hi = math.floor(index), math.ceil(index)
    return values[lo] * (hi - index) + values[hi] * (index - lo) if hi != lo else values[lo]


def _distribution(values):
    values = [float(x) for x in values if _finite(x)]
    return {"n": len(values), "min": min(values) if values else None,
            "mean": statistics.mean(values) if values else None,
            "median": _quantile(values, .5), "p50": _quantile(values, .5),
            "p90": _quantile(values, .9), "p95": _quantile(values, .95), "p99": _quantile(values, .99),
            "max": max(values) if values else None}


def _assign(items, channel):
    loads = {key: 0 for key in WEIGHTS}
    assigned = {key: [] for key in WEIGHTS}
    for item in sorted(items, key=lambda x: (-int(x["frames"]), x["sid"])):
        key = min(WEIGHTS, key=lambda k: (loads[k] / WEIGHTS[k], k))
        assigned[key].append(item)
        loads[key] += int(item["frames"])
    return assigned[channel]


_BLENDER_PROBE = '''import bpy, json, sys
rows = {}
for path in json.load(sys.stdin):
    clip = None
    try:
        clip = bpy.data.movieclips.load(path)
        rows[path] = {"measured": True, "width": int(clip.size[0]), "height": int(clip.size[1]),
                      "frames": int(clip.frame_duration), "fps": float(clip.fps),
                      "source": "Blender movieclips.load: size/fps/frame_duration; decoder-reported, no render/transcode"}
    except Exception as exc:
        rows[path] = {"measured": False, "reason": "Blender movieclip load failed: " + type(exc).__name__}
    finally:
        if clip is not None:
            bpy.data.movieclips.remove(clip)
print("MV2_MOVIECLIP_PROBE=" + json.dumps(rows))
'''


def _probe_blender(paths, blender, blender_env=None):
    paths = [str(Path(p).resolve()) for p in paths]
    if not blender or not Path(blender).is_file():
        return {p: {"measured": False, "reason": "no usable ffprobe or supplied Blender probe"} for p in paths}
    probe_env = dict(os.environ if blender_env is None else blender_env)
    for key in ("PYTHONHOME", "PYTHONPATH"):
        probe_env.pop(key, None)
    probe_env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    try:
        result = subprocess.run([str(blender), "--background", "--factory-startup", "--threads", "1", "--python-exit-code", "1",
                                 "--python-expr", _BLENDER_PROBE], input=json.dumps(paths), capture_output=True, text=True,
                                env=probe_env,
                                timeout=max(60, len(paths) * 2 + 30))
        prefix = "MV2_MOVIECLIP_PROBE="
        records = next((json.loads(line[len(prefix):]) for line in result.stdout.splitlines() if line.startswith(prefix)), {})
        return {p: records.get(p, {"measured": False, "reason": "Blender probe did not return a valid result", "exit_code": result.returncode}) for p in paths}
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return {p: {"measured": False, "reason": "Blender probe failed or timed out"} for p in paths}


def _probe(path, blender=None, blender_env=None):
    exe = shutil.which("ffprobe")
    if not exe:
        return _probe_blender([path], blender, blender_env)[str(Path(path).resolve())]
    try:
        result = subprocess.run([exe, "-v", "error", "-count_frames", "-select_streams", "v:0",
                                 "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,nb_read_frames,duration",
                                 "-of", "json", str(path)], capture_output=True, text=True, timeout=60)
        if result.returncode:
            return {"measured": False, "reason": "ffprobe failed", "exit_code": result.returncode}
        stream = json.loads(result.stdout)["streams"][0]
        return {"measured": True, "width": int(stream["width"]), "height": int(stream["height"]),
                "frames": int(stream["nb_read_frames"]), "fps": float(Fraction(stream["avg_frame_rate"])),
                "r_frame_rate": stream["r_frame_rate"], "avg_frame_rate": stream["avg_frame_rate"],
                "duration_s": float(stream["duration"]) if "duration" in stream else None,
                "source": "ffprobe -count_frames, actual encoded video"}
    except (OSError, ValueError, KeyError, IndexError, ZeroDivisionError, subprocess.TimeoutExpired):
        return {"measured": False, "reason": "ffprobe did not return valid frame/fps/dimension measurements"}


def _det3(matrix):
    a, b, c = matrix[0][:3], matrix[1][:3], matrix[2][:3]
    return a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])


def _row(item, path, receipt, blender=None, probe_cache=None, blender_env=None, color_policy=None):
    sid, expected_frames = item["sid"], int(item["frames"])
    row = {"sid": sid, "orig": item.get("orig"), "mid": item.get("mid"), "split": item.get("split"),
           "expected_frames": expected_frames, "gates": {}, "passed": False}

    def gate(name, passed, value=None, rule=None, evidence="render metadata"):
        row["gates"][name] = {"passed": passed, "value": value, "rule": rule, "evidence": evidence}

    if path is None:
        gate("artifact_set", False, None, "all seven published artifacts")
        row["status"] = "missing_product"
        row["receipt_error"] = receipt.get("err") or receipt.get("reason") if receipt else None
        return row, []
    meta = _json(path)
    folder = path.parent
    files = {suffix: folder / (sid + suffix) for suffix in SUFFIXES}
    missing = [suffix for suffix, p in files.items() if not p.is_file() or p.stat().st_size == 0]
    gate("artifact_set", not missing, {"missing": missing, "render_meta": str(path)}, "all seven nonempty published artifacts", "filesystem")
    gate("scene_id", meta.get("scene_id") == sid, meta.get("scene_id"), sid)
    v2 = meta.get("v2") or {}
    quality, vis, color = v2.get("first_frame_quality") or {}, meta.get("visibility") or {}, v2.get("color_validation") or {}
    objects = quality.get("objects") or {}
    sizes = [value.get("size_px") for value in objects.values()]
    tracks = (meta.get("tracks_2d") or {}).get("per_object") or {}
    gate("minimum_dynamic_object_px", bool(sizes) and all(_finite(x) and x >= 18.9 for x in sizes) and set(objects) == set(tracks),
         {"objects": {k: v.get("size_px") for k, v in objects.items()}, "minimum": min(sizes) if sizes and all(_finite(x) for x in sizes) else None},
         "every simulation dynamic object at frame0 sqrt(pixel_bbox_area)>=18.9; same object set as tracks")
    for key in ("envelope_offset_max", "envelope_bbox_center_offset_max"):
        value = quality.get(key)
        gate(key, _finite(value) and value >= .10, value, ">=0.10")
    gate("framing_no_future_selection", quality.get("uses_future_trajectory") is False, quality.get("uses_future_trajectory"), "False")
    for key, limit in (("excess_max", .2), ("occ_max", .6)):
        value = vis.get(key)
        gate("visibility_" + key, _finite(value) and 0 <= value <= limit, value, f"<={limit}")
    counts = {key: vis.get(key) for key in ("frames_checked", "v2_props_frames_checked", "v2_floor_frames_checked")}
    gate("visibility_all_frames", vis.get("v2_all_frames") is True and all(v == expected_frames for v in counts.values()), counts,
         "mechanism / props / allowed-best baseline each check every video frame")
    gate("props_zero_occlusion", vis.get("v2_prop_occlusions") == [], vis.get("v2_prop_occlusions"), "zero prop-blocked sampled surface points on every frame")
    props = v2.get("props") or []
    gate("props_count_and_outer", 2 <= len(props) <= 4 and sum(p.get("outer") is True for p in props) >= 2,
         {"count": len(props), "outer": sum(p.get("outer") is True for p in props)}, "2..4 props, >=2 outer")
    gate("render_settings", meta.get("engine") == "CYCLES" and meta.get("samples") == 128 and meta.get("resolution") == [640, 360]
         and meta.get("fps") == 24 and meta.get("frames") == expected_frames and meta.get("cycles_device") == "GPU" and meta.get("denoising") is True,
         {k: meta.get(k) for k in ("engine", "samples", "resolution", "fps", "frames", "cycles_device", "denoising")},
         "Cycles128,640x360,24fps,original planned duration,GPU denoising")
    video_key = str(files[".mp4"].resolve())
    probe = ((probe_cache or {}).get(video_key) or _probe(files[".mp4"], blender, blender_env)) if ".mp4" not in missing else {"measured": False, "reason": "missing video"}
    probe_pass = probe.get("width") == 640 and probe.get("height") == 360 and probe.get("frames") == expected_frames and probe.get("fps") == 24
    gate("encoded_video", probe_pass if probe["measured"] else None, probe, "actual 640x360,24fps,planned frame count", "ffprobe or Blender movieclip actual video probe; None means unverified")
    if "__f0.png" not in missing:
        with files["__f0.png"].open("rb") as f:
            header = f.read(24)
        dimensions = list(struct.unpack(">II", header[16:24])) if len(header) == 24 and header[:8] == b"\x89PNG\r\n\x1a\n" else None
        gate("first_frame_png", dimensions == [640, 360], {"resolution": dimensions, "sha256": _sha(files["__f0.png"])}, "640x360 PNG", "PNG IHDR + bytes")
        work = Path(receipt["work"]) if receipt and receipt.get("work") else None
        source = work / (sid + "__frames") / "f0000.png" if work else None
        row["first_png_source_match"] = {"measured": bool(source and source.is_file()), "identical": _sha(source) == _sha(files["__f0.png"]) if source and source.is_file() else None}
        if row["first_png_source_match"]["measured"]:
            gate("first_png_source_identical", row["first_png_source_match"]["identical"], True, "same bytes as selected render f0000", "SHA256")
    pm, vm, delta = color.get("png_mean_rgb"), color.get("video0_pc_mean_rgb"), color.get("video0_minus_png_mean_rgb")
    gate("pc_color_audit", all(_finite(x) for x in (pm, vm, delta)) and "in_range=pc" in str(color.get("decode", ""))
         and abs((vm - pm) - delta) < 1e-7 if all(_finite(x) for x in (pm, vm, delta)) else False,
         color, "stored original BT.601 PC audit with consistent means", "existing driver audit; helper does not decode again")
    gate("video_pc_brightness", _finite(vm) and 55 <= vm <= 115, vm, "55<=video0 PC RGB mean<=115")
    threshold = color_policy["threshold"] if color_policy is not None else 3.
    gate("video_png_mean_difference", _finite(delta) and abs(delta) <= threshold, delta,
         f"abs(video0 PC mean-PNG mean)<={threshold:.17g}")
    if color_policy is not None:
        gate("color_policy_identity", color.get("color_policy_sha256") == color_policy["policy_sha256"]
             and color.get("delta_threshold") == threshold,
             {"sha256": color.get("color_policy_sha256"), "threshold": color.get("delta_threshold")},
             "driver and final acceptance use the exact same frozen color policy")
    camera = meta.get("camera") or {}
    try:
        K, E = camera["intrinsics"]["K"], camera["extrinsics_world_to_camera"]
        det = _det3(E)
        flags = {key: container[key] for container in (meta, v2, camera) for key in ("mirror", "mirrored", "flip_x", "horizontal_flip") if key in container}
        positive = _finite(det) and abs(det - 1) < 1e-5 and K[0][0] > 0 and K[1][1] > 0 and not any(flags.values())
        gate("no_mirror_configuration", positive, {"rotation_determinant": det, "explicit_flags": flags},
             "proper camera rotation,positive focal scales,no enabled mirror flags", "metadata configuration; encoded-pixel flip not independently measured")
    except (KeyError, TypeError, IndexError):
        gate("no_mirror_configuration", None, None, "camera metadata required", "unverified")
    samples = vis.get("v2_visibility_samples") or []
    row["visibility_evidence"] = {"scope": "surface-sample rays, not pixelwise mesh visibility", "detailed_frame_object_rows": len(samples),
                                  "full_frame_summary": counts, "detailed_frames": len({x.get("frame") for x in samples})}
    timing = v2.get("frame_seconds") or []
    timing_ok = len(timing) == expected_frames and all(_finite(t) and t > 0 for t in timing)
    row["pure_render_timing"] = {"valid": timing_ok, **_distribution(timing)}
    row["color"] = {"png_mean_rgb": pm, "video0_pc_mean_rgb": vm, "delta": delta}
    row["failed_gates"] = [key for key, value in row["gates"].items() if value["passed"] is False]
    row["unverified_gates"] = [key for key, value in row["gates"].items() if value["passed"] is None]
    row["passed"] = not row["failed_gates"] and not row["unverified_gates"]
    row["status"] = "accepted" if row["passed"] else "unverified" if not row["failed_gates"] else "rejected"
    return row, timing if timing_ok else []


def summarize(out: Path, render_root: Path, plan: Path, reference: Path | None,
              channel: str, mode: str, elapsed_s: float, blender: Path | str | None = None,
              blender_env: dict | None = None, color_policy: dict | None = None) -> dict:
    """out/acceptance.jsonl is created new; the caller writes the summary (existing reports are never overwritten)."""
    if not _finite(elapsed_s) or elapsed_s <= 0:
        raise ValueError("elapsed_s must be a positive number of seconds measured by the caller")
    out, render_root, plan = Path(out), Path(render_root), Path(plan)
    if (out / "acceptance.jsonl").exists():
        raise FileExistsError(out / "acceptance.jsonl")
    started = time.monotonic()
    document = _json(plan)
    info = document.get("summary") or {}
    all_items = document["items"]
    all_scope = mode in ("smoke", "local", "review", "test") or info.get("smoke_from_shard") == channel or info.get("report_scope") == "all_items"
    if not all_scope and channel not in WEIGHTS:
        raise ValueError("a production report needs one of the shards in WEIGHTS; use mode=smoke/review/local for a whole small plan")
    items = all_items if all_scope else _assign(all_items, channel)
    if len({x["sid"] for x in items}) != len(items):
        raise ValueError("duplicate sids in the plan")
    receipt_map = defaultdict(list)
    for path in sorted(render_root.rglob("receipts*.jsonl"), key=lambda p: (p.stat().st_mtime_ns, str(p))):
        for line in path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                receipt_map[record["sid"]].append(record)
    products = defaultdict(list)
    for path in (render_root / "videos").rglob("*__render.json"):
        products[path.name[:-len("__render.json")]].append(path)
    duplicate_products = {sid: [str(p) for p in pp] for sid, pp in products.items() if len(pp) > 1}
    expected = {x["sid"] for x in items}
    unexpected = sorted(set(products) - expected)
    summaries = [{"source": str(p), **_json(p)} for p in sorted(render_root.glob("summary_*.json"), key=lambda p: (p.stat().st_mtime_ns, str(p)))]
    probe_cache = {}
    if not shutil.which("ffprobe") and blender:
        movies = [pp[0].with_name(sid + ".mp4") for sid, pp in products.items() if sid in expected and len(pp) == 1]
        probe_cache = _probe_blender([p for p in movies if p.is_file()], blender, blender_env)
    rows, timings, reject_stages, reject_reasons = [], [], Counter(), Counter()
    attempts_total, process_errors = 0, 0
    attempted_color_deltas = []
    for item in items:
        sid = item["sid"]
        receipt = receipt_map[sid][-1] if receipt_map.get(sid) else None
        tries = receipt.get("tries", []) if receipt else []
        if not tries and len(products.get(sid, [])) == 1:
            tries = ((_json(products[sid][0]).get("v2") or {}).get("camera_selection") or {}).get("tries", [])
        attempts_total += len(tries)
        for attempt in tries:
            attempt_delta = (attempt.get("color_audit") or {}).get("video0_minus_png_mean_rgb")
            if _finite(attempt_delta):
                attempted_color_deltas.append(abs(attempt_delta))
            if attempt.get("ok") is not True:
                stage = attempt.get("stage") or attempt.get("v2_reject") or ("process_error" if attempt.get("err") else "unknown_legacy_receipt")
                reject_stages[str(stage)] += 1
                reject_reasons[str(attempt.get("reason") or attempt.get("err") or stage)] += 1
                process_errors += int("err" in attempt)
        disabled = bool((item.get("pre_rejected") or {}).get("do_not_render"))
        explicit_disabled = disabled and receipt and receipt.get("ok") is False and bool(receipt.get("pre_rejected")) and receipt.get("visfail_all") is True
        explicit_exhausted = (receipt and receipt.get("ok") is False and receipt.get("visfail_all") is True
                              and receipt.get("exhausted_all_candidates") is True and not receipt.get("err")
                              and not any("err" in attempt for attempt in tries))
        explicit_batch_exhausted = (receipt and receipt.get("ok") is False and receipt.get("visfail_all") is True
                                    and receipt.get("exhausted_confirmation_candidates") is True
                                    and receipt.get("exhaustion_scope") == "batch_confirmable_candidates"
                                    and (receipt.get("batch_visibility") or {}).get("status") == "batch_filtered"
                                    and not receipt.get("err") and not any("err" in t for t in tries))
        limit = (receipt or {}).get("max_tries", 0)
        actual_attempts = (receipt or {}).get("attempt_count", len(tries))
        explicit_limit = (receipt and receipt.get("ok") is False and receipt.get("visfail_all") is True
                          and receipt.get("attempt_limit_reached") is True and receipt.get("exhausted_all_candidates") is False
                          and isinstance(limit, int) and not isinstance(limit, bool) and limit > 0
                          and actual_attempts == limit and len(tries) == actual_attempts
                          and not receipt.get("err") and not any("err" in attempt for attempt in tries))
        if disabled and products.get(sid):
            row, timing = {"sid": sid, "status": "unexpected_pre_rejected_product", "passed": False, "gates": {},
                           "error": "frozen plan says do_not_render but product exists"}, []
        elif not products.get(sid) and (explicit_disabled or explicit_exhausted or explicit_batch_exhausted or explicit_limit):
            status = "plan_pre_rejected" if explicit_disabled else "attempt_limit_reached" if explicit_limit else "batch_candidates_exhausted" if explicit_batch_exhausted else "candidate_exhausted"
            row, timing = {"sid": sid, "status": status, "passed": None, "expected_missing": True,
                           "reason": receipt.get("pre_rejected") or receipt.get("reason"), "gates": {},
                           "evidence": "explicit frozen driver receipt; no product published"}, []
        else:
            try:
                row, timing = _row(item, products[sid][0] if len(products.get(sid, [])) == 1 else None, receipt, blender, probe_cache, blender_env, color_policy)
            except (OSError, ValueError, TypeError, KeyError, IndexError, struct.error) as exc:
                row, timing = {"sid": sid, "status": "invalid_metadata", "passed": False, "gates": {}, "error": f"{type(exc).__name__}: {exc}"}, []
        row["attempts"] = actual_attempts
        row["max_tries"] = limit
        row["max_tries_unit"] = "render_confirmation_attempts_per_clip"
        row["prefilter_rejected"] = (receipt or {}).get("prefilter_rejected", 0)
        row["blender_calls"] = (receipt or {}).get("blender_calls")
        row["blender_calls_by_phase"] = (receipt or {}).get("blender_calls_by_phase")
        row["encoding_jobs"] = (receipt or {}).get("encoding_jobs")
        row["wall_seconds"] = (receipt or {}).get("wall_seconds")
        row['started_elapsed_s'] = (receipt or {}).get('started_elapsed_s')
        row['finished_elapsed_s'] = (receipt or {}).get('finished_elapsed_s')
        row['color_stats'] = (receipt or {}).get('color_stats', {})
        row['point_cache_cleanup'] = (receipt or {}).get('point_cache_cleanup', {})
        row['color_preflights'] = [t['color_preflight'] for t in tries if t.get('color_preflight')]
        row['smoke_role'] = (info.get('smoke_roles') or {}).get(sid)
        row["batch_visibility"] = (receipt or {}).get("batch_visibility", {"enabled": False})
        row["batch_confirmation_disagreements"] = (receipt or {}).get("batch_confirmation_disagreements", [])
        row["reject_stage_counts"] = dict(Counter(str(t.get("stage") or t.get("v2_reject") or "unknown_legacy_receipt") for t in tries if t.get("ok") is not True))
        rows.append(row)
        if _finite((row.get("color") or {}).get("delta")):
            attempted_color_deltas.append(abs(row["color"]["delta"]))
        timings.extend(timing)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "acceptance.jsonl").open("x") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    expected_missing = [r for r in rows if r.get("expected_missing")]
    active = [r for r in rows if r["status"] != "plan_pre_rejected"]
    attempt_values = [r["attempts"] for r in active]
    attempt_stats = {**_distribution(attempt_values), "sum": sum(attempt_values),
                     "histogram": dict(sorted(Counter(attempt_values).items()))}
    accepted = [r for r in active if r["passed"]]
    frames = sum(r["expected_frames"] for r in accepted)
    gate_failed = Counter(key for r in active for key, value in r["gates"].items() if value["passed"] is False)
    gate_unknown = Counter(key for r in active for key, value in r["gates"].items() if value["passed"] is None)
    gpu_sets = [tuple(s.get("gpus", [])) for s in summaries if s.get("gpus")]
    gpu_count = len(gpu_sets[-1]) if gpu_sets else None
    driver_seconds = sum(float(s["elapsed_s"]) for s in summaries if _finite(s.get("elapsed_s")))
    driver_total_seconds = sum(float(s.get("total_elapsed_s", s.get("elapsed_s", 0))) for s in summaries)
    driver_frames = sum(int(s.get("frames", 0)) for s in summaries)
    worker_count = (gpu_count * int(summaries[-1].get('per_gpu',1))) if gpu_count and summaries else 0
    completed = sorted((r for r in accepted if _finite(r.get('finished_elapsed_s'))), key=lambda r:r['finished_elapsed_s'])
    steady = {'measured':False, 'warmup_completed_rows':worker_count,
              'rule':'exclude first actual_worker_count completed clips; include tail drain', 'scope':'accepted frame completions'}
    if worker_count and len(completed)>worker_count:
        begin=completed[worker_count-1]['finished_elapsed_s'];end=max(driver_seconds,completed[-1]['finished_elapsed_s'])
        count=sum(r['expected_frames'] for r in completed[worker_count:]);duration=end-begin
        if duration>0:
            fps=count/duration/gpu_count
            steady.update(measured=True,begin_s=begin,end_s=end,seconds=duration,frames=count,
                          frames_per_second_per_gpu=fps,frames_per_hour_per_gpu=fps*3600,
                          naive_full_21_gpu_hours=784188/(fps*21*3600) if fps else None)
    color_totals={k:sum(int(r['color_stats'].get(k,0)) for r in active) for k in
                  ('full_failures','preflight_failures','color_retries','preflight_requested','preflight_checked','color_exhausted')}
    preflights=[p for r in active for p in r['color_preflights']]
    compared=[p for p in preflights if _finite(p.get('formal_delta_difference'))]
    risky=[r for r in active if isinstance(r.get('smoke_role'),dict) and r['smoke_role'].get('role')=='color_risk']
    driver_errors = any(s.get("failed", s.get("fail", 0)) or s.get("candidate_errors", 0) for s in summaries)
    unexplained = [r for r in rows if r.get("passed") is not True and not r.get("expected_missing")]
    complete = bool(rows) and not unexplained and not duplicate_products and not unexpected and not driver_errors and process_errors == 0
    quality_all_pass = len(accepted) == len(rows) and bool(rows)
    production = mode in ("render", "production", "full")
    ref = {"provided": False}
    if reference is not None:
        reference = Path(reference)
        try:
            document_ref = _json(reference)
        except (OSError, ValueError) as exc:
            document_ref = {"rows": [], "error": type(exc).__name__}
        reference_rows = document_ref.get("rows") or []
        ref = {"provided": True, "non_gating": True, "path": str(reference),
               "sha256": _sha(reference) if reference.is_file() else None, "rows": reference_rows,
               "measurement_report": {k: v for k, v in document_ref.items() if k != "rows"},
               "mean_rgb": _distribution([r.get("video0_pc_mean_rgb") for r in reference_rows]),
               "abs_mean_delta": _distribution([abs(r["video0_minus_png_mean_rgb"]) for r in reference_rows if _finite(r.get("video0_minus_png_mean_rgb"))]),
               "same_channel": channel, "provenance": "same-channel legacy audit supplied by caller; helper does not rerender or redecode reference"}
    return {"schema": "chainreaction.offcenter.acceptance.v1", "channel": channel, "mode": mode,
            "plan": str(plan), "plan_sha256": _sha(plan), "render_root": str(render_root),
            "plan_scope": "all_items" if all_scope else "frozen weighted LPT channel subset",
            "passed": complete and (production or quality_all_pass), "complete": complete,
            "quality_all_pass": quality_all_pass,
            "success_policy": "production permits explicitly receipted pre-rejection/candidate exhaustion/confirmation-budget skip" if production else "smoke/review requires every requested item accepted",
            "requested": len(items), "active_requested": len(active), "accepted": len(accepted),
            "failed_or_unverified": len(unexplained), "plan_pre_rejected": len(rows) - len(active),
            "candidate_exhausted": sum(r["status"] == "candidate_exhausted" for r in rows),
            "batch_candidates_exhausted": sum(r["status"] == "batch_candidates_exhausted" for r in rows),
            "attempt_limit_skipped": sum(r["status"] == "attempt_limit_reached" for r in rows),
            "attempt_limit_skipped_sids": [r["sid"] for r in rows if r["status"] == "attempt_limit_reached"],
            "attempts_distribution": attempt_stats,
            "attempts_by_sid": {r["sid"]: r["attempts"] for r in active},
            "max_tries_values": sorted({r["max_tries"] for r in rows}),
            "max_tries_unit": "render_confirmation_attempts_per_clip",
            "prefilter_rejected": sum(r["prefilter_rejected"] for r in rows),
            "blender_calls_distribution": _distribution([r["blender_calls"] for r in active]),
            "blender_calls_by_sid": {r["sid"]: {"direct_calls": r["blender_calls"], "by_phase": r["blender_calls_by_phase"], "encoding_jobs": r["encoding_jobs"]} for r in active},
            "clip_wall_seconds_distribution": _distribution([r["wall_seconds"] for r in active]),
            "clip_wall_seconds_by_sid": {r["sid"]: r["wall_seconds"] for r in active},
            "batch_seconds_distribution": _distribution([r["batch_visibility"].get("seconds") for r in active]),
            "batch_fallback_counts": dict(Counter(r["batch_visibility"].get("fallback_reason") for r in active if r["batch_visibility"].get("fallback_reason"))),
            "batch_confirmation_disagreements": {r["sid"]: r["batch_confirmation_disagreements"] for r in active if r["batch_confirmation_disagreements"]},
            'color_stats':color_totals,
            'color_preflight_comparison':{'measured':len(preflights),'paired_with_formal':len(compared),
                'absolute_delta_difference':_distribution([abs(p['formal_delta_difference']) for p in compared]),
                'verdict_disagreements':sum(p.get('formal_verdict_agrees') is False for p in compared),
                'scope':'formal comparison only exists after preflight passes; rejects remain in candidate receipts'},
            'smoke_color_risk_coverage':{'rows':[{ 'sid':r['sid'],'role':r['smoke_role'],
                'color_stats':r['color_stats'],'status':r['status']} for r in risky],
                'preflight_path_exercised':any(r['color_stats'].get('preflight_checked',0)>0 for r in active)},
            'color_exhausted_sids':[r['sid'] for r in active if r['color_stats'].get('color_exhausted')],
            'point_cache_cleanup':{'removed_bytes':sum(r['point_cache_cleanup'].get('removed_bytes',0) for r in active),
                                   'remaining_point_bytes':sum(r['point_cache_cleanup'].get('remaining_point_bytes',0) for r in active),
                                   'maximum_clip_point_bytes':max((r['point_cache_cleanup'].get('point_cache_bytes_before',0) for r in active),default=0)},
            'steady_state_throughput':steady,
            'throughput_goal':{'full_frames':784188,'full_gpus':21,'target_hours':5.5,
                               'required_frames_per_second_per_gpu':784188/(21*5.5*3600),
                               'required_frames_per_hour_per_gpu':784188/(21*5.5),
                               'steady_meets_target':steady.get('frames_per_second_per_gpu',0)>=784188/(21*5.5*3600) if steady['measured'] else None,
                               'scope':'throughput extrapolation; excludes download/sync and ignores sample mechanism/length imbalance'},
            "expected_missing_sids": [r["sid"] for r in expected_missing],
            "accepted_frames": frames, "missing_sids": [r["sid"] for r in active if r["status"] == "missing_product"],
            "unexpected_sids": unexpected, "duplicate_products": duplicate_products,
            "duplicate_receipt_sids": {sid: len(rr) for sid, rr in receipt_map.items() if len(rr) > 1},
            "failed_gate_counts": dict(gate_failed), "unverified_gate_counts": dict(gate_unknown),
            "pure_frame_seconds": _distribution(timings), "end_to_end": {"elapsed_s": elapsed_s, "entry_elapsed_s": elapsed_s,
                "accepted_frames_per_second": frames / elapsed_s, "gpu_count_from_driver": gpu_count,
                "accepted_frames_per_second_per_gpu": frames / elapsed_s / gpu_count if gpu_count else None,
                "driver_elapsed_s": driver_seconds if summaries else None, "driver_new_frames": driver_frames if summaries else None,
                "driver_frames_per_second": driver_frames / driver_seconds if driver_seconds > 0 else None,
                "driver_frames_per_second_per_gpu": driver_frames / driver_seconds / gpu_count if driver_seconds > 0 and gpu_count else None,
                "entry_other_s": max(0., elapsed_s - driver_total_seconds) if summaries else None,
                "entry_other_scope": "entry wall minus driver total wall; includes bootstrap/reference/other entry steps, not separately instrumented bootstrap",
                "scope": "caller wall interval; may include setup/reference/download; see individual frozen driver summaries",
                "driver_runs": summaries},
            "attempts_total": attempts_total, "reject_stage_counts": dict(reject_stages), "reject_reason_counts": dict(reject_reasons),
            "candidate_process_errors": process_errors, "legacy_color_reference": ref,
            "color_policy": color_policy,
            "accepted_video_brightness": _distribution([r["color"]["video0_pc_mean_rgb"] for r in accepted]),
            "accepted_abs_video_png_delta": _distribution([abs(r["color"]["delta"]) for r in accepted]),
            "v2_abs_delta_distribution": _distribution([abs(r["color"]["delta"]) for r in accepted]),
            "v2_all_measured_attempt_abs_delta_distribution": _distribution(attempted_color_deltas),
            "report_seconds": time.monotonic() - started, "acceptance_file": str(out / "acceptance.jsonl"),
            "limitations": ["color means are the existing driver PC-decode audit, not a fresh helper decode",
                            "no-mirror gate checks declared flags/camera orientation; encoded-pixel flip is not independently measured",
                            "visibility covers every frame with renderer surface-sample rays, not every mesh pixel",
                            "original duration is checked against frozen plan; this helper does not reopen source rollout"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--render-root", type=Path, required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--channel", required=True)
    p.add_argument("--mode", required=True)
    p.add_argument("--elapsed-s", type=float, required=True)
    p.add_argument("--blender", type=Path, help="Blender executable for movieclip probing when ffprobe is not available (no rendering)")
    p.add_argument("--color-policy-file", type=Path, help="same frozen colour threshold as the render driver")
    p.add_argument("--color-policy-sha256")
    a = p.parse_args()
    policy = None
    if a.color_policy_file:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from chainreaction.offcenter.color_policy import load_policy
        policy = load_policy(a.color_policy_file, a.color_policy_sha256)
    result = summarize(a.out, a.render_root, a.plan, a.reference, a.channel, a.mode, a.elapsed_s,
                       a.blender, color_policy=policy)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
