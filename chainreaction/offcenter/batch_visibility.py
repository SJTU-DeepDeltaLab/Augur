"""Batch visibility pre-screening (one Blender process per item). The batch is only an accelerator: accepted views are
still confirmed by the full single-candidate Blender check, full rendering and the colour gate. The frozen candidate
order is unchanged; when the batch rejects everything or is unavailable, the driver falls back to one-by-one checks.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import time

from chainreaction.offcenter.visibility_cache import group_key, load_batch, load_cache_group, score_group


def _put(path, document):
    with Path(path).open("x") as stream:
        json.dump(document, stream, ensure_ascii=False, allow_nan=False, indent=2)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_visibility(candidates, *, original, item, make_spec, blender, runtime,
                       data, work_dir, env, gpu, vis_step=6, timeout=1800,
                       samples=128, scale=.5, blender_threads=1):
    """Returns the filtered iterator and a summary for the receipt; arrays are loaded one camera group at a time."""
    started = time.monotonic()
    candidates = list(candidates)
    summary = {"schema": "chainreaction.offcenter.batch-prefilter.v1", "enabled": True,
               "status": "preparing", "candidate_count": len(candidates),
               "confirmation_candidates": len(candidates), "prefilter_rejected": 0,
               "predicted_rejected": 0, "uncertain_candidates": 0,
               "blender_calls": 0, "fallback_reason": None,
               "confirmation_required": True, "quality_thresholds": {"excess": .2, "absolute": .6},
               "max_tries_applies_to": "downstream_confirmation_attempts_only",
               "sampling_scope": "one scene per clip; original independent confirmation resamples",
               "historical_per_attempt_equivalence_required": False}
    if not candidates:
        summary.update(status="empty_frozen_sequence", seconds=time.monotonic()-started)
        return iter(candidates), summary
    work_dir, runtime, data = Path(work_dir).resolve(), Path(runtime).resolve(), Path(data).resolve()
    root = work_dir / "_visibility_batch"
    root.mkdir(exist_ok=False)
    summary["work"] = str(root)
    summary["summary_file"] = str(root / "summary.json")
    exporter = Path(__file__).resolve().with_name("render_visibility_cache.py")
    try:
        groups, keys, indices, spec = [], {}, {}, None
        for index, candidate in enumerate(candidates):
            key = group_key(candidate)
            if key not in keys:
                gid = f"g{len(groups):04d}_c{int(candidate['candidate_id'])}"
                keys[key] = gid
                candidate_spec = make_spec(original, item, candidate)
                camera = copy.deepcopy(candidate_spec["camera"])
                camera["shift_x"] = camera["shift_y"] = 0.
                if spec is None:
                    spec = candidate_spec
                    spec["camera"] = copy.deepcopy(camera)
                groups.append({"group_id": gid, "camera": camera})
                indices[gid] = []
            indices[keys[key]].append(index)
        summary["groups"] = len(groups)
        request_path, spec_path = root / "groups.json", root / "spec.json"
        _put(request_path, {"groups": groups})
        _put(spec_path, spec)
        summary["exporter_sha256"] = _sha(exporter)
        floor = work_dir / "_floor.json"
        if not isinstance(blender_threads,int) or isinstance(blender_threads,bool) or blender_threads<1:
            raise ValueError('blender_threads must be a positive integer')
        command = [str(blender), "--background", "--threads", str(blender_threads), "--python-exit-code", "1", "--python", str(exporter), "--",
                   "--spec", str(spec_path), "--rollout", str(data / "rollouts" / (item["orig"] + ".npz")),
                   "--out", str(root / "cache"), "--engine", "CYCLES", "--samples", str(samples),
                   "--scale", str(scale), "--persistent", "1", "--max_frames", str(item["frames"]),
                   "--vis_check", "1", "--vis_step", str(vis_step), "--vis_only", "1",
                   "--vis_max_occ", "0.2", "--vis_abs_occ", "0.6", "--vis_floor", str(floor),
                   "--visibility_cache_only", "1", "--visibility_cache_groups", str(request_path)]
        benv = dict(env)
        benv.update(CHAINREACTION_ROOT=str(runtime), CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
        export_started = time.monotonic()
        with (root / "batch.log").open("x") as log:
            process = subprocess.Popen(command, cwd=runtime, env=benv, stdout=log, stderr=subprocess.STDOUT)
            summary["blender_calls"] = 1
            _put(root / "process.json", {"pid": process.pid, "command": command, "confirmation_gpu": str(gpu)})
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise RuntimeError("batch CPU visibility timed out; the started process was stopped")
        summary.update(export_wall_seconds=time.monotonic()-export_started, exporter_exit_code=process.returncode)
        if process.returncode:
            raise RuntimeError(f"batch export exit code {process.returncode}; log kept, falling back to one-by-one checks")
        batch_path = root / "cache" / (item["sid"] + "__visibility_batch.json")
        batch, paths = load_batch(batch_path)
        if (batch.get("schema") != "chainreaction.offcenter.visibility-batch.v1" or batch.get("scene_id") != item["sid"]
                or batch.get("scene_builds") != 1 or batch.get("props_excluded") is not True
                or set(paths) != set(indices) or batch.get("request_sha256") != _sha(request_path)
                or batch.get("spec_sha256") != _sha(spec_path)):
            raise ValueError("batch index identity / group set / request SHA check failed")
        summary.update(batch_file=str(batch_path), batch_sha256=_sha(batch_path),
                       floor_clip=batch["floor_clip"], frames_checked=batch["frames_checked"],
                       scene_builds=batch["scene_builds"],
                       exporter_seconds_floor=batch.get("seconds_floor"),
                       exporter_seconds_visibility=batch.get("seconds_visibility_total"))
        selected = [False] * len(candidates)
        predictions = [None] * len(candidates)
        score_started = time.monotonic()
        for group in groups:
            gid = group["group_id"]
            cache = load_cache_group(paths[gid], expected={"scene_id": item["sid"], "group_id": gid,
                                                          "floor_clip": batch["floor_clip"],
                                                          "spec_sha256": batch["spec_sha256"],
                                                          "rollout_sha256": batch["rollout_sha256"],
                                                          "renderer_sha256": summary["exporter_sha256"]})
            for index in indices[gid]:
                candidate = candidates[index]
                score = score_group(cache, candidate["shift_x"], candidate["shift_y"])
                selected[index] = bool(score["passed"] or score["uncertain"])
                predictions[index] = {"index": index, "attempt_id": candidate.get("attempt_id"), "group_id": gid,
                                      "passed": score["passed"], "uncertain": score["uncertain"],
                                      "confirm": selected[index], "occ_max": score["occ_max"],
                                      "excess_max": score["excess_max"], "raw_occ_max": score["raw_occ_max"],
                                      "raw_excess_max": score["raw_excess_max"],
                                      "floor_clip": score["floor_clip"]}
            del cache
        summary.update(score_seconds=time.monotonic()-score_started,
                       predicted_pass=sum(bool(p["passed"]) for p in predictions),
                       uncertain_candidates=sum(bool(p["uncertain"]) for p in predictions),
                       predicted_rejected=sum(not chosen for chosen in selected),
                       predicted_pass_attempt_ids=[p["attempt_id"] for p in predictions if p["passed"]],
                       uncertain_attempt_ids=[p["attempt_id"] for p in predictions if p["uncertain"]])
        prediction_path = root / "predictions.jsonl"
        with prediction_path.open("x") as stream:
            for prediction in predictions:
                stream.write(json.dumps(prediction, ensure_ascii=False, allow_nan=False)+"\n")
        summary.update(predictions_file=str(prediction_path), predictions_sha256=_sha(prediction_path))
        filtered = [candidate for candidate, keep in zip(candidates, selected) if keep]
        if filtered and summary['predicted_pass']:
            summary.update(status="batch_filtered", confirmation_candidates=len(filtered),
                           prefilter_rejected=len(candidates)-len(filtered))
        else:
            filtered = candidates
            summary.update(status="fallback_original", fallback_reason="batch_rejected_all" if not summary['uncertain_candidates'] else "batch_no_definite_pass",
                           confirmation_candidates=len(candidates), prefilter_rejected=0)
    except Exception as exc:
        summary.update(status="fallback_original", fallback_reason="batch_unavailable",
                       accelerator_error=f"{type(exc).__name__}: {exc}"[:800],
                       confirmation_candidates=len(candidates), prefilter_rejected=0)
        filtered = candidates
    summary["seconds"] = time.monotonic()-started
    _put(root / "summary.json", summary)
    return iter(filtered), summary
