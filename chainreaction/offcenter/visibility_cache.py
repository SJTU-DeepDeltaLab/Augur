"""Pure-computation criteria of the per-point visibility cache: re-counts the window classification of the Blender
visibility check with the three states visible / occluded / self_backface. Static props are not in the cache; uncertain
cases fall back to Blender and never cause a fast rejection.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

SCHEMA = "chainreaction.offcenter.visibility-point-cache.v1"
CAMERA_FIELDS = ("candidate_id", "azimuth_deg", "elevation_deg", "lens_mm", "target_fill")


def _digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def group_key(candidate):
    """Camera / fill group key; float.hex keeps exact values (no merging of nearby distances)."""
    values = []
    for name in CAMERA_FIELDS:
        value = candidate[name]
        if name == "candidate_id":
            if isinstance(value, bool) or int(value) != value:
                raise ValueError("candidate_id must be an integer")
            values.append(str(int(value)))
        else:
            value = float(value)
            if not math.isfinite(value):
                raise ValueError("camera group parameters must be finite")
            values.append(value.hex())
    return "|".join(values)


def load_cache_group(path, expected=None):
    """Load one group read-only; NPZ without pickle; file SHA, shapes and states are checked."""
    path = Path(path).resolve()
    meta = json.loads(path.read_text())
    if meta.get("schema") != SCHEMA or meta.get("props_excluded") is not True or meta.get("window_clipping_applied") is not False:
        raise ValueError("visibility cache schema / no-prop / no-crop identity does not match")
    npz = path.parent / meta["npz_file"]
    if npz.resolve().parent != path.parent or _digest(npz) != meta["npz_sha256"]:
        raise ValueError("visibility array path or SHA does not match")
    with np.load(npz, allow_pickle=False) as source:
        arrays = {key: np.array(source[key], copy=True) for key in source.files}
    n = len(arrays["state"])
    if arrays["uv"].shape != (n, 2) or arrays["depth"].shape != (n,) or arrays["sample_group"].shape != (n,):
        raise ValueError("wrong visibility cache array shape")
    if not np.isfinite(arrays["uv"]).all() or not np.isfinite(arrays["depth"]).all() or not np.isin(arrays["state"], [0, 1, 2]).all():
        raise ValueError("visibility cache contains invalid values / states")
    groups = meta["groups"]
    gids = arrays["sample_group"]
    if not np.issubdtype(gids.dtype, np.integer) or (n and (gids.min() < 0 or gids.max() >= len(groups))):
        raise ValueError("wrong frame/object index in the visibility cache")
    if "uncertain" in arrays and arrays["uncertain"].shape != (n,):
        raise ValueError("wrong shape of the uncertainty array")
    if expected:
        for key, value in expected.items():
            if meta.get(key) != value:
                raise ValueError("visibility cache identity does not match: " + key)
    floor = float(meta["floor_clip"])
    shift = np.asarray(meta["shift_uv_per_unit"], dtype=np.float64)
    if not math.isfinite(floor) or not 0 <= floor <= 1 or shift.shape != (2, 2) or not np.isfinite(shift).all():
        raise ValueError("invalid floor or shift transform in the visibility cache")
    return {**meta, "_arrays": arrays, "_path": str(path)}


def score_group(cache, shift_x, shift_y, *, epsilon=1e-6):
    """Counts exactly like the Blender check; `uncertain` is only a fallback flag, never an extra failure criterion."""
    if isinstance(cache, (str, Path)):
        cache = load_cache_group(cache)
    sx, sy, eps = float(shift_x), float(shift_y), float(epsilon)
    if not all(math.isfinite(x) for x in (sx, sy, eps)) or eps < 0:
        raise ValueError("shift/epsilon must be finite and epsilon non-negative")
    arrays = cache["_arrays"]
    uv = arrays["uv"] + np.asarray(cache["shift_uv_per_unit"], dtype=np.float64) @ np.asarray([sx, sy])
    depth, states, gids = arrays["depth"], arrays["state"], arrays["sample_group"]
    inside = (uv[:, 0] >= 0) & (uv[:, 0] <= 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= 1) & (depth > 0)
    outside = ~inside
    visible = inside & (states == 0)
    occluded = inside & (states == 1)
    backface = inside & (states == 2)
    border = ((np.abs(uv[:, 0]) <= eps) | (np.abs(uv[:, 0] - 1) <= eps)
              | (np.abs(uv[:, 1]) <= eps) | (np.abs(uv[:, 1] - 1) <= eps)
              | (np.abs(depth) <= eps))
    geom_uncertain = np.asarray(arrays.get("uncertain", np.zeros(len(states), dtype=np.uint8)), dtype=bool)
    uncertain = bool(border.any() or geom_uncertain.any() or cache.get("geometry_uncertain", False))
    count = len(cache["groups"])
    def counts(mask):
        return np.bincount(gids[mask], minlength=count).astype(np.int64)
    nv, no, nout, nb = counts(visible), counts(occluded), counts(outside), counts(backface)
    totals = no + nout
    denom = nv + no + nout
    ratios = totals / np.maximum(1, denom)
    full_nv, full_no, full_nb = counts(states == 0), counts(states == 1), counts(states == 2)
    geometry_ratio = full_no / np.maximum(1, full_nv + full_no)
    w_abs = {name: 0.0 for name in cache["object_names"]}
    w_at = {name: -1 for name in cache["object_names"]}
    rows = []
    for i, group in enumerate(cache["groups"]):
        name, frame = group["object"], int(group["frame"])
        value = float(ratios[i])
        if value > w_abs[name]:
            w_abs[name], w_at[name] = value, frame
        rows.append({"object": name, "frame": frame, "visible": int(nv[i]),
                     "physical_occluded_inside": int(no[i]), "out_of_frame": int(nout[i]),
                     "backface_inside_excluded": int(nb[i]), "denominator": int(denom[i]),
                     "union_occ": value, "geometry_no_window_occ": float(geometry_ratio[i]),
                     "geometry_visible": int(full_nv[i]), "geometry_occluded": int(full_no[i]),
                     "geometry_backface_excluded": int(full_nb[i])})
    maximum = max(w_abs.values(), default=0.)
    excess = max(0., maximum - float(cache["floor_clip"]))
    occ, ex = round(maximum, 3), round(excess, 3)
    return {"occ_max": occ, "excess_max": ex, "raw_occ_max": maximum, "raw_excess_max": excess,
            "floor_clip": float(cache["floor_clip"]), "passed": not (ex > .2 or occ > .6),
            "uncertain": uncertain, "fast_reject_safe": bool(not uncertain and (ex > .2 or occ > .6)),
            "uncertain_boundary_points": int(border.sum()), "uncertain_geometry_points": int(geom_uncertain.sum()),
            "epsilon": eps, "max_occ": {k: round(v, 3) for k, v in w_abs.items()}, "at_frame": w_at,
            "frame_objects": rows, "frames_checked": len(cache["frames"]),
            "shift": [sx, sy], "props_excluded": True, "metric": "same original V/O/B and window-union denominator"}


def load_batch(path):
    """The batch index only gives group paths; NPZ files are loaded on demand."""
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    result = {}
    for row in data["groups"]:
        group_id = str(row["group_id"])
        rel = row.get("cache_json") or row.get("file") or row.get("json")
        if not rel or group_id in result:
            raise ValueError("batch visibility index has missing files or duplicate groups")
        resolved = (path.parent / rel).resolve()
        if not resolved.is_relative_to(path.parent):
            raise ValueError("batch visibility index out of range")
        result[group_id] = resolved
    return data, result
