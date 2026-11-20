"""Colour policy of the off-center renderer: a frozen threshold on |mean RGB of the decoded first video frame - mean RGB
of the first-frame PNG|, threshold = max(3, P95) over one existing new-view clip per mechanism (decoded at full PC
range, as in chainreaction/offcenter/color_audit.py). Existing clips are a reference only; failed measurements are
recorded, never replaced. Reading and validating a policy needs only the standard library.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

SCHEMA = "chainreaction.offcenter.color-policy.v1"
SCHEMA_STRATIFIED = "chainreaction.offcenter.color-policy.v2"
STRATIFIED_SELECTION = "mechanism_sid_min_all_legacy_mv"
FORMULA = "max(3, P95(abs(video0_pc_mean_rgb-png_mean_rgb)))"
SELECTION = "sid_ascending_first_n_legacy_mv"
DECODE = "read_mp4: scale=in_color_matrix=bt601:in_range=pc:out_range=pc"


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _quantile(values, probability):
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * probability
    left, right = math.floor(position), math.ceil(position)
    return ordered[left] + (ordered[right] - ordered[left]) * (position - left)


def _sequential_sum(values):
    # left-to-right float sum, as Python <= 3.11 sum() computed it (3.12+ uses compensated summation, which changes
    # the last bits of the stored mean and would make the frozen policy fail its own consistency check)
    total = 0.0
    for x in values:
        total += x
    return total


def color_statistics(values, include_p99=False):
    """Same as numpy's default linear quantiles; an empty reference gives None instead of a threshold."""
    values = list(values)
    if any(not _finite(x) for x in values):
        raise ValueError("non-finite values in the colour distribution")
    result = {"n": len(values), "min": min(values) if values else None,
            "mean": _sequential_sum(values) / len(values) if values else None,
            "p50": _quantile(values, .50), "p90": _quantile(values, .90),
            "p95": _quantile(values, .95), "max": max(values) if values else None}
    if include_p99:
        result["p99"] = _quantile(values, .99)
    return result


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _fingerprint(inputs):
    return hashlib.sha256(_canonical(inputs)).hexdigest()


def _validate(policy):
    required = {"schema", "threshold", "formula", "quantile_method", "decode", "reference_n",
                "reference_sids", "reference_abs_deltas", "reference_inputs", "reference_fingerprint",
                "reference_abs_delta_distribution", "selection"}
    stratified = isinstance(policy, dict) and policy.get("schema") == SCHEMA_STRATIFIED
    if stratified:
        required |= {"reference_mechanisms", "reference_metadata_sha256"}
    if not isinstance(policy, dict) or set(policy) != required:
        raise ValueError("colour policy has missing or unknown fields")
    if policy["schema"] not in (SCHEMA, SCHEMA_STRATIFIED) or policy["formula"] != FORMULA or policy["quantile_method"] != "linear" or policy["decode"] != DECODE:
        raise ValueError("colour policy formula / decoding does not match")
    n = policy["reference_n"]
    if not isinstance(n, int) or isinstance(n, bool) or n < 30:
        raise ValueError("a frozen colour policy needs at least 30 independent existing new-view clips")
    sids, deltas, inputs = policy["reference_sids"], policy["reference_abs_deltas"], policy["reference_inputs"]
    if not all(isinstance(value, list) and len(value) == n for value in (sids, deltas, inputs)):
        raise ValueError("inconsistent number of samples in the colour policy")
    if any(not isinstance(sid, str) or "__v" not in sid for sid in sids) or len(set(sids)) != n or sids != sorted(sids):
        raise ValueError("colour policy sids must be unique, sorted existing new views")
    if any(not _finite(x) or x < 0 for x in deltas):
        raise ValueError("colour policy absolute differences must be non-negative and finite")
    for sid, item in zip(sids, inputs):
        if not isinstance(item, dict) or set(item) != {"sid", "png_sha256", "mp4_sha256"} or item["sid"] != sid:
            raise ValueError("colour policy file fingerprints do not match the sids")
        if any(not isinstance(item[key], str) or not re.fullmatch(r"[0-9a-f]{64}", item[key]) for key in ("png_sha256", "mp4_sha256")):
            raise ValueError("invalid SHA256 in the colour policy")
    if policy["reference_fingerprint"] != _fingerprint(inputs):
        raise ValueError("colour policy input fingerprint is wrong")
    selection = policy["selection"]
    selection_keys = {"method", "requested", "legacy_filter"}
    if stratified:
        selection_keys |= {"mechanism_ids", "per_mechanism", "coverage"}
    if (not isinstance(selection, dict) or set(selection) != selection_keys
            or selection["method"] != (STRATIFIED_SELECTION if stratified else SELECTION)
            or selection["legacy_filter"] != "__v in sid and not v2"
            or not isinstance(selection["requested"], int) or isinstance(selection["requested"], bool)
            or selection["requested"] < n):
        raise ValueError("colour policy selection rule does not match")
    if stratified:
        mids = policy["reference_mechanisms"]
        if (not isinstance(mids, list) or len(mids) != n or len(set(mids)) != n
                or any(not isinstance(mid, str) or not mid for mid in mids)
                or selection["mechanism_ids"] != sorted(mids) or selection["requested"] != n
                or selection["per_mechanism"] != 1 or selection["coverage"] != "all_available_mechanisms"
                or not isinstance(policy["reference_metadata_sha256"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", policy["reference_metadata_sha256"])):
            raise ValueError("a stratified policy must cover every mechanism with exactly one clip")
    distribution = color_statistics(deltas, include_p99=stratified)
    if policy["reference_abs_delta_distribution"] != distribution:
        raise ValueError("colour policy statistics do not match the raw differences")
    if not _finite(policy["threshold"]) or policy["threshold"] != max(3., distribution["p95"]):
        raise ValueError("the colour threshold must equal max(3, P95 of the existing absolute differences) exactly")
    return policy


def load_policy(path, expected_sha256=None):
    """Read and validate a policy and return it with policy_sha256; production runs can pin the file SHA."""
    path = Path(path)
    actual = _sha(path)
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError("frozen colour policy SHA256 does not match")
    policy = _validate(json.loads(path.read_text()))
    return {**policy, "policy_sha256": actual}


def make_policy(rows, requested, selection="legacy", metadata_sha256=None):
    """For the measurement entry only: rows must cover the fixed selection; failures are never replaced."""
    if len(rows) < 30 or any(row.get("error") or not _finite(row.get("video0_minus_png_mean_rgb")) for row in rows):
        raise ValueError("fewer than 30 selected clips or unmeasured samples: no colour threshold can be built")
    inputs = [{key: row[key] for key in ("sid", "png_sha256", "mp4_sha256")} for row in rows]
    deltas = [abs(row["video0_minus_png_mean_rgb"]) for row in rows]
    stratified = selection == "mechanism"
    if selection not in ("legacy", "mechanism"):
        raise ValueError("unknown colour reference selection")
    distribution = color_statistics(deltas, include_p99=stratified)
    policy = {"schema": SCHEMA_STRATIFIED if stratified else SCHEMA, "threshold": max(3., distribution["p95"]), "formula": FORMULA,
              "quantile_method": "linear", "decode": DECODE, "reference_n": len(rows),
              "reference_sids": [row["sid"] for row in rows], "reference_abs_deltas": deltas,
              "reference_inputs": inputs, "reference_fingerprint": _fingerprint(inputs),
              "reference_abs_delta_distribution": distribution,
              "selection": {"method": SELECTION, "requested": requested, "legacy_filter": "__v in sid and not v2"}}
    if stratified:
        mids = [row["mechanism"] for row in rows]
        policy.update(reference_mechanisms=mids, reference_metadata_sha256=metadata_sha256)
        policy["selection"] = {"method": STRATIFIED_SELECTION, "requested": len(rows),
                               "legacy_filter": "__v in sid and not v2", "mechanism_ids": sorted(mids),
                               "per_mechanism": 1, "coverage": "all_available_mechanisms"}
    return _validate(policy)


def require_stratified_policy(policy):
    """Production shards must use the per-mechanism stratified policy."""
    raw = {key: value for key, value in policy.items() if key != "policy_sha256"}
    _validate(raw)
    if raw["schema"] != SCHEMA_STRATIFIED or raw["selection"]["method"] != STRATIFIED_SELECTION:
        raise ValueError("production off-center rendering requires the per-mechanism stratified policy")
    return policy


def mechanism_id(row):
    """The metadata mechanism can be the long name (e.g. L101_...); mapped to the pool's short id."""
    values = [row.get("mid"), (row.get("mv") or {}).get("mid"), row.get("mechanism")]
    values = [value for value in values if isinstance(value, str) and value]
    if not values:
        raise ValueError("existing multiview metadata lacks the mechanism field: " + str(row.get("sid")))
    normalized = []
    for value in values:
        match = re.match(r"^([A-Za-z]+[0-9]{3})(?:_|$)", value)
        normalized.append(match.group(1) if match else value)
    if len(set(normalized)) != 1:
        raise ValueError("conflicting mechanism fields in the metadata: " + str(row.get("sid")))
    return normalized[0]


def select_reference_rows(source, limit=30, selection="mechanism"):
    legacy = sorted((row for row in source if "__v" in row["sid"] and not row.get("v2")), key=lambda row: row["sid"])
    if len({row["sid"] for row in legacy}) != len(legacy):
        raise ValueError("duplicate sids in the existing multiview set")
    if selection == "legacy":
        return legacy[:limit]
    if selection != "mechanism":
        raise ValueError("unknown colour reference selection")
    first = {}
    for row in legacy:
        first.setdefault(mechanism_id(row), row)
    return sorted(first.values(), key=lambda row: row["sid"])


def _correlation(xs, ys):
    if len(xs) < 2:
        return None
    xm, ym = sum(xs)/len(xs), sum(ys)/len(ys)
    xx, yy = sum((x-xm)**2 for x in xs), sum((y-ym)**2 for y in ys)
    return sum((x-xm)*(y-ym) for x,y in zip(xs,ys))/math.sqrt(xx*yy) if xx and yy else None


def stratified_diagnostics(rows):
    """Describes the distribution only; no samples are removed and the threshold is not adjusted."""
    valid = [row for row in rows if not row.get("error")]
    def group(field):
        grouped = {}
        for row in valid:
            grouped.setdefault(str(row.get(field, "unknown")), []).append(row)
        return {key: {"n": len(values),
                      "abs_delta": color_statistics([abs(r["video0_minus_png_mean_rgb"]) for r in values], True),
                      "video_brightness": color_statistics([r["video0_pc_mean_rgb"] for r in values], True)}
                for key, values in sorted(grouped.items())}
    brightness = [r["video0_pc_mean_rgb"] for r in valid]
    signed = [r["video0_minus_png_mean_rgb"] for r in valid]
    return {"by_mechanism_family": group("mechanism_family"), "by_mechanism": group("mechanism"),
            "by_camera_candidate": group("camera_candidate"), "by_view_index": group("view_index"),
            "brightness_relationship": {"n": len(valid), "pearson_signed_delta_vs_video_brightness": _correlation(brightness, signed),
                                        "pearson_abs_delta_vs_video_brightness": _correlation(brightness, list(map(abs,signed))),
                                        "causal_claim": False}}


def measure_reference(runtime_root, data, limit=30, selection="mechanism"):
    report = {"mode": "legacy_reference", "nongating": True, "selection": STRATIFIED_SELECTION if selection=="mechanism" else SELECTION,
              "requested": limit, "selected_n": 0, "N": 0, "rows": [], "errors": []}
    try:
        source = [json.loads(line) for line in (data / "metadata.jsonl").read_text().splitlines() if line.strip()]
        selected = select_reference_rows(source, limit, selection)
        report["metadata_sha256"] = _sha(data / "metadata.jsonl")
        report["mechanisms_available"] = sorted({mechanism_id(row) for row in selected}) if selection=="mechanism" else None
        report["requested"] = len(selected) if selection=="mechanism" else limit
        report["selected_n"] = len(selected)
        report["selected_sids"] = [row["sid"] for row in selected]
        sys.path.insert(0, str(runtime_root.resolve()))
        from chainreaction.offcenter.color_audit import audit_frame0
        from chainreaction.offcenter.video_io import ffmpeg_exe
        decoder = ffmpeg_exe()
        for selected_row in selected:
            row = {"sid": selected_row["sid"]}
            if selection == "mechanism":
                row.update(mechanism=mechanism_id(selected_row),
                           mechanism_family=str(selected_row.get("group") or re.match(r"^[A-Za-z]+", mechanism_id(selected_row)).group()),
                           camera_candidate=(selected_row.get("mv") or {}).get("cand", "unknown"),
                           view_index=(selected_row.get("mv") or {}).get("k", "unknown"),
                           camera_param=(selected_row.get("mv") or {}).get("camera_param", {}))
            try:
                png, mp4 = data / selected_row["files"]["first_frame"], data / selected_row["files"]["mp4"]
                row.update(png=str(png.resolve()), mp4=str(mp4.resolve()), png_sha256=_sha(png), mp4_sha256=_sha(mp4))
                row.update(audit_frame0(png, mp4, decoder))
                if any(not _finite(row.get(key)) for key in ("png_mean_rgb", "video0_pc_mean_rgb", "video0_minus_png_mean_rgb")):
                    raise ValueError("colour reading is not finite")
            except Exception as exc:
                for key, value in list(row.items()):
                    if isinstance(value, (int, float)) and not isinstance(value, bool) and not math.isfinite(value):
                        row[key] = None
                row["error"] = type(exc).__name__ + ": " + str(exc)
                report["errors"].append({"sid": row["sid"], "error": row["error"]})
            report["rows"].append(row)
    except Exception as exc:
        report["errors"].append({"error": type(exc).__name__ + ": " + str(exc)})
    valid = [row for row in report["rows"] if not row.get("error")]
    signed = [row["video0_minus_png_mean_rgb"] for row in valid]
    report.update(N=len(valid), delta_pass=sum(abs(value) <= 3 for value in signed),
                  brightness_pass=sum(row["video_mean_in_55_115"] for row in valid),
                  abs_delta_distribution=color_statistics([abs(value) for value in signed], True),
                  signed_delta_distribution=color_statistics(signed, True),
                  video_brightness_distribution=color_statistics([row["video0_pc_mean_rgb"] for row in valid], True),
                  max_abs_mean_delta=max(map(abs, signed)) if signed else None,
                  delta_pass_rule="abs(delta)<=3, diagnostic only; never affects exit code",
                  decode=DECODE)
    if selection == "mechanism":
        report["stratified_diagnostics"] = stratified_diagnostics(report["rows"])
    policy = None
    try:
        if report["errors"] or report["selected_n"] != len(report["rows"]):
            raise ValueError("the fixed colour reference was not fully measured")
        policy = make_policy(report["rows"], report["requested"], selection, report.get("metadata_sha256"))
        report["reference_fingerprint"] = policy["reference_fingerprint"]
        report["suggested_threshold"] = policy["threshold"]
    except Exception as exc:
        report["policy_error"] = type(exc).__name__ + ": " + str(exc)
    return report, policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=30, help="legacy mode only; mechanism mode takes all mechanisms")
    parser.add_argument("--selection", choices=("mechanism", "legacy"), default="mechanism")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--policy-out", required=True, type=Path)
    args = parser.parse_args()
    if args.selection == "legacy" and args.limit < 30:
        parser.error("--limit must be >= 30 (a few clips can only be inspected, not used for a production threshold)")
    if args.out == args.policy_out or any(path.exists() or path.is_symlink() for path in (args.out, args.policy_out)):
        parser.error("reference and policy outputs must be two new files")
    report, policy = measure_reference(args.runtime_root, args.data, args.limit, args.selection)
    if policy is not None:
        with args.policy_out.open("xb") as stream:
            stream.write(_canonical(policy) + b"\n")
        report["policy_sha256"] = _sha(args.policy_out)
        report["policy_file"] = str(args.policy_out.resolve())
    with args.out.open("x") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print("legacy colour reference recorded (not used as a gate): " + json.dumps({key: report.get(key) for key in
          ("N", "selected_n", "delta_pass", "abs_delta_distribution", "suggested_threshold", "policy_error")}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
