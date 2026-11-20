#!/usr/bin/env bash
# Off-center views (640x360, static props, indoor HDRIs, first-frame depth): plan (seed 20261105) -> size revision ->
# per-row candidate audit -> final framing policy B -> contract checks -> rendering with the frozen colour threshold
# and HDRI calibration. Planning uses the planned first multiview candidate of each scene as "already used" (as in
# production); rendering reads the multiview metadata ($OUT/mv_root, 45_assemble_multiview.sh) for the same purpose.
set -euo pipefail
source "$(dirname "$0")/common.sh"
P="$OUT/plans"; mkdir -p "$P" "$OUT/offcenter_planning"
python -m chainreaction.offcenter.plan --data "$SIDEVIEW" --plan "$P/plan_multiview.json" --extra "$P/plan_multiview_extra.json" \
    --assets "$OFFCENTER_ASSETS/manifest.json" --keepout-dir data/offcenter_keepout --out "$P/offcenter_plan_balanced.json"
python -m chainreaction.offcenter.plan_size_revision --source "$P/offcenter_plan_balanced.json" --out "$P/offcenter_plan_size_revision.json"
python -m chainreaction.offcenter.estimate_policy --source "$P/offcenter_plan_size_revision.json" --data "$SIDEVIEW" \
    --assets "$OFFCENTER_ASSETS/manifest.json" --out "$OUT/offcenter_planning/candidates"
python -m chainreaction.offcenter.plan_final --source "$P/offcenter_plan_size_revision.json" \
    --audit "$OUT/offcenter_planning/candidates/per_row_candidates.jsonl" --data "$SIDEVIEW" --out "$P/offcenter_plan_final.json" \
    --sample-plan "$P/offcenter_plan_sample14.json" --reserve-plan "$P/offcenter_plan_reserve.json" \
    --freeze-record "$P/offcenter_plan_freeze.json"
python -m chainreaction.offcenter.check_plan --plan "$P/offcenter_plan_final.json" --out "$OUT/offcenter_planning/check.json"
python -m chainreaction.render offcenter --plan "$P/offcenter_plan_final.json" --shard "$SHARD" --weights "$WEIGHTS" \
    --color-policy-file chainreaction/frozen/offcenter/color_policy.json --existing-meta "$OUT/mv_root/metadata.jsonl" \
    --data "$SIDEVIEW" --blender "$BLENDER" --legacy-assets "$ASSETS" --assets "$OFFCENTER_ASSETS" \
    --calibration chainreaction/frozen/offcenter/hdri_calibration_video.json --per-gpu 4 --max-tries 200 \
    --visibility-cache on --first-candidate-direct on --color-preflight on --out "$OUT/offcenter/render" --work "$OUT/_work/offcenter"
