#!/usr/bin/env bash
# Multiview (640x360): per-mechanism camera pool (frozen copy shipped), plan (at most 30 configurations per mechanism,
# 1-3 new views each), visibility check of the kept canonical views (Cycles 16 samples, scale 0.5, excess 0.2 /
# absolute 0.6, every 6th frame), extra views for dropped canonical views, rendering.
set -euo pipefail
source "$(dirname "$0")/common.sh"
POOL=chainreaction/frozen/multiview/cam_pool.json
mkdir -p "$OUT/plans"
if [ "${REBUILD_POOL:-0}" = 1 ]; then
    python -m chainreaction.multiview.plan --data "$SIDEVIEW" --cap 30 --out "$OUT/plans/plan_multiview_nopool.json"
    python -m chainreaction.render cam-pool --plan "$OUT/plans/plan_multiview_nopool.json" --data "$SIDEVIEW" \
        --blender "$BLENDER" --work "$OUT/_work/cam_pool" --out "$OUT/plans/cam_pool.json" --n-cands 40 --workers 22
    POOL="$OUT/plans/cam_pool.json"
fi
python -m chainreaction.multiview.plan --data "$SIDEVIEW" --cap 30 --pool "$POOL" --out "$OUT/plans/plan_multiview.json"
python -m chainreaction.render canonical-visibility --data "$SIDEVIEW" --plan "$OUT/plans/plan_multiview.json" \
    --blender "$BLENDER" --work "$OUT/canonical_visibility/clips"
python -m chainreaction.multiview.plan_extra --vis "$OUT/canonical_visibility/orig_vis_result.json" \
    --plan "$OUT/plans/plan_multiview.json" --pool "$POOL" --out "$OUT/plans/plan_multiview_extra.json" \
    --drop-out "$OUT/plans/canonical_drop.json"
for p in plan_multiview plan_multiview_extra; do
    python -m chainreaction.render multiview --plan "$OUT/plans/$p.json" --shard "$SHARD" --weights "$WEIGHTS" \
        --per-gpu 2 --pool "$POOL" --data "$SIDEVIEW" --blender "$BLENDER" --assets "$ASSETS" \
        --out "$OUT/multiview/$p" --work "$OUT/_work/multiview"
done
