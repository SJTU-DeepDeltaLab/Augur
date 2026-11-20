#!/usr/bin/env bash
# Canonical views that passed the visibility check + the rendered new views -> multiview data root ($OUT/mv_root).
set -euo pipefail
source "$(dirname "$0")/common.sh"
P="$OUT/plans"
python -m chainreaction.assemble multiview --orig "$SIDEVIEW" --plan "$P/plan_multiview.json" "$P/plan_multiview_extra.json" \
    --drop "$P/canonical_drop.json" --render-roots "$OUT/multiview/plan_multiview" "$OUT/multiview/plan_multiview_extra" \
    --orig-vis "$OUT/canonical_visibility/orig_vis_result.json" --out "$OUT/mv_root" --link hard --workers 32
