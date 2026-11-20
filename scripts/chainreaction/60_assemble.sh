#!/usr/bin/env bash
# Final data root: the off-center views are assembled as a delta on the side-view source root (as in production), the
# multiview root (45_assemble_multiview.sh) and the delta are merged, then splits/split.json and splits/benchmark.txt
# (514 videos) are written.
set -euo pipefail
source "$(dirname "$0")/common.sh"
P="$OUT/plans"
python -m chainreaction.assemble offcenter --orig "$SIDEVIEW" --plan "$P/offcenter_plan_final.json" \
    --render-roots "$OUT/offcenter/render" --assets "$OFFCENTER_ASSETS/manifest.json" \
    --delta-out "$OUT/offcenter_delta" --link hard --allow-missing
python -m chainreaction.assemble merge --roots "$OUT/mv_root" "$OUT/offcenter_delta" --out "$DATA"
python -m chainreaction.assemble finalize --data "$DATA"
python - "$DATA" <<'PY'
import sys
from chainreaction.dataset import ChainReaction
ds = ChainReaction(sys.argv[1])
print(len(ds), {k: len(ds.sids(split=k)) for k in ("train", "val", "test")}, "benchmark", len(ds.sids(benchmark=True)))
PY
