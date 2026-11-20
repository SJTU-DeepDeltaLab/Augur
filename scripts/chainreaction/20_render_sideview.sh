#!/usr/bin/env bash
# Canonical side view (1280x720, 24 fps): final-round simulation, per-mechanism framing, visual layer, frozen side-view
# renderer (Blender Cycles, 128 samples, scale 1.0), H.264 CRF 16. Run on every machine with its SHARD; WEIGHTS lists all.
set -euo pipefail
source "$(dirname "$0")/common.sh"
mkdir -p "$OUT/plans"
gunzip -c chainreaction/frozen/sideview/scenes.json.gz > "$OUT/plans/sideview_scenes.json"
python -m chainreaction.render sideview --plan "$OUT/plans/sideview_scenes.json" --weights "$WEIGHTS" --shard "$SHARD" \
    --blender "$BLENDER" --assets "$ASSETS" --seconds 7.0 --samples 128 --per-gpu 2 --renderer sideview_frozen \
    --out "$OUT/sideview/main" --work "$OUT/_work/sideview"
