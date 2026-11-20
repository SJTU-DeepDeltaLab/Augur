#!/usr/bin/env bash
# Simulation only (Genesis 1.2.2, CPU, float64, dt = 1/4800 s, 7 s per scene) of the 36,309 delivered side-view scenes.
# The side-view render driver (20_render_sideview.sh) runs the same simulation itself; this script is for users who
# need the trajectories without rendering. One process per machine: NUM_SHARDS machines, SHARD = 0..NUM_SHARDS-1.
set -euo pipefail
source "$(dirname "$0")/common.sh"
NUM_SHARDS=${NUM_SHARDS:-1}
python -m chainreaction.simulate --plan chainreaction/frozen/sideview/scenes.json.gz --out "$OUT/sim" \
    --seconds 7.0 --shard "$SHARD" --num-shards "$NUM_SHARDS"
