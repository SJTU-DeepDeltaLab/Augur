#!/usr/bin/env bash
# Generate videos. Usage: scripts/augur/sample.sh {wan,cosmos3-edge} <weights> <sid list> [extra args]
# Defaults: Cosmos3-Edge 35 steps (official scheduler), Wan2.2 40 UniPC steps, guidance 1, 165 generated frames,
# per-clip seed 100003*k + sum(bytes(sid)) with k = 0. Cosmos3-Edge writes all 165 frames and Wan2.2 the first 121
# (--export-frames).
set -euo pipefail
source "$(dirname "$0")/common.sh"
BACKBONE=${1:?backbone}; WEIGHTS=${2:?weights}; SIDS=${3:?sid list}
shift 3
MODEL=$([ "$BACKBONE" = wan ] && echo "$WAN_MODEL" || echo "$EDGE_MODEL")
FRAMES=$([ "$BACKBONE" = wan ] && echo 121 || echo 165)
torchrun --standalone --nproc_per_node "$NPROC" -m augur.sample --backbone "$BACKBONE" --weights "$WEIGHTS" --model "$MODEL" \
    --data "$DATA" --sids "$SIDS" --out "$OUT/videos_${BACKBONE}_$(basename "${WEIGHTS%.*}")" \
    --export-frames "$FRAMES" "$@"
