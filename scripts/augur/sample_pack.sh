#!/usr/bin/env bash
# Generate from an input pack (items.jsonl + first frames: your own first frames and prompts), three seeds each.
# Usage: scripts/augur/sample_pack.sh {wan,cosmos3-edge} <weights> <pack dir> [<id list>] [extra args]
set -euo pipefail
source "$(dirname "$0")/common.sh"
BACKBONE=${1:?backbone}; WEIGHTS=${2:?weights}; PACK=${3:?pack dir}; IDS=${4:-}
shift $(( $# > 3 ? 4 : 3 ))
MODEL=$([ "$BACKBONE" = wan ] && echo "$WAN_MODEL" || echo "$EDGE_MODEL")
torchrun --standalone --nproc_per_node "$NPROC" -m augur.sample --backbone "$BACKBONE" --weights "$WEIGHTS" --model "$MODEL" \
    --ext-pack "$PACK" ${IDS:+--ext-ids "$IDS"} --seeds 0,1,2 --export-frames 121 \
    --out "$OUT/pack_${BACKBONE}_$(basename "$PACK")" "$@"
