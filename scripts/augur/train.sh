#!/usr/bin/env bash
# Train Augur. Usage: scripts/augur/train.sh {wan,cosmos3-edge} [extra args]
# Default recipe (defaults of augur.train): 4 GPUs x (2 videos + 16 extra first frames), 7,500 steps, LR 1e-4,
# 300 warm-up steps, linear decay from step 5,500, LoRA rank 64 / alpha 128, loss weights 40 / 1 / 10 / 1.
# Resume an interrupted run with: --resume "$OUT/<run>/ckpt_<step>.pt"
set -euo pipefail
source "$(dirname "$0")/common.sh"
BACKBONE=${1:?backbone: wan or cosmos3-edge}
shift
MODEL=$([ "$BACKBONE" = wan ] && echo "$WAN_MODEL" || echo "$EDGE_MODEL")
torchrun --standalone --nproc_per_node "$NPROC" -m augur.train --backbone "$BACKBONE" \
    --data "$DATA" --cache "$CACHE" --model "$MODEL" --out "$OUT/train_${BACKBONE}" \
    --steps 7500 --bs 2 --f0-extra 16 --physical-microbatch 8 --motion-queries 512 --identity-queries 2048 \
    --warmup 300 --cool-from 5500 --cooldown 2000 --val-every 500 --validation-subset 256 --ckpt-every 500 --hash-every 100 "$@"
