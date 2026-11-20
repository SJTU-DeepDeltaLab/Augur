#!/usr/bin/env bash
# Strip optimizer / RNG states from the final checkpoints of both backbones.
set -euo pipefail
source "$(dirname "$0")/common.sh"
mkdir -p weights
for backbone in wan cosmos3-edge; do
    python -m augur.export_weights --ckpt "$OUT/train_${backbone}/ckpt_final.pt" --out "weights/augur_${backbone}.pt" --sha256
done
