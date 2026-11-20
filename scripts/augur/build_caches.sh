#!/usr/bin/env bash
# Build the three training caches with the default settings (352x640, 165-frame window, censored clips dropped).
# The latent cache uses the Wan2.2 VAE, which Cosmos3-Edge shares; the text cache is needed for Wan only.
set -euo pipefail
source "$(dirname "$0")/common.sh"
torchrun --standalone --nproc_per_node "$NPROC" -m augur.cache.latents --data "$DATA" --out "$CACHE/latents" --model "$WAN_MODEL" --workers 6
torchrun --standalone --nproc_per_node "$NPROC" -m augur.cache.cells --data "$DATA" --out "$CACHE/cells"
torchrun --standalone --nproc_per_node "$NPROC" -m augur.cache.text --data "$DATA" --out "$CACHE/text" --model "$WAN_MODEL" --bs-text 32
# Several machines instead of one: run augur.cache.latents with --shard i/n on each, then
#   python -m augur.cache.merge_latents --shards <dir_0> ... <dir_n-1> --out "$CACHE/latents" --sha
