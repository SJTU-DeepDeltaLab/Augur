#!/usr/bin/env bash
# Reference only: how the scene parameters were sampled (the result is frozen in
# chainreaction/frozen/sideview/scenes.json.gz, so reproducing the dataset does not need this step).
# Per-mechanism expandability and axis caps, then expansion over the four table rolling-friction tiers
# (0.004, 0.010, 0.024, 0.038): round 1 = 222 mechanisms, 45 configurations per mechanism on average (basic runner);
# round 2 = 406 mechanisms, 60 per mechanism (boundary search per tier); then the round plans (plan_round1/2,
# plan_sideview: deduplication against earlier rounds, common water level).
set -euo pipefail
source "$(dirname "$0")/common.sh"
python -m chainreaction.sampling.expandability --workers 32
python -m chainreaction.sampling.axis_caps --workers 32
python -m chainreaction.sampling.expand_batch --mids @chainreaction/frozen/sampling/mids_round1.txt --per-mech 45 \
    --levels 0.004,0.010,0.024,0.038 --runner basic --seconds 7.0 --shard "$SHARD" --shards "$SHARD" --out "$OUT/sampling/round1"
python -m chainreaction.sampling.expand_batch --mids @chainreaction/frozen/sampling/mids_round2.txt --per-mech 60 \
    --levels 0.004,0.010,0.024,0.038 --runner boundary --seconds 7.0 --shard "$SHARD" --shards "$SHARD" --out "$OUT/sampling/round2"
