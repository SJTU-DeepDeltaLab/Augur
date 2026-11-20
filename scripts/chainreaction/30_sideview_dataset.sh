#!/usr/bin/env bash
# Side-view dataset: delivery index -> prompts (+ five checks) -> label re-check -> prompts / known issues written back
# -> placement defects removed -> dataset directory -> outcome-stratified split (frozen copy:
# chainreaction/frozen/splits/split_sideview.json).
set -euo pipefail
source "$(dirname "$0")/common.sh"
DEL="$OUT/sideview/delivery"
python -m chainreaction.assemble deliver-sideview --main main --cache "$OUT/sideview" --out "$DEL"
python -m chainreaction.assemble regen-prompts --index "$DEL/index.jsonl" --workers 10 --out "$DEL/prompts_v2"
python -m chainreaction.assemble label-recheck --index "$DEL/index.jsonl" --prompts "$DEL/prompts_v2/prompts_v2.jsonl" \
    --out "$DEL/known_defects.json"
python -m chainreaction.assemble apply-prompts --delivery "$DEL"
python -m chainreaction.assemble remove-rows --delivery "$DEL" \
    --codes target_falls_by_itself,target_moves_by_itself,target_placed_off_board \
    --tag placement_defects --expect 534 --reason "placement defects"
python -m chainreaction.assemble pack-sideview --index "$DEL/index.jsonl" --mirror "$OUT/sideview" --out "$SIDEVIEW"
mkdir -p "$SIDEVIEW/splits"
python -m chainreaction.assemble split --mode id --seed v30k-split-v3-id --version split_v3_id --label recheck \
    --meta "$DEL/index.jsonl" --out "$SIDEVIEW/splits/split_v3_id.json"
