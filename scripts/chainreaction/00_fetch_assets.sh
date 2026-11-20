#!/usr/bin/env bash
# Render assets. Side view: CC0 textures and HDRIs from Poly Haven into assets/{textures,hdri}. The renderer silently
# renders without a texture / HDRI that is missing, so the check below lists the sets the code refers to.
# Off-center views: 80 HDRIs + 36 PBR sets (Poly Haven, CC0) and 160 props (Google Scanned Objects, CC BY 4.0) with
# md5-checked downloads into data/offcenter_assets (fixed location, see chainreaction/offcenter/fetch_assets.py).
set -euo pipefail
source "$(dirname "$0")/common.sh"
python -m chainreaction.render.fetch_assets --hdris 24 --textures 16
for t in aerial_asphalt_01 american_walnut_veneer anti_skid_tiles ash_veneer asphalt_floor bamboo_veneer beige_wall_001 \
         blue_plaster_wall brushed_concrete castle_brick_02_white cotton_jersey plywood; do
    for c in diff rough nor_gl; do [ -f "$ASSETS/textures/${t}_${c}_2k.jpg" ] || echo "MISSING texture $ASSETS/textures/${t}_${c}_2k.jpg"; done
done
for h in abandoned_workshop_1k aircraft_workshop_01_1k anniversary_lounge_1k art_studio_1k artist_workshop_1k ballroom_1k; do
    [ -f "$ASSETS/hdri/$h.hdr" ] || echo "MISSING HDRI $ASSETS/hdri/$h.hdr"
done
python -m chainreaction.offcenter.fetch_assets full --workers 6
python -m chainreaction.offcenter.assets_validate --assets data/offcenter_assets --report "$OUT/offcenter_assets_report.json"
