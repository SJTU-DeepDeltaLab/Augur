# Shared defaults for the Augur scripts; override any of them in the environment.
# Run every script from the release root (the directory that contains augur/).
DATA=${DATA:-data}                                  # dataset root (metadata.jsonl, first_frames/, videos, rollouts/, render_meta/, specs/, splits/)
CACHE=${CACHE:-cache}                               # cache root: latents/, text/, cells/
WAN_MODEL=${WAN_MODEL:-models/Wan2.2-TI2V-5B-Diffusers}
EDGE_MODEL=${EDGE_MODEL:-models/Cosmos3-Edge}
OUT=${OUT:-outputs}
NPROC=${NPROC:-4}                                   # GPUs per node (default recipe: 4 GPUs x 2 videos = global batch 8)
