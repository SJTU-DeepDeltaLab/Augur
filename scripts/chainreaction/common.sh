# Shared defaults of the ChainReaction scripts; override any of them in the environment.
# Run every script from the release root (the directory that contains chainreaction/).
BLENDER=${BLENDER:-blender}            # Blender 4.2.1 LTS executable (renders with Cycles on NVIDIA GPUs)
ASSETS=${ASSETS:-assets}               # side-view render assets: textures/, hdri/ (python -m chainreaction.render.fetch_assets)
OFFCENTER_ASSETS=${OFFCENTER_ASSETS:-data/offcenter_assets}   # off-center assets (python -m chainreaction.offcenter.fetch_assets full)
SIDEVIEW=${SIDEVIEW:-data/sideview}    # side-view dataset root (pack-sideview output)
DATA=${DATA:-data/chainreaction52k}    # final data root (the dataset root read by chainreaction.dataset and augur)
OUT=${OUT:-outputs}                    # render outputs and working directories
SHARD=${SHARD:-0}                      # shard of this machine
WEIGHTS=${WEIGHTS:-0:1}                # all shards and their weights (e.g. GPU counts): '0:4,1:4,2:2'
export CHAINREACTION_BLENDER="$BLENDER" CHAINREACTION_ASSETS="$ASSETS"
