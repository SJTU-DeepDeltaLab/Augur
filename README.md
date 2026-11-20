# Augur and ChainReaction-52K

**Augur** is an image-to-video diffusion model for rigid-body collisions that plans the motion before it paints
the pixels. One frozen video diffusion transformer runs twice with two private LoRA adapters: a *physicist* pass
reads the first frame and the prompt and predicts an object-level motion plan, and a *painter* pass renders the
video along this plan.

**ChainReaction-52K** is a dataset of simulated rigid-body chain reactions seen from many viewpoints, with
per-object 3D ground truth. `chainreaction/` is the code that generates it.

| directory | content | documentation |
|---|---|---|
| `augur/` | the method: training caches, the two-pass LoRA model on Wan2.2-TI2V-5B and Cosmos3-Edge, training, video generation, weight export | [`docs/AUGUR.md`](docs/AUGUR.md) |
| `chainreaction/` | the dataset generation: mechanism programs, Genesis simulation, Blender rendering (canonical, multiview and off-center views), prompts, assembly, splits, benchmark selection, a data reader | [`docs/DATASET.md`](docs/DATASET.md) |
| `scripts/` | shell entry points with the default settings | |
| `requirements/` | pinned dependencies of each part | |

The two parts have different environments (`augur` needs PyTorch / diffusers on GPUs; `chainreaction` needs
Genesis and Blender) and can be installed separately.

## Installation

```bash
git clone <this repository> && cd Augur
# method
pip install -r requirements/augur.txt
# dataset generation
pip install -r requirements/chainreaction.txt    # plus Blender 4.2.1, see docs/DATASET.md
```

## Quick start

```bash
# dataset generation (see docs/DATASET.md for every stage)
scripts/chainreaction/10_simulate.sh
scripts/chainreaction/20_render_sideview.sh

# training caches, training and generation (see docs/AUGUR.md)
scripts/augur/build_caches.sh
scripts/augur/train.sh cosmos3-edge
scripts/augur/sample.sh cosmos3-edge <weights> <sid list>     # or sample_pack.sh for your own first frames and prompts
```

## Data and weights

This is a code-only release. The ChainReaction-52K videos and annotations and the trained Augur weights will be
released separately; `docs/DATASET.md` describes the data layout the code reads and writes, and `docs/AUGUR.md`
the weight format.

## Citation

To be added.
