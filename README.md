# Augur and ChainReaction-52K

**Augur** is an image-to-video diffusion model for rigid-body collisions that plans the motion before it paints
the pixels. One frozen video diffusion transformer runs twice with two private LoRA adapters: a *physicist* pass
reads the first frame and the prompt and predicts an object-level motion plan, and a *painter* pass renders the
video along this plan.

**ChainReaction-52K** is a dataset of simulated rigid-body chain reactions seen from many viewpoints, with
per-object 3D ground truth. `chainreaction/` is the code that generates it.

## ChainReaction-52K scenes

ChainReaction-52K contains **51,812 videos** from **13,709 simulated scenes** across **420 parametric mechanisms**. Each scene pairs rendered views with per-object 3D ground truth.

![Six dataset renders: a hairpin and gate, two ridges, a pendulum, a basin, a head-on collision, and dominoes.](assets/chainreaction-scenes.jpg)

*Selected ChainReaction-52K renders from the paper's supplementary material.*

### Eight more scenes from the benchmark

![Eight ChainReaction-52K first frames: mixed chain, two waiting balls, balls in a basin, pendulum in a basin, two flaps, hairpin and flap, ball at a step, and a gap between pillars.](assets/chainreaction-benchmark-scenes.jpg)

These are first frames from eight held-out ChainReaction-52K scenes shown from non-canonical camera viewpoints.

### Appearance and outcome variation

![Three simulated outcomes for a gate mechanism and four renders on wood, knit, tile and asphalt surfaces.](assets/chainreaction-variations.jpg)

In the top row, the lines are projected simulation trajectories. Changes in release height and plate thickness determine whether the ball is blocked, passes and stops, or reaches the target. The bottom row shows the gate mechanism rendered with different camera, surface, wall and lighting settings.

## Augur generation examples

Each row starts with the input image, then shows two selected frames from the generated video and the final frame from the simulation for comparison.

### Cosmos3-Edge on ChainReaction-52K

![Three Cosmos3-Edge results on ChainReaction-52K: a mixed chain, a pendulum in a basin, and a ball toppling a block.](assets/augur-cosmos3-edge.jpg)

### Wan2.2-TI2V-5B on RigidBench

![Two Wan2.2 results on RigidBench: bouncy balls and a tomato with a coconut rolling down opposing ramps.](assets/augur-wan22.jpg)

## Repository layout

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
git clone https://github.com/SJTU-DeepDeltaLab/Augur.git && cd Augur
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

- [ChainReaction-52K on Hugging Face](https://huggingface.co/datasets/deepdeltalab/ChainReaction-52K) contains the videos, annotations, and benchmark files. See [the data documentation](docs/DATASET.md) for the layout.
- [Augur on Hugging Face](https://huggingface.co/deepdeltalab/Augur) contains the learned tensors for both backbones. See [the model documentation](docs/AUGUR.md) for the weight format.

## Citation

To be added.
