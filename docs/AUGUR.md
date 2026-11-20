# Augur: method package (`augur/`)

Augur turns a frozen image-to-video diffusion transformer (DiT) into two passes that share the
frozen weights and differ only in a private LoRA adapter:

* the **physicist** pass runs the model on the clean first frame and the prompt and reads an
  explicit, object-level motion plan from the last-layer first-frame tokens;
* a parameter-free **renderer** turns the plan into an appearance transport map;
* the **painter** pass is the ordinary image-to-video pass of the base model with the map added
  to its video tokens through a zero-initialised patch embedding.

This package contains the cache builders, both backbone wrappers (Wan2.2-TI2V-5B and
Cosmos3-Edge), the training code, the video generation code and the weight export / loading code.

**Weights.** This is a code-only release. Trained weights will be released later as files written
by `augur.export_weights` (format below); until then the commands below produce them by training.

## 1. Installation

```bash
pip install -r requirements/augur.txt      # torchaudio with --no-deps
```

* Python 3.10, PyTorch 2.6.0 (CUDA 12.4), **diffusers 0.41.0** (pinned: the Cosmos3 wrapper calls
  diffusers internals such as `Cosmos3OmniTransformer._patchify_and_pack_latents`, `rotary_emb`,
  `norm_moe_gen` and `pipeline_cosmos3_omni.get_3d_mrope_ids_*`), transformers 5.19.0, accelerate
  (required by `from_pretrained` of both transformers), Triton 3.2.0 (ships with torch; used by the
  grouping-loss kernel). An `ffmpeg` binary (system or `imageio-ffmpeg`) is needed for the latent cache.
* Base models (diffusers layout): `Wan-AI/Wan2.2-TI2V-5B-Diffusers` and `nvidia/Cosmos3-Edge`.
* Training and generation need GPUs with 80 GB of memory (peak use is about 57 GB per GPU for Wan and
  51 GB for Cosmos3-Edge).

## 2. Inputs: the dataset

The method reads a ChainReaction-52K dataset root (built by the `chainreaction/` package):

| path | content | used by |
|---|---|---|
| `metadata.jsonl` | one row per clip: `sid`, `video.frames`, `files.{first_frame, mp4, rollout_npz, render_meta, depth0, props0}`, `prompt_baseline`, `released_objects`, `visual_layer.{elevation_deg, lens_mm, wall.pbr_set, hdri}`, `v2.{background, reskin, seed}` (off-centre views) | all |
| `first_frames/<sid>.png` | lossless first frame | latents, training, generation |
| `*.mp4` | rendered clip (full-range YUV, untagged) | latent cache |
| `rollouts/<sid>.npz` | per-frame rigid poses `positions`, `quaternions` (wxyz), `shapes`, `names`, `half_local`, `table_top_z` | all caches |
| `render_meta/<sid>.json` | camera (`intrinsics.K`, `intrinsics.resolution_px`, `extrinsics_world_to_camera`), `v2.props` | all caches |
| `specs/<sid>.json` | object sizes (`size_xyz_m`, used to fix cylinder axes) | all caches |
| `depth0/`, `props0/` | rendered first-frame axial depth and prop masks | cells cache (props), depth targets |
| `splits/split.json` | `{"sids": {"train": [...], "val": [...], "test": [...]}}` | training (`--split`) |

## 3. Caches

Training reads three caches under one cache root (`--cache`, default `cache/`):

| directory | builder | content |
|---|---|---|
| `latents/` | `python -m augur.cache.latents` | `vid.u16` (N,48,42,22,40) bf16 video latents, `meta.json`, `done_all.npy` |
| `text/` (Wan only) | `python -m augur.cache.text` | `text.u16` (N,Lmax,4096) umT5 embeddings (bf16), `text_len.npy`, `meta.json`, `prompts.jsonl` |
| `cells/` | `python -m augur.cache.cells` | `<sid>.npz` first-frame cells and object motion, `meta.json` |

Settings (all defaults): training resolution 352 x 640; one window of 165 frames for every clip
(the largest 4k+1 not exceeding the longest clip, last frame repeated after the end); clips still
moving at the end of the 7-s simulation record (>= 168 frames) dropped; frame 0 from the PNG, the
rest from the mp4 decoded as full-range YUV; PIL Lanczos resize; fp32 Wan2.2 VAE, `mode()`,
`(z - mean) / std`. Cells are 4 x 4 pixels (88 x 160); the cells builder checks the cell
trajectories of the first moving clips against an exact per-pixel transport field (float64 ray
casting of the simulated poses). The text cache uses the diffusers Wan protocol (`prompt_clean`,
max length 512, no truncation, bf16 umT5); prompts come from `augur.data.prompts.rich_prompt`.

```bash
scripts/augur/build_caches.sh            # torchrun over the local GPUs
# splitting the latent cache over machines:
python -m augur.cache.latents ... --shard 0/2 --out cache/latents_s0   # on machine 0
python -m augur.cache.latents ... --shard 1/2 --out cache/latents_s1   # on machine 1
python -m augur.cache.merge_latents --shards cache/latents_s0 cache/latents_s1 --out cache/latents --sha
```

Builders resume (finished rows are skipped). Depth targets are not cached: the training reader
replaces the analytic background depth of each cell by the mean rendered depth of the pixels
that show background (`augur.data.depth_targets`, `augur.data.dataset.AugurDataset`). Rows are
looked up by sid, so the three caches need not share a row order.

## 4. Training

```bash
scripts/augur/train.sh wan              # Augur on Wan2.2-TI2V-5B
scripts/augur/train.sh cosmos3-edge     # Augur on Cosmos3-Edge
```

Default recipe (`augur.train` defaults): 7,500 iterations; per iteration 8 videos and 64 extra first
frames (4 ranks x (2 + 16)); physicist update first (plan, grouping and depth losses with weights
40 / 1 / 10 on all first frames, microbatches of 8), then painter update (flow matching on the 8 videos,
`t ~ U(0.02, 1)`, first latent frame clean, maps rendered from the simulated motion); two AdamW
optimisers (lr 1e-4, betas (0.9, 0.99), no weight decay); 300 warm-up steps, linear decay to 0 over
steps 5,500-7,500; gradients averaged over ranks in fp32 and clipped to 1.0 per group (physicist: LoRA /
trajectory head / cell head; painter: LoRA / map embedding); LoRA rank 64, alpha 128, fp32 adapters on
the bf16 frozen base under bf16 autocast; the plan loss on 512 cells x 32 frames and the grouping loss
on 2,048 cells, while the consensus of every sampled cell pools all 14,080 cells and all 164 future
frames (5 Weiszfeld iterations); seed 0. A zero-adapter self-check (routed painter vs native forward)
runs before the first step. Validation (plan diagnostics, `val_<step>.json`) every 500 steps on 256
validation clips and on the full split at the end. Checkpoints `ckpt_<step>.pt` at steps 20, 100,
start + 20, every 500, and `ckpt_final.pt`; resume with `--resume <out>/ckpt_<step>.pt` (optimisers,
per-rank RNG states and data-stream positions are restored, so a resumed run continues the same
trajectory). Other global batch sizes need `--allow-batch-change` (the per-rank data partition then
changes).

Trainable parameters: Wan 172.4 M (physicist) + 164.4 M (painter); Edge 85.1 M + 79.2 M.

## 5. Generation

```bash
scripts/augur/sample.sh cosmos3-edge weights/augur_cosmos3-edge.pt data/splits/test.txt
scripts/augur/sample.sh wan weights/augur_wan.pt data/splits/test.txt
scripts/augur/sample_pack.sh cosmos3-edge weights/augur_cosmos3-edge.pt <input pack>   # your own first frames and prompts
```

`python -m augur.sample` loads the official pipeline of the backbone and replaces only the
transformer forward by the painter pass. The plan is computed once per video by the physicist from
the pipeline's own first-frame latent and the prompt, rendered into the appearance map, and kept
fixed and un-noised for all steps. Defaults: Cosmos3-Edge `Cosmos3OmniPipeline` with its own
scheduler, 35 steps; Wan2.2 `WanImageToVideoPipeline` (fp32 VAE, bf16 transformer), default UniPC
scheduler, 40 steps; no classifier-free guidance; 165 frames at 640 x 352, 24 fps; seed
`100003 * k + sum(bytes(id))` (k = `--seed` for dataset clips, k = 0, 1, 2 for input packs).
`--export-frames` sets how many of the 165 generated frames are written (`scripts/augur/sample.sh`
writes all 165 for Cosmos3-Edge and 121 for Wan2.2). Each video gets a `<name>.traj.npz` with the
plan (every 4th frame) and the first-frame depth.

An input pack is a directory with `items.jsonl` (one `{"id", "first_frame", "prompt"}` per line,
`first_frame` relative to the pack) and the first-frame images.

## 6. Weights

`python -m augur.export_weights --ckpt <run>/ckpt_final.pt --out <file>` removes optimiser, RNG and
data-stream states (`scripts/augur/export_weights.sh` exports both backbones). A weight file is a
`torch.save` dictionary `{"format": "augur-weights-1", "backbone", "step", "plan_config", "rank_lora", "ext"}`
(`ext` = fp32 state dict of `WanAdapters` / `Cosmos3Adapters`), read by `augur.weights.load_weights`,
which also accepts training checkpoints.

| model | training checkpoint | exported weights |
|---|---|---|
| Augur, Wan2.2-TI2V-5B | 4.08 GB | 1.39 GB, 346.2 M params |
| Augur, Cosmos3-Edge | 1.99 GB | 0.67 GB, 168.4 M params |

The exported parameter count includes the unused `clock` layer.

## 7. Code map

| component | code |
|---|---|
| two passes, LoRA `W + B_r A_r` per role | `model/lora.py` `LoRAPair`; `model/passes.py` (`*_physicist`, `*_painter`) |
| Wan2.2 / Cosmos3 wrappers | `model/wan_two_role.py` (`WanAdapters`, `wan_forward`), `model/cosmos3_two_role.py` (`Cosmos3Adapters`, `cosmos3_forward`) |
| identity codes, depth, per-cell displacement Delta and Jacobian J | `model/heads.py` (`CellHead`, `TrajectoryHead`), `passes.anchored_proposals` |
| grouping and consensus (weighted geometric median) | `model/consensus.py` (`identity_weights`, `consensus_gm`) |
| renderer and appearance transport map | `geometry/transport_map.py` (`render`, `encode_appear`, `pack`) |
| map embedding | `tr_in` of the adapters |
| plan, grouping and depth losses, loss weights, flow matching | `model/plan.py` (`physicist_loss`), `model/identity_kl.py`, `losses.py` |
| simulated motion of every cell | `geometry/cells.py`, `geometry/props.py`, `geometry/scene.py` |
| inference plan | `model/plan.py` `full_plan` |

Loss names in logs: `motion` (plan), `identity` (grouping), `depth` (first-frame depth), `FM` (flow matching).

## 8. Implementation notes

* Grouping-loss normalisation: the group-balanced mean KL over the sampled cells is divided by the
  group-balanced mean of log(|S| / |O_c|) over the same cells.
* Wan text: training uses cached umT5 embeddings computed in batches; generation encodes one prompt
  at a time (bf16 rounding differences only).
* `WanAdapters` constructs (and immediately replaces) an unused token-level head so that a fixed seed
  gives the same parameter initialisation; the `clock` layer is frozen and unused but kept for
  checkpoint compatibility.
* Plan diagnostics in `val_<step>.json` are internal validation numbers.
