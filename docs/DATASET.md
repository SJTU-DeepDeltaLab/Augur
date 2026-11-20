# ChainReaction-52K: data-generation code

`chainreaction/` is the code that generated ChainReaction-52K: rigid-body chain-reaction mechanisms, their
simulation, rendering from the canonical side view, from new viewpoints and from off-center viewpoints with static
props, prompts, assembly, splits and the benchmark selection, plus a reader for assembled data roots. This release
contains the code and the small frozen inputs it needs; the videos themselves are not part of it.

## 1. What the dataset is

| | videos | resolution | train | val | test |
|---|---:|---|---:|---:|---:|
| canonical side view (kept after the visibility check) | 9,821 | 1280 x 720 | 7,927 | 703 | 1,191 |
| multiview (1-3 new viewpoints per scene) | 31,070 | 640 x 360 | 24,929 | 2,316 | 3,825 |
| off-center (shifted framing, 2-4 static props, indoor HDRI) | 10,921 | 640 x 360 | 10,631 | 290 | 0 |
| **total** | **51,812** | | **43,487** | **3,309** | **5,016** |

13,709 scenes from 420 mechanisms, 24 fps, at most 7 s. All views of a scene share one simulated trajectory and the
scene's split. The benchmark is 514 test videos from 368 mechanisms (one new view per base test scene, see section 5).

## 2. Pipeline and entry points

All commands run from the release root. `scripts/chainreaction/` holds the exact commands of every stage
(`common.sh` sets the paths: `BLENDER`, `ASSETS`, `SIDEVIEW`, `DATA`, `OUT`, `SHARD`, `WEIGHTS`). Multi-machine runs
use the same command on every machine with its own `--shard`; `--weights` lists all shards (e.g. GPU counts) and
mechanisms are distributed greedily (largest first, least loaded shard), so no scheduler is needed.

| stage | script | code |
|---|---|---|
| assets | `00_fetch_assets.sh` | `chainreaction.render.fetch_assets`, `chainreaction.offcenter.fetch_assets` |
| simulation only | `10_simulate.sh` | `python -m chainreaction.simulate` -> `chainreaction.sim.rollout.roll` |
| side view: simulate + render | `20_render_sideview.sh` | `python -m chainreaction.render sideview` |
| side-view dataset + split | `30_sideview_dataset.sh` | `python -m chainreaction.assemble deliver-sideview / regen-prompts / label-recheck / apply-prompts / remove-rows / pack-sideview / split` |
| multiview | `40_multiview.sh`, `45_assemble_multiview.sh` | `chainreaction.multiview.*`, `python -m chainreaction.render cam-pool / canonical-visibility / multiview`, `python -m chainreaction.assemble multiview` |
| off-center | `50_offcenter.sh` | `chainreaction.offcenter.*`, `python -m chainreaction.render offcenter` |
| final root | `60_assemble.sh` | `python -m chainreaction.assemble offcenter / merge / finalize` |
| parameter sampling (reference) | `sampling_reference.sh` | `chainreaction.sampling.*` |

`python -m chainreaction.render` and `python -m chainreaction.assemble` list their sub-commands; every module with a
`main` also runs as `python -m chainreaction.<package>.<module> --help`.

### Package layout

| package | content |
|---|---|
| `chainreaction.sim` | mechanism registry (`spec`), the mechanism programs (`mech_*`: legacy set and two later design series), scene construction (`world`), declarative claims (`claims`), Genesis engine layer (`engine`), observations and physics gates (`observe`, `gates`), final-round rollout with clip cut and outcome classification (`rollout`, `clip`, `roll_chunk`), look-alike detection (`lookalike`) |
| `chainreaction.sampling` | expandability and axis caps, boundary-aware parameter expansion, round plans and deduplication (reference) |
| `chainreaction.render` | side-view driver (`sideview`), spec + visual layer (`render_spec`, `visual_layer`), encoder (`encode`), Blender scripts (`blender/`: the multiview-capable renderer; `blender/sideview_frozen/`: the frozen renderer of the delivered side-view clips) |
| `chainreaction.multiview` | camera pool, plan, canonical-view visibility, extra views, render driver |
| `chainreaction.offcenter` | asset download / validation, framing (camera math, size geometry, keep-out layout, policy B), plans, colour policy, render driver and acceptance, visibility cache, encoder, Blender scripts |
| `chainreaction.prompts` | side-view, multiview and off-center prompt fields; the short prompt used for training (`short_prompt`, `short_prompt_offcenter`) |
| `chainreaction.assemble` | delivery, checks, packing, split, multiview / off-center assembly, merge, benchmark, finalize |
| `chainreaction.dataset` | reader (section 4) |
| `chainreaction.package` | optional helper that turns an assembled root into a release directory (not used for this code release) |

## 3. Exact settings

| | setting |
|---|---|
| simulation | Genesis 1.2.2, CPU backend, float64, dt = 1/4800 s, 7.0 s per scene (168 frames at 24 fps), one thread per process; chunks of 12 scenes per subprocess (a crashed chunk is retried once) |
| clip | from the release to the last visible motion + 0.3 s, at least 1.2 s; the full 7-s trajectory is stored as well |
| gates | B1-B10 build gates (blocking, coplanar faces, visible cause, initial gap, solid hit, embedded start, motion fill, rod clearance, props on the table) and G1-G8 observation gates (wall bounce, re-launch after landing, energy gain, unexplained turn, no transfer, main-event window, explosion, leaving the table), claims (G9) |
| parameters | expansion along each mechanism's decision axis over four table rolling-friction tiers 0.004 / 0.010 / 0.024 / 0.038: round 1 (222 mechanisms) 45 configurations per mechanism on average, round 2 (406 mechanisms) 60 with a separate boundary search per tier; look-alikes removed frame-aligned; the result is frozen in `chainreaction/frozen/sideview/scenes.json.gz` (36,309 scenes) |
| side-view render | Blender 4.2.1 Cycles, 128 samples, GPU denoising, render scale 1.0 (1280 x 720), one framing per mechanism (union of all its trajectories, so the camera does not depend on the outcome), visual layer by crc32 of the scene id; frozen renderer `render/blender/sideview_frozen/` |
| encoding | H.264, CRF 16, 24 fps; frame count and resolution checked with ffprobe; the lossless first frame is kept as PNG |
| side-view labels | outcome re-check of two unreliable label families (`outcome_recheck`), 534 placement defects removed |
| split | `--mode id --seed v30k-split-v3-id --label recheck`: every mechanism in training, validation / test held out within each mechanism and stratified by outcome; frozen in `chainreaction/frozen/splits/split_sideview.json` (36,309 side-view scenes of 426 mechanisms: 33,387 / 1,098 / 1,824; the 6 mechanisms whose clips all still move at 7 s have no views in ChainReaction-52K) |
| multiview plan | clips still moving at 7 s (>= 168 frames) removed; training scenes capped at 30 configurations per mechanism (stratified by outcome x level x table tier); 1-3 new views per configuration; 10 candidate cameras per view ordered by the per-mechanism camera pool (40 candidates, frozen in `frozen/multiview/cam_pool.json`) |
| visibility | every object visible in every 6th frame: occlusion / out-of-frame fraction at most 0.2 above the best fixed-direction floor and at most 0.6 absolute (Cycles 16 samples, scale 0.5); canonical views that fail are removed and their scene gets one extra new view |
| multiview render | Cycles 128 samples, scale 0.5 (640 x 360), up to 15 candidates per view; 2-3 Blender processes per GPU (throughput only) |
| off-center | seed 20261105; framing policy B (envelope and projected-box centres both offset by >= 0.10, fill 0.55-0.88, fallback order direction -> amplitude -> fill -> camera); smallest moving object >= 18.9 px; 2-4 static props (>= 2 near the border); 80 indoor HDRIs with frozen per-HDRI strengths (`frozen/offcenter/hdri_calibration_video.json`); frozen first-frame colour threshold (`frozen/offcenter/color_policy.json`); up to 200 candidates; first-frame depth (axial and ray) and prop masks |
| short prompt | `chainreaction.prompts.short_prompt.rich_prompt` (canonical / multiview rows) and `short_prompt_offcenter.rich_prompt` (off-center rows) with the frozen camera-word cut points, then `prompt_clean` |

## 4. Data root layout and reader

An assembled data root (output of `60_assemble.sh`) is what `chainreaction.dataset` and the method package read:

| path | content |
|---|---|
| `metadata.jsonl` | one row per video (fields below) |
| `videos/<sid>.mp4` | H.264, 24 fps; new views decoded as full-range YUV (Blender's FFmpeg output) |
| `first_frames/<sid>.png` | lossless first frame |
| `rollouts/<sid>.npz` | trajectory (all views of a scene hold the same file, as hard links) |
| `render_meta/<sid>.json` | camera, per-frame 2D boxes, render settings; off-center rows also `v2` (props, background, camera shift, depth) |
| `specs/<sid>.json` | scene specification read by the renderer (objects, sizes `size_xyz_m`, materials, framing envelope) |
| `depth/<sid>__depth0.npy`, `__depth0_ray.npy`, `__props0.npy` | off-center rows: first-frame axial depth, ray depth, static-prop instance mask |
| `splits/split.json` | `{"sids": {"train": [...], "val": [...], "test": [...]}, ...}` (byte copy of `splits/split_v3_id.json`) |
| `splits/benchmark.txt` | the 514 benchmark videos (`benchmark_A.txt` / `benchmark_B.txt`: the two halves) |
| `mention_order.jsonl` | object mention order of every row |

Metadata fields: `sid` (`<scene>`, `<scene>__v<k>` for new views, `<scene>__x1` for off-center views), `mechanism`,
`mechanism_description`, `group`, `dose` (scene parameters), `table_mu_r`, `outcome`, `outcome_recheck` (when re-checked), `known_issues`,
`t_main_s`, `video` (`frames`, `fps`, `duration_s`, `resolution`), `camera` (OpenCV intrinsics `K`, `resolution_px`,
`extrinsics_world_to_camera`), `visual_layer` (table, wall, HDRI, elevation, lens), `objects`, `released_objects`,
`resting_objects`, `prompt_baseline` (long prompt), `prompt_oracle` / `outcome_clause` (outcome-revealing text, not used
as model input), `ground_truth`, `files` (paths relative to the root), `mv` (new views: original scene, candidate,
camera parameters, visibility), `v2` (off-center rows: `background`, `reskin`, `seed`, `props`, `camera_shift`,
`depth`, ...). The short prompt is computed from the row (`chainreaction.dataset.short_prompt(row)`).
`mechanism_description` is the short description of the mechanism (also `chainreaction.sim.spec.REGISTRY[mid].description`).

Object names: dynamic bodies have short ASCII names (`A`, `B`, `ball`, `blk0`, ...); static scene parts are named by
their role, e.g. `ramp:same_lane`, `basin_left`, `pendulum_frame:post:A`, `gate_frame:beam:D`, `chute:left:A`, and
appear in contact keys as `prop:<name>` (e.g. `ball|prop:ramp:same_lane`); `_env` is the table and floor.

Rollout arrays: `positions` (T, N, 3) and `quaternions` (T, N, 4, wxyz) of the clip, `lin_vel`, `ang_vel`,
`full_positions` / `full_quaternions` (168 frames = the full 7 s), `names`, `shapes`, `half_local` (half extents in
the body frame), `mass`, `scored`, `char_size`, `pendulums` (object array of names), `table_top_z`, `table_xy`,
`table_center`, `fps`, `dt`, `frame_contacts` (JSON). World frame, metres, z up.

```python
from chainreaction.dataset import ChainReaction
ds = ChainReaction("data/chainreaction52k")
s = ds["L101_marble_topple_run_5k_d00__v1"]
s.video_path, s.first_frame_path, s.split, s.view, s.in_benchmark
K, T_wc = s.camera()                       # OpenCV intrinsics, world-to-camera extrinsics
roll = s.rollout()                         # numpy arrays (see above)
s.prompts()["short"]                       # the short prompt used for training and evaluation
ds.sids(split="test", benchmark=True)      # the 514 benchmark videos
```

## 5. Splits and benchmark

The split is made on the 36,309 side-view scenes; every view inherits the split of its scene. Off-center views were
rendered for training and validation scenes only. The benchmark takes, for each of the 515 base test scenes
(`frozen/benchmark/base_scenes.txt`: every test mechanism with an uncensored clip), the new view `<scene>__v<k>` with
the smallest k that exists in the assembled test split (the canonical view only if a scene has no new view).
ChainReaction-52K gives 514 videos (one base scene has no accepted view); the frozen list is
`chainreaction/frozen/benchmark/benchmark.txt`.

## 6. Frozen inputs (`chainreaction/frozen/`, 8 MB)

| file | content |
|---|---|
| `sideview/scenes.json.gz` | simulation inputs (sid, mechanism, parameters, table tier, planned level / outcome) of the 36,309 delivered side-view scenes |
| `sideview/mention_order.jsonl` | object mention order of every side-view scene (exported by the prompt generator) |
| `sideview/exclude_props_off_table.json` | scenes excluded from delivery (props off the table) |
| `splits/split_sideview.json` | the side-view split |
| `multiview/cam_pool.json` | per-mechanism camera pools |
| `offcenter/color_policy.json`, `hdri_calibration_video.json` | frozen colour threshold and HDRI strengths |
| `offcenter/plan_final_sample14.json`, `val_reserve_proposal.json` | the smoke sample and the validation reserve item read by `plan_final` |
| `benchmark/` | base scenes and their halves, the benchmark lists, the all-mechanism test subset |
| `sampling/` | expandability and axis caps, base picks, mechanism lists of the sampling rounds |
| `claims_grandfathered.txt`, `ramp_calib.json` | mechanisms exempt from claims; ramp calibration |
| `examples/plan_example.json` | four scenes for smoke runs |

## 7. Reproducibility notes

* The release code gives bit-identical trajectories to the code that built the dataset on the same machine. Across
  CPUs, Genesis' JIT-compiled kernels round differently: re-simulating five delivered scenes on a different Xeon
  generation gave the same outcome for all five, trajectories equal to 1e-14 for three, and millimetre-level
  differences for two (chaotic amplification; one clip one frame shorter). Rendered pixels follow the trajectories.
* The renderer renders without a texture or HDRI that is missing from `assets/`; `00_fetch_assets.sh` lists the 12
  texture sets and 6 HDRIs that the side view refers to. Project-made meshes (`assets/cmp_meshes/`) are not used by
  the 420 mechanisms.
* Blender 4.2.1 LTS with Cycles on NVIDIA GPUs (OptiX / CUDA) was used for all renders. Off-center videos are encoded
  by Blender's FFmpeg and decoded as full-range YUV (`chainreaction.offcenter.video_io`).
* The parameter sampling code is a reference; its random draws depended on the order of earlier rounds. The frozen
  scene list is the input to reproduce the dataset.

## 8. Licences of third-party assets

Textures and HDR environment maps: Poly Haven (CC0 1.0). Static props of the off-center views: Google Scanned
Objects (CC BY 4.0; Downs et al., ICRA 2022; per-object attribution kept with the downloaded assets). Simulated with
Genesis (Apache-2.0); rendered with Blender (GPL-3.0; not redistributed).
