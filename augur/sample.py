"""Generate videos with a trained Augur model (official pipeline of the backbone, painter forward swapped in).

    torchrun --nproc_per_node <gpus> -m augur.sample --backbone {wan,cosmos3-edge} --weights <file> --model <base model dir> \\
        --data data --sids <list.txt> --out outputs/videos
    # first frames + prompts from an input pack instead of the dataset:
    ... --ext-pack <pack dir>[,<pack dir>] [--ext-ids <list.txt>] --seeds 0,1,2

The plan is computed once per video by the physicist pass from the pipeline's own first-frame
latent and the prompt, rendered into an appearance transport map and given to the painter,
unchanged and un-noised, at every denoising step. No classifier-free guidance (guidance
scale 1).

Samplers: Cosmos3-Edge = ``Cosmos3OmniPipeline`` with its own scheduler,
35 steps; Wan2.2-TI2V-5B = ``WanImageToVideoPipeline`` (fp32 VAE, bf16 transformer) with its
default UniPC scheduler, 40 steps. Both generate the full training window (165 frames at
640 x 352, 24 fps) and export the first ``--export-frames`` frames. Seeds: dataset clip ->
``seed * 100003 + sum(bytes(sid))``; input pack -> ``k * 100003 + sum(bytes(id))`` for seed
index k. Prompts: ``rich_prompt`` of the metadata row, or the ``prompt`` of the pack item.
Next to every video a ``<name>.traj.npz`` stores the plan (every 4th frame) and the
first-frame depth.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

FPS = 24
DEFAULT_STEPS = {"wan": 40, "cosmos3-edge": 35}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True, choices=sorted(DEFAULT_STEPS))
    ap.add_argument("--weights", required=True, help="release weight file or training checkpoint")
    ap.add_argument("--model", required=True, help="diffusers directory of the base model (the one used for training)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="data", help="dataset root (with --sids)")
    ap.add_argument("--sids", default="", help="clip list (one sid per line); required unless --ext-pack is given")
    ap.add_argument("--ext-pack", default="", help="input pack directories (items.jsonl + first frames), comma separated")
    ap.add_argument("--ext-ids", default="", help="with --ext-pack: only these ids (one per line)")
    ap.add_argument("--seeds", default="0", help="with --ext-pack: comma-separated seed indices k")
    ap.add_argument("--seed", type=int, default=0, help="dataset path: seed index")
    ap.add_argument("--export-frames", type=int, default=121, help="number of generated frames written to the mp4")
    ap.add_argument("--steps", type=int, default=0, help="denoising steps (0 = 35 for Cosmos3-Edge, 40 for Wan)")
    ap.add_argument("--guidance", type=float, default=1.0)
    a = ap.parse_args()
    if a.guidance != 1:
        raise SystemExit("Augur samples without classifier-free guidance (--guidance 1)")
    steps = a.steps or DEFAULT_STEPS[a.backbone]

    import torch
    from diffusers.utils import export_to_video
    from diffusers.video_processor import VideoProcessor
    from PIL import Image

    from augur.data.prompts import cuts_from_rows, rich_prompt
    from augur.geometry import transport_map as R
    from augur.model.plan import PlanConfig, full_plan
    from augur.weights import load_weights

    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    dev = f"cuda:{local}"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(a.data)
    rows, cuts = {}, None
    if a.ext_pack:
        from augur.data.input_pack import ext_combos, out_name, seed_of
        todo = [x for x in ext_combos(a.ext_pack, a.seeds, a.ext_ids)[rank::world] if not (out / out_name(x[1]["id"], x[2])).exists()]
    else:
        if not a.sids:
            raise SystemExit("--sids is required without --ext-pack")
        with open(data / "metadata.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                rows[r["sid"]] = r
        cuts = cuts_from_rows(rows.values())
        sids = [s for s in Path(a.sids).read_text().split() if s]
        missing = [s for s in sids if s not in rows]
        if missing:
            raise SystemExit(f"{len(missing)} sids are not in the dataset metadata, e.g. {missing[:3]}")
        todo = [s for s in sids[rank::world] if not (out / f"{s}.mp4").exists()]

    st = load_weights(a.weights)
    if st["backbone"] != a.backbone:
        raise SystemExit(f"weights are for {st['backbone']}, not {a.backbone}")
    config = PlanConfig(**st["plan_config"])
    H, W, fps, nwin, cell = config.height, config.width, config.fps, config.frames, config.cell
    hg, wg = H // 32, W // 32
    n0 = hg * wg

    cur: dict = {}
    if a.backbone == "cosmos3-edge":
        from diffusers import Cosmos3OmniPipeline

        from augur.model.cosmos3_two_role import Cosmos3Adapters, cosmos3_pack
        from augur.model.passes import cosmos3_painter, cosmos3_physicist
        pipe = Cosmos3OmniPipeline.from_pretrained(a.model, torch_dtype=torch.bfloat16, enable_safety_checker=False, sound_tokenizer=None).to(dev)
        pipe.set_progress_bar_config(disable=True)
        tf = pipe.transformer
        tf.requires_grad_(False)
        tf.eval()
        assert int(tf.config.hidden_size) == 2048, "Cosmos3-Edge has hidden size 2048"
        ext = Cosmos3Adapters(tf, st["rank_lora"], H // hg, cell, 16, d_emb=16, head_kind="cell").to(dev).float()
        ext.load_state_dict(st["ext"], strict=True)
        ext.eval()
        vp = VideoProcessor(vae_scale_factor=16)
        del st["ext"]
        tpf = int(pipe.vae.config.scale_factor_temporal)
        F_ = (nwin - 1) // tpf + 1

        @torch.no_grad()
        def physicist(lat0, pk, img):
            imgc = vp.preprocess(img, height=H, width=W).to(dev, torch.float32)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h0 = cosmos3_physicist(tf, ext, lat0.to(torch.bfloat16), [pk])
            plans, depth = full_plan(ext, h0, imgc, config, hg, wg)
            return plans[0], depth[0]

        def fwd(input_ids, text_indexes, position_ids, und_len, sequence_length, vision_tokens, vision_token_shapes, vision_sequence_indexes,
                vision_mse_loss_indexes, vision_timesteps, vision_noisy_frame_indexes, return_dict=True, **kw):
            """Replaces ``transformer(...)`` inside the pipeline (same signature); timesteps, token ids and positions come from the pipeline."""
            if any(kw.get(k_) is not None for k_ in ("sound_tokens", "action_tokens")):
                raise SystemExit("sound / action generation is not supported")
            x = vision_tokens[0]
            if x.dim() == 4:
                x = x[None]
            Fx = int(x.shape[2])
            pk = {"ids": input_ids, "und_len": int(und_len), "pos": position_ids, "F": Fx}
            if not cur.get("checked"):                                    # first call: pipeline packing must equal the training packing
                ref = cosmos3_pack(tf, input_ids.tolist(), Fx, hg, wg, fps, dev)
                if Fx != F_ or tuple(vision_token_shapes[0]) != (F_, hg, wg) or not torch.equal(ref["pos"].to(position_ids.dtype), position_ids):
                    raise SystemExit(f"pipeline packing differs from training: latent frames {Fx} (training {F_}), grid {vision_token_shapes[0]}, "
                                     f"same positions {torch.equal(ref['pos'].to(position_ids.dtype), position_ids)}")
                if list(vision_noisy_frame_indexes[0].tolist()) != list(range(1, F_)):
                    raise SystemExit(f"the pipeline conditions on more than latent frame 0: noisy frames {vision_noisy_frame_indexes[0].tolist()[:4]}...")
                cur["checked"] = True
            if cur.get("xi") is None:
                tr, z0 = physicist(x[:, :, :1], pk, cur["img"])
                cur["tr"], cur["z0"] = tr, z0
                imgc = vp.preprocess(cur["img"], height=H, width=W)[0].to(dev, torch.float32)
                cur["xi"] = R.pack(R.encode_appear(R.render(tr, z0), imgc), tpf)[None]
                assert torch.isfinite(cur["xi"]).all()
            t_p = vision_timesteps[:1].float() / 1000.
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v = cosmos3_painter(tf, ext, x, cur.get("xi"), t_p, [pk])
            v = torch.cat([torch.zeros_like(x[:, :, :1]), v.to(x.dtype)], 2)  # (1,48,F,h,w), condition frame = 0 as in the official unpacking
            res = ([v], None, None)
            return res if not return_dict else type("O", (), {"sample": res[0], "sound": None, "action": None})()
        tf.forward = fwd

        def generate(img, prompt, seed, sid):
            cur.clear()
            cur.update(sid=sid, img=img)
            g = torch.Generator(device=dev).manual_seed(seed)
            res = pipe(prompt=prompt, image=img, height=H, width=W, num_frames=nwin, fps=float(fps), num_inference_steps=steps,
                       guidance_scale=a.guidance, generator=g, enable_safety_check=False)
            return res.video
    else:
        from diffusers import AutoencoderKLWan, WanImageToVideoPipeline

        from augur.model.passes import wan_painter, wan_physicist
        from augur.model.wan_two_role import WanAdapters
        vae = AutoencoderKLWan.from_pretrained(a.model, subfolder="vae", torch_dtype=torch.float32)
        pipe = WanImageToVideoPipeline.from_pretrained(a.model, vae=vae, torch_dtype=torch.bfloat16).to(dev)
        pipe.set_progress_bar_config(disable=True)
        tf = pipe.transformer
        tf.requires_grad_(False)
        tf.eval()
        ext = WanAdapters(tf, st["rank_lora"], H // hg, cell, 16, d_emb=16, head_kind="cell").to(dev).float()
        ext.load_state_dict(st["ext"], strict=True)
        ext.eval()
        del st["ext"]
        sf = int(vae.config.scale_factor_spatial)
        tpf = int(vae.config.scale_factor_temporal)
        assert sf == 16 and tpf == 4, (sf, tpf)
        vp = VideoProcessor(vae_scale_factor=sf)
        zc = vae.config.z_dim
        mean = torch.tensor(vae.config.latents_mean, device=dev).view(1, zc, 1, 1, 1)
        std = torch.tensor(vae.config.latents_std, device=dev).view(1, zc, 1, 1, 1)

        def fwd(hidden_states, timestep, encoder_hidden_states, encoder_hidden_states_image=None, attention_kwargs=None, return_dict=True):
            """Replaces ``transformer(...)`` inside the pipeline (same signature); the video-token timestep is used (first frame = 0)."""
            B = hidden_states.shape[0]
            t_p = timestep[:, n0].float() / 1000.0
            xi = cur["xi"].expand(B, -1, -1, -1, -1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v = wan_painter(tf, ext, hidden_states, xi, t_p, encoder_hidden_states)
            v = torch.cat([torch.zeros_like(hidden_states[:, :, :1]), v.to(hidden_states.dtype)], 2)
            return (v,) if not return_dict else type("O", (), {"sample": v})()
        tf.forward = fwd

        @torch.no_grad()
        def physicist(img, pe):
            x0p = pipe.video_processor.preprocess(img, height=H, width=W).to(dev, torch.float32)
            lat0 = (vae.to(dev).encode(x0p.unsqueeze(2)).latent_dist.mode() - mean) / std
            imgc = vp.preprocess(img, height=H, width=W).to(dev, torch.float32)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h0 = wan_physicist(tf, ext, lat0.to(torch.bfloat16), pe)
            plans, depth = full_plan(ext, h0, imgc, config, hg, wg)
            return plans[0], depth[0]

        def generate(img, prompt, seed, sid):
            cur.clear()
            pe, _ = pipe.encode_prompt(prompt=prompt, negative_prompt=None, do_classifier_free_guidance=False, num_videos_per_prompt=1,
                                       max_sequence_length=512, device=dev)
            tr, z0 = physicist(img, pe)
            cur["tr"], cur["z0"] = tr, z0
            imgc = vp.preprocess(img, height=H, width=W)[0].to(dev, torch.float32)
            cur["xi"] = R.pack(R.encode_appear(R.render(tr, z0), imgc), tpf)[None]
            assert torch.isfinite(cur["xi"]).all()
            g = torch.Generator(device=dev).manual_seed(seed)
            res = pipe(image=img, prompt=prompt, height=H, width=W, num_frames=nwin, num_inference_steps=steps, guidance_scale=a.guidance, generator=g)
            return res.frames[0]

    print(f"[augur sample r{rank}] {a.weights} ({st['backbone']}, step {st['step']}); "
          f"{H}x{W}, {nwin} frames, {steps} steps, guidance {a.guidance}; {len(todo)} videos on this rank", flush=True)
    for c, job in enumerate(todo, 1):
        if a.ext_pack:
            pk_dir, it, k = job
            sid, oname = it["id"], out_name(it["id"], k)
            img = Image.open(pk_dir / it["first_frame"]).convert("RGB")
            prompt, seed = it["prompt"], seed_of(sid, k)
        else:
            sid, oname = job, f"{job}.mp4"
            r = rows[sid]
            img = Image.open(data / r["files"]["first_frame"]).convert("RGB")
            prompt = rich_prompt(r, cuts)                                 # the training prompt of this clip
            seed = a.seed * 100003 + int(np.frombuffer(sid.encode(), np.uint8).sum())
        frames = generate(img, prompt, seed, sid)
        export_to_video(frames[:a.export_frames], str(out / oname), fps=FPS)
        np.savez_compressed(out / oname.replace(".mp4", ".traj.npz"), traj=cur["tr"][::tpf].cpu().numpy().astype(np.float16),
                            z0=cur["z0"].cpu().numpy().astype(np.float16), step=int(st["step"]), tstride=tpf)
        if c == 1 or c % 10 == 0:
            mv = float((cur["tr"][..., :2].norm(dim=-1) > 1.0).float().mean())
            print(f"[augur sample r{rank}] {c}/{len(todo)} {sid} (fraction of cell-frames moving > 1 px in the plan: {mv:.4f})", flush=True)
    print(f"[augur sample r{rank}] finished {len(todo)} videos -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
