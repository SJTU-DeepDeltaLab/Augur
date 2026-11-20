"""Train Augur on one frozen backbone.

    torchrun --standalone --nproc_per_node 4 -m augur.train --backbone {wan,cosmos3-edge} \\
        --data data --cache cache --model <base model dir> --out outputs/<run>

One frozen DiT and two private LoRA adapters. Every iteration first updates the physicist
(L_Phi = 40 L_plan + 1 L_grp + 10 L_z on the 8 videos of the step plus 64 extra first frames,
global batch) with its own AdamW, then the painter (L_FM on the 8 videos, transport maps
rendered from the simulated motion) with a second AdamW. Gradients are averaged over ranks
and clipped to 1.0 per group (physicist: LoRA / trajectory head / cell head; painter: LoRA /
map embedding). LR 1e-4, 300 warm-up steps, linear decay to 0 over the last 2,000 of 7,500
steps; LoRA rank 64, alpha 128. Validation every 500 steps (plan diagnostics); checkpoints at
steps 20, 100, start+20, every 500 and at the end; ``--resume`` continues a run from one of its
own checkpoints (optimisers, per-rank RNG states and data-stream positions included).
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist

from augur.data.dataset import CELLS_DIR, DEFAULT_SPLIT, LATENT_DIR, TEXT_DIR, AugurDataset, collate, select_lists
from augur.data.stream import BatchStream, split_batch
from augur.geometry import cells as C
from augur.geometry import transport_map as R
from augur.losses import LOSS_DEFINITIONS, LOSS_WEIGHTS, flow_matching_loss, logged_losses, physical_total, sample_t
from augur.model.passes import cosmos3_painter, cosmos3_physicist, wan_painter, wan_physicist
from augur.model.plan import PlanConfig, full_plan, physicist_loss
from augur.model.wan_two_role import WanAdapters, token_times
from augur.plan_metrics import object_motion_metrics
from augur.utils.grad_sync import sync_and_clip
from augur.utils.schedule import learning_rate_factor

BACKBONES = {'wan': 'wan', 'cosmos3-edge': 'edge'}
DEFAULT_GLOBAL_BATCH = (8, 64)                                            # videos, extra first frames per step (all ranks)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def digest(parameters):
    value = hashlib.sha256()
    for parameter in parameters:
        value.update(parameter.detach().float().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--backbone', required=True, choices=sorted(BACKBONES))
    parser.add_argument('--data', type=Path, required=True, help='dataset root (metadata.jsonl, first frames, rollouts, render meta, depth maps, split)')
    parser.add_argument('--cache', type=Path, required=True, help=f'cache root with {LATENT_DIR}/, {CELLS_DIR}/ and (Wan) {TEXT_DIR}/')
    parser.add_argument('--model', type=Path, required=True, help='diffusers directory of the base model')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--split', default=DEFAULT_SPLIT, help='split file relative to --data')
    parser.add_argument('--steps', type=int, default=7500)
    parser.add_argument('--bs', type=int, default=2, help='videos per rank')
    parser.add_argument('--f0-extra', type=int, default=16, help='extra first frames per rank (physicist only)')
    parser.add_argument('--physical-microbatch', type=int, default=8)
    parser.add_argument('--motion-queries', type=int, default=512)
    parser.add_argument('--identity-queries', type=int, default=2048)
    parser.add_argument('--expected-train', type=int, default=43487, help='refuse to train on a different number of clips (0 = no check)')
    parser.add_argument('--val-every', type=int, default=500)
    parser.add_argument('--ckpt-every', type=int, default=500)
    parser.add_argument('--hash-every', type=int, default=100)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--rank-lora', type=int, default=64)
    parser.add_argument('--warmup', type=int, default=300)
    parser.add_argument('--cool-from', type=int, default=5500)
    parser.add_argument('--cooldown', type=int, default=2000)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--allow-batch-change', action='store_true', help=f'allow a global batch other than {DEFAULT_GLOBAL_BATCH} (videos, first frames)')
    parser.add_argument('--resume', type=Path, help='a ckpt_<step>.pt of this run (inside --out)')
    parser.add_argument('--validation-subset', type=int, default=256)
    args = parser.parse_args()
    args.backend = BACKBONES[args.backbone]
    kind = f'augur-{args.backbone}'
    assert args.validation_subset > 0
    rank, world, local = [int(os.environ.get(name, default)) for name, default in [('RANK', '0'), ('WORLD_SIZE', '1'), ('LOCAL_RANK', '0')]]
    assert (world * args.bs, world * args.f0_extra) == DEFAULT_GLOBAL_BATCH or args.allow_batch_change, \
        f'global batch {(world * args.bs, world * args.f0_extra)} differs from the default {DEFAULT_GLOBAL_BATCH}; pass --allow-batch-change'
    assert 0 < args.steps <= 7500 and args.bs > 0 and args.f0_extra >= 0
    assert args.physical_microbatch > 0 and args.val_every > 0 and args.ckpt_every > 0 and args.hash_every > 0
    if world > 1:
        dist.init_process_group('nccl', timeout=timedelta(minutes=30))
    torch.cuda.set_device(local)
    device = torch.device('cuda', local)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=bool(args.resume))
    if world > 1:
        dist.barrier()

    def log(message):
        if rank == 0:
            print('[augur ' + stamp() + '] ' + message, flush=True)

    rows, train, val, mc, cells, split_raw = select_lists(args.data, args.cache, 0, 0, args.seed, args.split)
    assert not args.expected_train or len(train) == args.expected_train, 'Training-set size differs from --expected-train; refuse silently truncated training'
    H, W, frames, latent_frames = [int(mc[k]) for k in ['height', 'width', 'window_frames', 'F']]
    fps, cell = int(cells['fps']), int(cells['cell'])
    hg, wg = mc['token_grid']
    assert (H, W, frames, fps, cell) == (352, 640, 165, 24, 4)
    config = PlanConfig(H, W, frames, fps, args.motion_queries, args.identity_queries, aggregation="gm")
    log(f'backbone={args.backbone} train={len(train)} val={len(val)} world={world} bs={args.bs} '
        f'f0_extra={args.f0_extra}; full fixed GM grid={frames-1}')
    if args.backend == 'wan':
        from diffusers import WanTransformer3DModel
        tf = WanTransformer3DModel.from_pretrained(args.model, subfolder='transformer', torch_dtype=torch.bfloat16).to(device)
        ext = WanAdapters(tf, args.rank_lora, H // hg, cell, 16, d_emb=16, head_kind='cell').to(device).float()
        planner, painter = wan_physicist, wan_painter
        tokens = None
    else:
        from diffusers import Cosmos3OmniTransformer
        from augur.model.cosmos3_two_role import Cosmos3Adapters, cosmos3_pack, native_velocity
        from augur.data import prompts
        tokens = prompts.prompt_tokens(str(args.model), train + val, args.data, frames, H, W, fps)
        tf = Cosmos3OmniTransformer.from_pretrained(args.model, subfolder='transformer', torch_dtype=torch.bfloat16).to(device)
        ext = Cosmos3Adapters(tf, args.rank_lora, H // hg, cell, 16, d_emb=16, head_kind='cell').to(device).float()
        planner, painter = cosmos3_physicist, cosmos3_painter
    tf.requires_grad_(False)
    tf.eval()
    ext.clock.requires_grad_(False)  # Unused by both passes; kept for checkpoint compatibility.
    paint_parameters = ext.lora_params('v') + list(ext.tr_in.parameters())
    physical_parameters = ext.lora_params('p') + list(ext.head.parameters()) + list(ext.cell_head.parameters())
    assert not {id(p) for p in paint_parameters} & {id(p) for p in physical_parameters}
    assert {id(p) for p in paint_parameters + physical_parameters} == {id(p) for p in ext.parameters() if p.requires_grad}
    if world > 1:
        for p in ext.parameters():
            dist.broadcast(p.data, src=0)
    optim_phys = torch.optim.AdamW(physical_parameters, lr=args.lr, betas=(.9, .99), weight_decay=0)
    optim_paint = torch.optim.AdamW(paint_parameters, lr=args.lr, betas=(.9, .99), weight_decay=0)
    start = 0

    def dataset(ids, first_only=False):
        return AugurDataset(ids, rows, args.cache / LATENT_DIR, args.cache / TEXT_DIR, args.cache / CELLS_DIR,
                            args.data, H, W, args.backend, first_only)

    ds, ds0, dv = dataset(train), dataset(train, True), dataset(val)

    def move(batch):
        return {key: value.to(device) if hasattr(value, 'to') else value for key, value in batch.items()}

    def condition(batch):
        if args.backend == 'wan':
            return batch['txt']
        return [cosmos3_pack(tf, tokens[sid], latent_frames, hg, wg, fps, device) for sid in batch['sid']]

    @torch.no_grad()
    def ground_truth(batch):
        trajectories = []
        for i in range(len(batch['sid'])):
            cam = batch['cam'][i].double()
            matrix = cam[9:21].view(3, 4)
            c = {'K': cam[:9].view(3, 3).float(), 'R': matrix[:, :3].float(), 't': matrix[:, 3].float(),
                 'sx': W / float(cam[21]), 'sy': H / float(cam[22])}
            trajectories.append(C.trajectories(batch['obj'][i], batch['rel0'][i].float(),
                                               batch['pos'][i].to(device).float(), batch['M'][i].to(device).float(), c, float(cam[23])))
        assert all(float(tr[0].abs().max()) == 0 and torch.isfinite(tr).all() for tr in trajectories)
        return trajectories

    @torch.no_grad()
    def interfaces(batch, trajectories):
        stride = (frames - 1) // (latent_frames - 1)
        return torch.stack([R.pack(R.encode_appear(R.render(tr, batch['z0'][i].float()), batch['img'][i].float()), stride)
                            for i, tr in enumerate(trajectories)])

    # The fixed weights act on raw, dimensionally normalised losses exactly once.
    log('fixed_loss_weights=' + json.dumps(asdict(LOSS_WEIGHTS)))
    manifest = {'kind': kind, 'backbone': args.backbone, 'plan_config': asdict(config),
                'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                'started_utc': stamp(), 'split_sha256': hashlib.sha256(split_raw).hexdigest(),
                'train_sids': train, 'val_sids': val, 'loss_weights': asdict(LOSS_WEIGHTS),
                'loss_definitions': LOSS_DEFINITIONS,
                'train_count': len(train), 'val_count': len(val),
                'training_sample_list_sha256': hashlib.sha256(json.dumps(train).encode()).hexdigest(),
                'condition': 'clean appearance transport map',
                'trainable_parameters': {'physics': sum(p.numel() for p in physical_parameters),
                                         'paint': sum(p.numel() for p in paint_parameters)}}
    if rank == 0 and not args.resume:
        (args.out / 'TRAINING_CONTRACT.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')

    it = BatchStream(ds, args.bs, world, rank, args.seed + 11, args.workers, collate)
    it0 = BatchStream(ds0, args.f0_extra, world, rank, args.seed + 29, args.workers, collate) if args.f0_extra else None
    generator = torch.Generator(device=device).manual_seed(args.seed + 1009 * rank)

    def save(step, filename):
        np_state = np.random.get_state()
        local_state = {'torch_cpu': torch.get_rng_state(), 'torch_cuda': torch.cuda.get_rng_state(),
                       'generator': generator.get_state(), 'video_stream': it.state_dict(),
                       'physical_stream': it0.state_dict() if it0 else None,
                       'numpy': [np_state[0], np_state[1].tolist(), *np_state[2:]]}
        rank_states = [None] * world
        if world > 1:
            dist.all_gather_object(rank_states, local_state)
        else:
            rank_states = [local_state]
        if rank != 0:
            return
        state = {'kind': kind, 'backbone': args.backbone, 'step': step, 'plan_config': asdict(config),
                 'contract': manifest, 'ext': {k: v.detach().cpu() for k, v in ext.state_dict().items()},
                 'optim_phys': optim_phys.state_dict(), 'optim_paint': optim_paint.state_dict(),
                 'rank_states': rank_states, 'initial_parameter_hash': initial_hash,
                 'native_painter_relative_error': relative}
        temporary = args.out / ('.' + filename + '.partial')
        torch.save(state, temporary)
        os.replace(temporary, args.out / filename)
        pointer = args.out / 'LATEST_CHECKPOINT.json'
        temporary_pointer = pointer.with_suffix('.partial')
        temporary_pointer.write_text(json.dumps({'step': step, 'filename': filename, 'bytes': (args.out / filename).stat().st_size}) + '\n')
        os.replace(temporary_pointer, pointer)
        log(f'checkpoint step={step} path={args.out / filename}')

    @torch.no_grad()
    def validate(step):
        ext.eval()
        observations = []
        count = len(dv) if step == args.steps else min(args.validation_subset, len(dv))
        for index in range(rank, count, world):
            b = move(collate([dv[index]]))
            cond = condition(b)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                hidden = planner(tf, ext, b['vid'][:, :, :1], cond)
            # Full-grid planning, then frame slicing (the same operator as at inference).
            plans, depth = full_plan(ext, hidden, b['img'], config, hg, wg)
            gt = ground_truth(b)[0]
            obj = b['obj'][0]
            scene = {'sid': b['sid'][0], 'objects': [], 'predicted_depth_positive': float((depth > 0).float().mean())}
            for label in torch.unique(obj[obj >= 0]).tolist():
                mask = obj == label
                scene['objects'].append({'object': label, **object_motion_metrics(gt, plans[0], mask)})
            observations.append(scene)
        gathered = [None] * world
        if world > 1:
            dist.all_gather_object(gathered, observations)
        else:
            gathered = [observations]
        if rank == 0:
            result = {'step': step, 'utc': stamp(), 'scope': 'plan diagnostics on validation clips; all visible objects',
                      'movement_rule': 'max over time of median point displacement norm >5px at640x352',
                      'direction_rule': 'max median displacement vector cosine>0.5; rotation-only objects have undefined translation direction',
                      'full_fixed_time_grid': True, 'validation_count': count,
                      'validation_selection': 'fixed prefix of the shuffled validation list; final step uses the full split',
                      'scenes': [s for part in gathered for s in part]}
            (args.out / f'val_{step}.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
            log(f'validation step={step} scenes={len(result["scenes"])}')
        ext.train()

    ext.train()
    # Zero-adapter self-check: the routed painter must reproduce the native forward. A separate
    # unopened dataset avoids consuming a training batch and pickling open memmaps into workers.
    native_data = dataset(train[:args.bs])
    first_batch = move(collate([native_data[i] for i in range(args.bs)]))
    cond = condition(first_batch)
    times = torch.full((args.bs,), .6, device=device)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        zeros = first_batch['vid'].clone()
        zeros[:, :, 1:] = torch.randn(zeros[:, :, 1:].shape, device=device)
        native = (tf(hidden_states=zeros, timestep=token_times(times, latent_frames, hg, wg),
                     encoder_hidden_states=cond, return_dict=False)[0][:, :, 1:] if args.backend == 'wan'
                  else torch.cat([native_velocity(tf, zeros[i:i+1], times[i:i+1], cond[i]) for i in range(args.bs)]))
        routed = painter(tf, ext, zeros, None, times, cond)
        relative = float((routed.float() - native.float()).square().mean().sqrt() / native.float().square().mean().sqrt().clamp_min(1e-8))
    assert relative < .05, f'Native painter recovery failed: {relative}'
    log(f'native_painter_zero_adapter_relative_error={relative:.7f}')
    del zeros, native, routed, first_batch, cond, native_data
    torch.cuda.empty_cache()
    log_file = (args.out / 'train_log.jsonl').open('a', buffering=1) if rank == 0 else None
    initial_hash = digest(ext.parameters()) if rank == 0 else None
    if args.resume:
        checkpoint_path = args.resume
        assert checkpoint_path.parent.resolve() == args.out.resolve(), '--resume must point to a checkpoint of this run (inside --out)'
        state = torch.load(checkpoint_path,map_location='cpu',weights_only=True,mmap=True)
        assert state['kind'] == kind
        assert state['contract']['train_sids'] == train
        assert state['plan_config'] == asdict(config) and state['contract']['val_sids'] == val
        assert state['contract']['loss_weights'] == asdict(LOSS_WEIGHTS)
        for name in ['steps','bs','f0_extra','lr','warmup','cool_from','cooldown','seed','rank_lora','physical_microbatch',
                     'motion_queries','identity_queries']:
            assert state['contract']['args'][name] == getattr(args,name), name
        ext.load_state_dict(state['ext'], strict=True)
        optim_phys.load_state_dict(state['optim_phys'])
        optim_paint.load_state_dict(state['optim_paint'])
        assert len(state['rank_states']) == world
        rng = state['rank_states'][rank]
        it.load_state_dict(rng['video_stream'])
        if it0:
            it0.load_state_dict(rng['physical_stream'])
        torch.set_rng_state(rng['torch_cpu'])
        torch.cuda.set_rng_state(rng['torch_cuda'])
        generator.set_state(rng['generator'])
        n = rng['numpy']
        np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3], n[4]))
        start = int(state['step'])
        assert 0 < start < args.steps
        initial_hash = state['initial_parameter_hash']
        del state, rng
        log(f'resumed both optimizers, rank RNGs and data streams at step={start}')
    elif rank == 0:
        assert not list(args.out.glob('ckpt_*.pt')), 'output directory already holds checkpoints; use --resume'
    manifest['training_start_step'] = start
    if rank == 0 and not args.resume:
        (args.out / 'TRAINING_CONTRACT.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    start_time = time.monotonic()
    for step in range(start + 1, args.steps + 1):
        video_batch = move(next(it))
        video_condition = condition(video_batch)
        video_gt = None
        physical_batch = video_batch
        physical_batches = [physical_batch]
        if it0 is not None:
            physical_batches.append(move(next(it0)))
        factor = learning_rate_factor(step, args.warmup, args.cool_from, args.cooldown)
        for optimizer in [optim_phys, optim_paint]:
            for group in optimizer.param_groups:
                group['lr'] = args.lr * factor
        optim_phys.zero_grad(set_to_none=True)
        optim_paint.zero_grad(set_to_none=True)
        parts, coverage = [], []
        # Physicist: the videos of this step and the extra first frames, in microbatches.
        for b in (chunk for batch in physical_batches for chunk in split_batch(batch, args.physical_microbatch)):
            same_video = b['sid'] == video_batch['sid']
            with torch.autocast('cuda', dtype=torch.bfloat16):
                hidden = planner(tf, ext, b['vid'][:, :, :1], video_condition if same_video else condition(b))
            trajectories = ground_truth(b)
            if same_video:
                video_gt = trajectories
            losses = physicist_loss(ext, hidden, b['img'], trajectories, b['obj'], b['z0'], b['depth_valid'],
                                    config, hg, wg, generator)
            count = len(b['sid'])
            total_count = args.bs + args.f0_extra
            total = physical_total(losses) * count / total_count
            assert torch.isfinite(total), 'Non-finite physical loss'
            total.backward()
            parts.append({name: float(losses[name]) * count / total_count for name in ['motion', 'identity', 'depth']})
            coverage.append(losses['depth_valid_fraction'] * count / total_count)
            del hidden, losses, total, trajectories
        assert all(p.grad is None for p in paint_parameters), 'Physics loss leaked into paint parameters'
        grad_physics = sync_and_clip(physical_parameters, {'lora': ext.lora_params('p'),
                                                         'trajectory_head': list(ext.head.parameters()),
                                                         'cell_head': list(ext.cell_head.parameters())})
        optim_phys.step()
        optim_phys.zero_grad(set_to_none=True)
        gt = video_gt if video_gt is not None else ground_truth(video_batch)
        appearance = interfaces(video_batch, gt)
        # Painter: flow matching on the videos, first latent frame clean.
        t = sample_t(args.bs, device, generator)
        clean = video_batch['vid'].float()
        noise = torch.randn(clean.shape, device=device, generator=generator)
        noisy = clean * (1 - t[:, None, None, None, None]) + noise * t[:, None, None, None, None]
        noisy[:, :, :1] = clean[:, :, :1]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            velocity = painter(tf, ext, noisy.to(torch.bfloat16), appearance, t, video_condition)
        video_loss = flow_matching_loss(velocity, (noise - clean)[:, :, 1:])
        assert torch.isfinite(video_loss), 'Non-finite FM loss'
        (LOSS_WEIGHTS.FM * video_loss).backward()
        assert all(p.grad is None for p in physical_parameters), 'FM loss leaked into physics parameters'
        grad_paint = sync_and_clip(paint_parameters, {'lora': ext.lora_params('v'),
                                                     'interface': list(ext.tr_in.parameters())})
        optim_paint.step()
        optim_paint.zero_grad(set_to_none=True)
        if rank == 0:
            record = {'step': step, 'utc': stamp(),
                      **logged_losses({name: sum(row[name] for row in parts) for name in ['motion', 'identity', 'depth']}, float(video_loss)),
                      'grad_physics': grad_physics, 'grad_paint': grad_paint,
                      'lr': args.lr * factor, 'video_stream': it.state_dict(),
                      'physical_stream': it0.state_dict() if it0 else None,
                      'total_training_candidates': len(train),
                      'global_video_presentations': step * world * args.bs,
                      'global_physical_presentations': step * world * (args.bs + args.f0_extra),
                      'depth_valid_fraction': sum(coverage),
                      'seconds_per_step': (time.monotonic() - start_time) / (step - start),
                      'peak_memory_GB': torch.cuda.max_memory_allocated() / 1e9}
            log_file.write(json.dumps(record) + '\n')
            if step <= 20 or step % 10 == 0:
                log(json.dumps(record))
        del velocity, video_loss, appearance, gt, clean, noise, noisy, video_batch, physical_batch, physical_batches, b, video_gt, video_condition
        if step == start + 10 or step % args.hash_every == 0 or step == args.steps:
            hashes = [None] * world
            checksum = digest(ext.parameters())
            if world > 1:
                dist.all_gather_object(hashes, checksum)
            else:
                hashes = [checksum]
            assert len(set(hashes)) == 1, 'Rank parameters diverged'
            log(f'rank_parameter_hashes_equal step={step} sha256={checksum}')
        if args.val_every and (step % args.val_every == 0 or step == args.steps):
            validate(step)
        if step != args.steps and (step in (20, 100, start + 20) or step % args.ckpt_every == 0):
            save(step, f'ckpt_{step}.pt')
    save(args.steps, 'ckpt_final.pt')
    if rank == 0:
        final_hash = digest(ext.parameters())
        assert final_hash != initial_hash
        receipt = {'completed_steps': args.steps, 'utc': stamp(), 'world_size': world, 'kind': kind,
                   'native_painter_relative_error': relative, 'all_rank_hashes_equal': True,
                   'physics_and_paint_gradient_isolation': True}
        (args.out / 'COMPLETED.json').write_text(json.dumps(receipt, indent=2) + '\n')
        log('completed ' + json.dumps(receipt))
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
