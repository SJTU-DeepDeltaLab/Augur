"""The plan: physicist losses (training) and the full plan (inference), with one aggregation operator.

Training and inference use the predicted identity codes, all key cells and the same fixed
grid of future frames (frames 1 .. frames-1 at ``fps``); queries are sub-sampled only for
the loss. Losses: ``motion`` (plan regression), ``identity`` (grouping) and ``depth``
(first-frame depth).
"""
from dataclasses import dataclass
import torch
from torch.utils.checkpoint import checkpoint

from augur.model.heads import cell_positions, split_proposals
from augur.model.consensus import consensus_gm
from augur.losses import group_half_queries, group_half_mean, norm_traj
from augur.model.passes import anchored_proposals
from augur.model.identity_kl import grouping_kl_streaming


@dataclass(frozen=True)
class PlanConfig:
    """Geometry and loss sampling of the plan (``aggregation`` is always "gm"; kept for checkpoint compatibility)."""

    height: int
    width: int
    frames: int
    fps: int
    motion_queries: int = 64
    identity_queries: int = 256
    loss_times: int = 32
    gm_chunk: int = 256
    cell: int = 4
    aggregation: str = "gm"


def fixed_times(config, batch, device):
    """The fixed future-frame grid (batch, frames-1) in seconds."""
    return (torch.arange(1, config.frames, device=device).float() / config.fps)[None].expand(batch, -1)


def predictions(ext, hidden, images, config, hg, wg):
    """Identity codes (B,16,Hc,Wc), depth (B,Hc,Wc) and anchored proposals (B,K,Hc,Wc,9), all fp32."""
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=hidden.is_cuda):
        identity, depth, features = ext.cell_head(images, hidden, hg, wg, want_feat=True)
        proposals = anchored_proposals(ext, hidden, fixed_times(config, hidden.shape[0], hidden.device), features, hg, wg)
    return identity.float(), depth.float(), proposals.float()


def aggregate(D, J, identity, positions, queries=None, chunk=256, mode="gm"):
    """Consensus of the proposals: (K,S,3) Delta, (K,S,3,2) J, (S,d) codes, (S,2) positions -> (K,Q,3)."""
    assert mode == "gm"
    # Retain all key cells and the complete time grid. Reduced queries change
    # the sampled loss, not the per-query deployment operation.
    return consensus_gm(D, J, identity, positions, iters=5, eps=1e-4, q_idx=queries, chunk=chunk)


def physicist_loss(ext, hidden, images, trajectories, objects, depths, depth_valid,
                  config, hg, wg, generator):
    """L_plan (``motion``), L_grp (``identity``) and L_z (``depth``) of a batch of first frames, unweighted.

    All losses are averaged with balanced weights (half background, half objects, objects
    equal). L_plan compares the consensus of ``motion_queries`` sampled cells (each pooling
    all cells and all frames) with the simulated motion on ``loss_times`` sampled frames.
    L_grp is the grouping KL of ``identity_queries`` sampled cells divided by its value when
    all codes coincide, averaged in the same balanced way. L_z uses only reliable depth.
    """
    identity, predicted_depth, output = predictions(ext, hidden, images, config, hg, wg)
    Hc, Wc = config.height // config.cell, config.width // config.cell
    S, K = Hc * Wc, config.frames - 1
    positions = cell_positions(Hc, Wc, hidden.device).reshape(S, 2)
    motion, grouping, depth_losses, coverage = [], [], [], []
    for b in range(hidden.shape[0]):
        gid = (objects[b].long() + 1).flatten()
        e = identity[b].flatten(1).T.contiguous()
        D, J = split_proposals(output[b])
        q = group_half_queries(gid, config.motion_queries, generator)
        # Bind each sample's positions and queries as arguments. Recompute
        # never captures a late-bound loop variable from a later sample.
        def operation(d, j, emb, p, qi):
            return aggregate(d, j, emb, p, qi, config.gm_chunk, config.aggregation)
        pooled = checkpoint(operation, D.reshape(K, S, 3), J.reshape(K, S, 3, 2), e, positions, q,
                            use_reentrant=False)
        times = torch.randperm(K, device=hidden.device, generator=generator)[:config.loss_times]
        target = norm_traj(trajectories[b][1:], config.height, config.width).reshape(K, S, 3)
        error = (pooled[times] - target[times][:, q]).abs().mean(dim=(0, 2))
        motion.append(group_half_mean(error, gid[q]))
        qi = group_half_queries(gid, config.identity_queries, generator)
        group_counts = torch.bincount(gid).float()
        baseline = group_half_mean((S / group_counts[gid[qi]]).log(), gid[qi]).clamp_min(1e-8)
        grouping.append(group_half_mean(grouping_kl_streaming(e[qi], e, gid[qi], gid), gid[qi]) / baseline)
        valid = depth_valid[b].bool() & torch.isfinite(depths[b]) & (depths[b] > 0)
        if valid.any():
            err = (predicted_depth[b][valid] - depths[b][valid]).abs()
            depth_losses.append(group_half_mean(err, gid.reshape(Hc, Wc)[valid]))
        else:
            depth_losses.append(predicted_depth[b].sum() * 0)
        coverage.append(float(valid.float().mean()))
    # Normalize identity KL by the zero-identity baseline on this batch's
    # actual query distribution, so arbitrary group area does not set scale.
    return {'motion': torch.stack(motion).mean(), 'identity': torch.stack(grouping).mean(),
            'depth': torch.stack(depth_losses).mean(), 'depth_valid_fraction': sum(coverage) / len(coverage)}


@torch.no_grad()
def full_plan(ext, hidden, images, config, hg, wg):
    """Inference plan: list of (frames, Hc, Wc, 3) plans in pixels / pixels / z_ref (frame 0 = 0), and depth."""
    identity, depth, output = predictions(ext, hidden, images, config, hg, wg)
    Hc, Wc = config.height // config.cell, config.width // config.cell
    S, K = Hc * Wc, config.frames - 1
    positions = cell_positions(Hc, Wc, hidden.device).reshape(S, 2)
    plans = []
    for b in range(hidden.shape[0]):
        D, J = split_proposals(output[b])
        pooled = aggregate(D.reshape(K, S, 3), J.reshape(K, S, 3, 2),
                           identity[b].flatten(1).T.contiguous(), positions, chunk=config.gm_chunk, mode=config.aggregation)
        plans.append(torch.cat([torch.zeros(1, S, 3, device=hidden.device), pooled], 0).reshape(config.frames, Hc, Wc, 3)
                     * torch.tensor([config.width, config.height, 1.], device=hidden.device))
    return plans, depth
