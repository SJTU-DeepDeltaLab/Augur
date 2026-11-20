"""Fixed loss weights, the painter's flow-matching loss and the balanced averaging helpers of the
physicist losses.

Weights: ``motion`` (plan regression) 40, ``identity`` (grouping) 1, ``depth`` (first-frame
depth) 10, ``FM`` (flow matching) 1. The weights act once on raw, dimensionally normalised
losses; no amplitude calibration on training data.
"""
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class FixedLossWeights:
    motion: float = 40.0
    identity: float = 1.0
    depth: float = 10.0
    FM: float = 1.0


LOSS_WEIGHTS = FixedLossWeights()
LOSS_DEFINITIONS = {
    'motion': 'object/background-balanced L1 after full predicted-identity GM; units (du/W,dv/H,dz/zref); no train-amplitude division',
    'identity': 'object/background-balanced KL divided by the scene analytic collapsed-identity baseline; not unnormalized KL',
    'depth': 'reliable-valid-mask object/background-balanced L1 in z/zref; no train-amplitude division',
    'FM': 'mean squared flow-matching error on independent Painter parameters',
}


def physical_total(losses):
    """Apply each physical coefficient exactly once, before microbatch averaging."""
    return sum(getattr(LOSS_WEIGHTS, key) * losses[key] for key in ('motion', 'identity', 'depth'))


def logged_losses(raw_losses, fm):
    """Record both raw units and actual weighted contributions unambiguously."""
    value = dict(raw_losses)
    value['FM'] = fm
    for key, weight in asdict(LOSS_WEIGHTS).items():
        value['weighted_' + key] = value[key] * weight
    value['physical_total'] = sum(value['weighted_' + key] for key in ('motion', 'identity', 'depth'))
    return value


T_MIN = 0.02                                                              # smallest flow-matching time


def sample_t(n: int, dev, gen):
    """Flow-matching times t ~ U(T_MIN, 1), one per video."""
    import torch
    return torch.rand(n, device=dev, generator=gen) * (1 - T_MIN) + T_MIN


def flow_matching_loss(velocity, target):
    """Mean squared flow-matching error of the painter (fp32)."""
    return (velocity.float() - target.float()).square().mean()


def norm_traj(traj, H: int, W: int):
    """(...,3) pixels / pixels / z_ref -> regression units (du / W, dv / H, dz)."""
    import torch
    return traj * torch.tensor([1.0 / W, 1.0 / H, 1.0], device=traj.device, dtype=traj.dtype)


def group_l1(pred: "torch.Tensor", tgt: "torch.Tensor", obj: "torch.Tensor") -> "torch.Tensor":  # noqa: F821
    """L1 over (K_t,Hc,Wc,3): averaged inside each object group (background is one group), then groups equally (cache statistics only)."""
    import torch
    e = (pred - tgt).abs().mean(dim=(0, 3))                                # (Hc,Wc)
    g = (obj.long() + 1).flatten()
    ng = int(g.max()) + 1
    s = torch.zeros(ng, device=e.device, dtype=e.dtype).index_add_(0, g, e.flatten())
    c = torch.zeros(ng, device=e.device, dtype=e.dtype).index_add_(0, g, torch.ones_like(e.flatten()))
    ok = c > 0
    return (s[ok] / c[ok]).mean()


def group_half_queries(gid, n_q: int, gen):
    """Balanced query sampling: n_q // 2 background cells (group 0) without replacement; the other half
    split equally over the objects (at most (n_q // 2) // n_objects per object, at least 1).
    gid (S,) ground-truth group ids -> sampled indices (Q,).
    """
    import torch
    bg = torch.nonzero(gid == 0).flatten()
    qs = [bg[torch.randperm(bg.numel(), generator=gen, device=bg.device)[: n_q // 2]]]
    ks = [k for k in torch.unique(gid).tolist() if k > 0]
    for k in ks:
        ck = torch.nonzero(gid == k).flatten()
        qs.append(ck[torch.randperm(ck.numel(), generator=gen, device=ck.device)[: max(1, (n_q // 2) // len(ks))]])
    return torch.cat(qs)


def group_half_mean(v, g):
    """v (Q,) values, g (Q,) group ids -> half background + half objects (objects equal); one part alone if the other is absent."""
    import torch
    bg = v[g == 0]
    objs = [v[g == k].mean() for k in torch.unique(g).tolist() if k > 0]
    parts = ([bg.mean()] if bg.numel() else []) + ([torch.stack(objs).mean()] if objs else [])
    return sum(parts) / len(parts)
