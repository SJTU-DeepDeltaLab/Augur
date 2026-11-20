"""FP32 gradient averaging with bounded buckets and independent clipping groups.

Replaces DDP because the frozen base model is shared by both roles. The parameter
and group ordering must be identical on every rank. Semantics equal a per-tensor
all-reduce (SUM / world, missing local gradients count as zeros) followed by
``clip_grad_norm_(group, 1.0)`` per group, without one host synchronisation and one
collective per tensor.
"""
from collections.abc import Mapping, Sequence

import torch
import torch.distributed as dist


DEFAULT_BUCKET_BYTES = 25 * 1024 * 1024


def _global_finite(value, distributed):
    flag = value.to(dtype=torch.int32)
    if distributed:
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item())


def _buckets(parameters, byte_limit):
    current, size = [], 0
    for parameter in parameters:
        count = parameter.numel() * parameter.element_size()
        if current and size + count > byte_limit:
            yield current
            current, size = [], 0
        current.append(parameter)
        size += count
    if current:
        yield current


@torch.no_grad()
def sync_and_clip(parameters: Sequence[torch.nn.Parameter],
                  groups: Mapping[str, Sequence[torch.nn.Parameter]], *,
                  bucket_bytes: int = DEFAULT_BUCKET_BYTES) -> dict[str, float]:
    """Average gradients globally, clip each original group to 1, return norms.

    Only dense FP32 parameters on one device are supported, matching this
    trainer's extension parameters.  At world size > 1, absent local gradients
    contribute zeros even when other ranks have gradients.  At world size 1,
    absent gradients remain None.

    Buckets may exceed the requested cap only for an individual larger tensor.
    Packing uses one temporary bucket, not a second full-model gradient copy.
    All ranks reject nonfinite gradients before reducing or mutating gradients.
    """
    parameters = list(parameters)
    groups = {name: list(values) for name, values in groups.items()}
    if not parameters or bucket_bytes <= 0:
        raise ValueError('Nonempty parameters and positive bucket_bytes required')
    ids = [id(p) for p in parameters]
    grouped_ids = [id(p) for values in groups.values() for p in values]
    if len(set(ids)) != len(ids) or len(set(grouped_ids)) != len(grouped_ids) or set(ids) != set(grouped_ids):
        raise ValueError('Clipping groups must partition the parameters exactly once')
    device = parameters[0].device
    if any(p.device != device or p.dtype != torch.float32 for p in parameters):
        raise ValueError('All gradient parameters must be FP32 on one device')
    gradients = [p.grad for p in parameters if p.grad is not None]
    if any(g.is_sparse or g.layout != torch.strided for g in gradients):
        raise ValueError('Sparse/non-strided gradients are unsupported')
    distributed = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    world = dist.get_world_size() if distributed else 1

    # Infinity norms cannot overflow for finite FP32 elements.  Foreach kernels
    # inspect all values, and only the combined flag crosses to the CPU.
    if gradients:
        maxima = torch.stack(torch._foreach_norm(gradients, float('inf')))
        finite = torch.isfinite(maxima).all()
    else:
        finite = torch.ones((), dtype=torch.bool, device=device)
    if not _global_finite(finite, distributed):
        raise FloatingPointError('Non-finite gradients; stop before optimizer step')

    if distributed:
        for bucket in _buckets(parameters, bucket_bytes):
            for parameter in bucket:
                if parameter.grad is None:
                    parameter.grad = torch.zeros_like(parameter)
            flat = torch.cat([parameter.grad.reshape(-1) for parameter in bucket])
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
            flat.div_(world)
            offset = 0
            views = []
            for parameter in bucket:
                count = parameter.numel()
                views.append(flat[offset:offset + count].view_as(parameter))
                offset += count
            torch._foreach_copy_([parameter.grad for parameter in bucket], views)
            del views, flat

    # Match clip_grad_norm_'s per-tensor L2 norms and outer L2 norm exactly;
    # no global norm may replace these independent model-role/head groups.
    norms = []
    group_gradients = []
    for values in groups.values():
        gs = [p.grad for p in values if p.grad is not None]
        group_gradients.append(gs)
        norms.append(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(gs, 2)), 2)
                     if gs else torch.zeros((), device=device))
    stacked_norms = torch.stack(norms)
    if not _global_finite(torch.isfinite(stacked_norms).all(), distributed):
        raise FloatingPointError('Non-finite gradient norm; stop before optimizer step')
    for gs, norm in zip(group_gradients, norms):
        if gs:
            coefficient = (1. / (norm + 1e-6)).clamp(max=1.)
            torch._foreach_mul_(gs, coefficient)
    return dict(zip(groups, stacked_norms.tolist()))
