"""Role-selected LoRA pairs on frozen linear layers.

A ``LoRAPair`` holds two private adapters for one frozen ``nn.Linear``: ``p`` (physicist) and
``v`` (painter). ``y = W x + (alpha / r) * B_e A_e x`` for the selected role ``e``; A is
initialised with Kaiming-uniform (a = sqrt(5)), B with zeros, so both roles start as the
frozen base layer. Adapter weights are fp32; inputs are cast to fp32 for the low-rank path
and the result is cast back to the base output dtype.
"""
from __future__ import annotations

import math

import torch
from torch import nn


def _get(mod: nn.Module, name: str) -> nn.Module:
    for part in name.split("."):
        mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
    return mod


class LoRAPair(nn.Module):
    """Two adapters (roles "p" and "v") for one frozen base linear layer; call as ``pair(base, x, role)``."""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.r, self.scale = r, alpha / r
        for e in ("p", "v"):
            A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=base.weight.device))
            nn.init.kaiming_uniform_(A, a=math.sqrt(5))
            setattr(self, f"A{e}", A)
            setattr(self, f"B{e}", nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=base.weight.device)))

    def __call__(self, base: nn.Linear, x: torch.Tensor, e: str) -> torch.Tensor:
        y = base(x)
        A, B = getattr(self, f"A{e}"), getattr(self, f"B{e}")
        d = (x.to(A.dtype) @ A.t()) @ B.t()
        return y + (d * self.scale).to(y.dtype)
