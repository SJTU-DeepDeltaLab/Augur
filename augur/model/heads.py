"""The two physicist heads (backbone independent).

* ``CellHead`` reads the preprocessed first frame (same preprocessing as the pipeline, values
  in [-1, 1]), the last-layer first-frame tokens and sinusoidal cell coordinates, and
  predicts per 4 x 4-pixel cell an identity code e (d_emb = 16) and a first-frame depth
  z0 / z_ref (no grouping is imposed on depth). Its depth output is zero-initialised (z = 1).
* ``TrajectoryHead`` maps each token's last-layer state plus sinusoidal time features to a
  hidden vector, spreads it over the g x g cells of the token, adds a projection of the cell
  head's mixed feature (detached: the motion losses do not train the grouping features) and
  outputs 9 numbers per cell and time: Delta (3) and J (3 x 2). Its output layer is
  zero-initialised (everything starts at rest).

Units: Delta = (du / W, dv / H, dz / z_ref); cell positions p = (u / W, v / H).
"""
from __future__ import annotations

import math

import torch
from torch import nn


class TrajectoryHead(nn.Module):
    """Per-cell trajectory head: Delta(tau) and J(tau) for every cell and time.

    The cell layer runs under activation checkpointing in training so memory does not grow with
    cells x times.
    """

    def __init__(self, dim: int, g: int, c_cell: int, hid: int = 1024, hc: int = 256, nfreq: int = 12, fmin: float = 0.05, fmax: float = 6.0):
        super().__init__()
        self.g = g
        self.ln = nn.LayerNorm(dim)
        self.wh = nn.Linear(dim, hid)
        self.wt = nn.Linear(2 * nfreq + 1, hid, bias=False)
        self.l2 = nn.Linear(hid, hid)
        self.pt = nn.Linear(hid, hc)
        self.pc = nn.Conv2d(c_cell, hc, 1)
        self.out = nn.Linear(hc, 9)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.register_buffer("freqs", 2 * math.pi * torch.logspace(math.log10(fmin), math.log10(fmax), nfreq), persistent=False)

    def _cells(self, x: torch.Tensor, fc: torch.Tensor, hg: int, wg: int) -> torch.Tensor:
        B, n0, K, hc = x.shape
        g = self.g
        x = x.view(B, hg, 1, wg, 1, K, hc).expand(B, hg, g, wg, g, K, hc).reshape(B, hg * g, wg * g, K, hc).permute(0, 3, 1, 2, 4)
        return self.out(nn.functional.gelu(x + fc))

    def forward(self, h0: torch.Tensor, tau: torch.Tensor, fcell: torch.Tensor, hg: int, wg: int) -> torch.Tensor:
        """h0 (B,n0,dim), tau (B,K) seconds, fcell (B,c_cell,Hc,Wc) -> (B,K,Hc,Wc,9)."""
        a = self.wh(self.ln(h0.float()))
        ph = tau.float()[..., None] * self.freqs
        b = self.wt(torch.cat([torch.sin(ph), torch.cos(ph), tau.float()[..., None]], -1))
        x = nn.functional.gelu(a[:, :, None] + b[:, None])
        x = self.pt(nn.functional.gelu(self.l2(x)))                       # (B,n0,K,hc)
        fc = self.pc(fcell.detach().float()).permute(0, 2, 3, 1)[:, None]  # (B,1,Hc,Wc,hc)
        if self.training and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(self._cells, x, fc, hg, wg, use_reentrant=False)
        return self._cells(x, fc, hg, wg)


class CellHead(nn.Module):
    """First frame (B,3,H,W) + last-layer tokens (B,n0,dim) + cell coordinates -> identity codes and depth.

    The image is patchified with stride = cell; token features are spread to the cells of each
    token; coordinates use sinusoidal features (a coordinate encoding, not a physical constant).
    """

    def __init__(self, dim: int, g: int, cell: int, d_emb: int = 16, c: int = 128, c_tok: int = 32, nfreq: int = 6):
        super().__init__()
        self.g, self.c_tok = g, c_tok
        self.stem = nn.Sequential(nn.Conv2d(3, 64, cell, stride=cell), nn.GELU(), nn.Conv2d(64, 64, 3, padding=1), nn.GELU())
        self.tok = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, g * g * c_tok))
        self.register_buffer("freqs", math.pi * 2.0 ** torch.arange(nfreq, dtype=torch.float32), persistent=False)
        self.mix = nn.Sequential(nn.Conv2d(64 + c_tok + 4 * nfreq, c, 3, padding=1), nn.GELU(), nn.Conv2d(c, c, 3, padding=1), nn.GELU())
        self.emb = nn.Conv2d(c, d_emb, 1)
        self.zout = nn.Conv2d(c, 1, 1)
        nn.init.zeros_(self.zout.weight)
        nn.init.zeros_(self.zout.bias)

    def forward(self, img: torch.Tensor, h0: torch.Tensor, hg: int, wg: int, want_feat: bool = False):
        """-> (identity codes e (B,d,Hc,Wc), depth z0 (B,Hc,Wc)); with ``want_feat`` also the mixed feature f (B,c,Hc,Wc)."""
        B = img.shape[0]
        fs = self.stem(img.float())                                       # (B,64,Hc,Wc)
        Hc, Wc = fs.shape[-2:]
        g = self.g
        if (Hc, Wc) != (hg * g, wg * g):
            raise ValueError(f"cell grid {Hc}x{Wc} of the image does not match the token grid {hg}x{wg}x{g}")
        ft = self.tok(h0.float()).view(B, hg, wg, g, g, self.c_tok).permute(0, 5, 1, 3, 2, 4).reshape(B, self.c_tok, Hc, Wc)
        p = cell_positions(Hc, Wc, img.device)
        ph = p[..., None] * self.freqs                                    # (Hc,Wc,2,nf)
        ff = torch.cat([torch.sin(ph), torch.cos(ph)], -1).flatten(2).permute(2, 0, 1)[None].expand(B, -1, -1, -1)
        f = self.mix(torch.cat([fs, ft, ff], 1))
        if want_feat:
            return self.emb(f), 1.0 + self.zout(f)[:, 0], f
        return self.emb(f), 1.0 + self.zout(f)[:, 0]


def cell_proposals(ext, h0: torch.Tensor, tau: torch.Tensor, fcell: torch.Tensor | None, hg: int, wg: int) -> torch.Tensor:
    """Per-cell proposals: h0 (B,n0,dim), tau (B,K) seconds, fcell = third output of ``CellHead(..., want_feat=True)`` -> (B,K,Hc,Wc,9)."""
    if ext.head_kind != "cell":
        raise ValueError(f"only head_kind='cell' is supported, got {ext.head_kind}")
    if fcell is None:
        raise ValueError("the trajectory head needs the cell features fcell (third output of CellHead(..., want_feat=True))")
    return ext.head(h0, tau, fcell, hg, wg)


def cell_positions(Hc: int, Wc: int, dev) -> torch.Tensor:
    """(Hc,Wc,2): cell centres (u / W, v / H), the units of Delta."""
    yy, xx = torch.meshgrid(torch.arange(Hc, device=dev, dtype=torch.float32), torch.arange(Wc, device=dev, dtype=torch.float32), indexing="ij")
    return torch.stack([(xx + 0.5) / Wc, (yy + 0.5) / Hc], -1)


def split_proposals(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(...,9) -> Delta (...,3), J (...,3,2)."""
    return x[..., :3], x[..., 3:].unflatten(-1, (3, 2))
