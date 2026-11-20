"""The parameter-free renderer R: plan (Lagrangian) -> transport map (Eulerian).

At every frame each cell is moved from its centre by its planned image displacement into
the cell that contains its new position; when several cells land in the same target cell
the one closest to the camera (z0 + dz) wins; a target cell that receives no cell is newly
revealed. The appearance map stores, for every cell and frame, the first-frame colour of
the content that now occupies it (``encode_appear``); four consecutive frames are then
stacked along the channels (``pack``) to align the map with the latent frames.

Training uses the simulated plan and inference the predicted plan, with the same renderer.
"""
from __future__ import annotations

import torch

from augur.geometry.cells import CELL


def render(traj: torch.Tensor, z0: torch.Tensor, cell: int = CELL) -> dict:
    """Plan (T,Hc,Wc,3) -> transport map dict.

    ``D`` (T,Hc,Wc,2): first-frame position of the content now in this cell minus its current
    position (= minus the displacement, pixels); ``dz`` (T,Hc,Wc); ``rev`` (T,Hc,Wc) bool.
    Each cell starts at its own centre; collisions keep the smallest current depth
    (z0 + dz); cells that receive nothing are revealed.
    """
    T, Hc, Wc, _ = traj.shape
    dev = traj.device
    S = Hc * Wc
    cu = ((torch.arange(Wc, device=dev, dtype=traj.dtype) + 0.5) * cell)[None, :].expand(Hc, Wc).reshape(S)
    cv = ((torch.arange(Hc, device=dev, dtype=traj.dtype) + 0.5) * cell)[:, None].expand(Hc, Wc).reshape(S)
    tr = traj.reshape(T, S, 3)
    col = torch.floor((cu[None] + tr[..., 0]) / cell).long()
    row = torch.floor((cv[None] + tr[..., 1]) / cell).long()
    ok = (col >= 0) & (col < Wc) & (row >= 0) & (row < Hc)
    zt = z0.reshape(1, S).to(traj.dtype) + tr[..., 2]
    key = (torch.arange(T, device=dev)[:, None] * S + row.clamp(0, Hc - 1) * Wc + col.clamp(0, Wc - 1))
    k_ok, z_ok = key[ok], zt[ok]
    zmin = torch.full((T * S,), float("inf"), device=dev, dtype=traj.dtype).scatter_reduce(0, k_ok, z_ok, "amin", include_self=True)
    win = ok & (zt <= zmin[key])
    sidx = torch.arange(S, device=dev)[None].expand(T, S)
    who = torch.full((T * S,), -1, device=dev, dtype=torch.long).scatter_reduce(0, key[win], sidx[win], "amax", include_self=True)
    occ = who >= 0
    tsel = torch.arange(T * S, device=dev) // S
    src = tr[tsel.clamp_max(T - 1), who.clamp_min(0)]
    src = torch.where(occ[:, None], src, torch.zeros_like(src))
    return {"D": (-src[:, :2]).view(T, Hc, Wc, 2), "dz": src[:, 2].view(T, Hc, Wc), "rev": (~occ).view(T, Hc, Wc)}


def encode_appear(ren: dict, img: torch.Tensor, cell: int = CELL) -> torch.Tensor:
    """Appearance transport map: the first-frame colour at the source of each cell's content.

    The first frame is averaged per cell, standardised per channel over the image, and sampled
    bilinearly at the source position (cell centre + D). Revealed cells get colour 0 and the
    fourth channel 1. ``img`` (3,H,W) in [-1, 1] is the same preprocessed first frame that the
    cell head reads. Returns (T, N_CH, Hc, Wc).
    """
    import torch.nn.functional as F_
    D, rev = ren["D"], ren["rev"]
    T, Hc, Wc, _ = D.shape
    small = F_.avg_pool2d(img[None].float().to(D.device), cell)[0]
    small = (small - small.mean(dim=(1, 2), keepdim=True)) / small.std(dim=(1, 2), keepdim=True).clamp_min(1e-3)
    cu = (torch.arange(Wc, device=D.device, dtype=torch.float32) + 0.5) * cell
    cv = (torch.arange(Hc, device=D.device, dtype=torch.float32) + 0.5) * cell
    gx = (cu[None, None, :] + D[..., 0].float()) / (Wc * cell) * 2 - 1
    gy = (cv[None, :, None] + D[..., 1].float()) / (Hc * cell) * 2 - 1
    col = torch.nn.functional.grid_sample(small[None].expand(T, -1, -1, -1).contiguous(), torch.stack([gx, gy], -1),
                                          mode="bilinear", padding_mode="border", align_corners=False)   # (T,3,Hc,Wc)
    keep = (~rev.bool()).float()[:, None]
    return torch.cat([col * keep, rev.float()[:, None]], 1)


def pack(enc: torch.Tensor, tstride: int = 4) -> torch.Tensor:
    """(T, C, Hc, Wc) with T = tstride*(F-1)+1 -> (tstride*C, F-1, Hc, Wc).

    Latent frame j >= 1 covers video frames tstride*j-3 ... tstride*j (the VAE grouping).
    """
    T, C, Hc, Wc = enc.shape
    if (T - 1) % tstride:
        raise ValueError(f"frame count {T} is not {tstride}k+1")
    Fm1 = (T - 1) // tstride
    return enc[1:].reshape(Fm1, tstride, C, Hc, Wc).permute(1, 2, 0, 3, 4).reshape(tstride * C, Fm1, Hc, Wc)
