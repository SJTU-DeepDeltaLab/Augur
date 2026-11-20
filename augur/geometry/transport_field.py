"""Exact per-pixel transport field from simulation, used to check the cells cache (``augur.cache.cells``).

For every visible point, the 3-D displacement of its material relative to the first frame,
from the per-frame rigid poses and per-pixel ray casting (same conventions and symmetric
minimal rotations as ``scene._appearance_back``):

* ``D``   (T,H,W,2) pixels: where the material at this pixel was in the first frame
  (first-frame projection minus current projection); 0 on background;
* ``dz``  (T,H,W): current minus first-frame camera depth of that material, / z_ref;
* ``rev`` (T,H,W) 0/1: newly revealed (the first-frame ray hit an object, the current one
  hits none);
* ``pxe`` (T,H,W) pixels: the 3-D displacement expressed in pixels at the current depth
  (fx * |dX| / z).

Known approximation: fixed scene parts are not ray cast.
"""
from __future__ import annotations

import torch

from augur.geometry.scene import _appearance_back, _hit, _rotmat, load_scene  # noqa: F401  (load_scene re-exported)

CELL, TSTRIDE, PATCH = 16, 4, 2                                           # VAE spatial / temporal factor, DiT patch


@torch.no_grad()
def transport_field(sc: dict, frames, H: int, W: int, dev, dtype=torch.float64) -> dict:
    """Return ``D``, ``dz``, ``rev``, ``pxe`` (float32, on ``dev``), the first-frame owner map ``who0``
    (-1 = no object) and ``z_ref``. ``dtype`` is the ray-casting precision (float64 as used
    for the caches).
    """
    f64 = dtype
    W0, H0 = sc["res"]
    sx, sy = W / W0, H / H0
    K = torch.as_tensor(sc["K"], device=dev, dtype=f64)
    E = torch.as_tensor(sc["E"], device=dev, dtype=f64)
    R, tv = E[:3, :3], E[:3, 3]
    C = -R.T @ tv
    ys, xs = torch.meshgrid(torch.arange(H, device=dev, dtype=f64) + 0.5, torch.arange(W, device=dev, dtype=f64) + 0.5, indexing="ij")
    px = torch.stack([xs / sx - 0.5, ys / sy - 0.5, torch.ones_like(xs)], -1).view(-1, 3)
    dw = (R.T @ torch.linalg.solve(K, px.T)).T
    pos = torch.as_tensor(sc["pos"], device=dev, dtype=f64)
    quat = torch.as_tensor(sc["quat"], device=dev, dtype=f64)
    rot = _rotmat(quat)
    half = torch.as_tensor(sc["half"], device=dev, dtype=f64)
    nK = pos.shape[1]
    fx = K[0, 0] * sx
    zc0 = (R @ pos[0].T).T[:, 2] + tv[2]
    z_ref = float(zc0.median()) if nK else 1.0

    def cast(t: int):
        best = torch.full((dw.shape[0],), float("inf"), device=dev, dtype=f64)
        who = torch.full((dw.shape[0],), -1, device=dev, dtype=torch.long)
        loc = torch.zeros_like(dw)
        for k in range(nK):
            Rk = rot[t, k]
            o_l = (Rk.T @ (C - pos[t, k]))[None].expand_as(dw)
            d_l = dw @ Rk
            s = _hit(sc["shapes"][k], half[k], o_l, d_l)
            take = s < best
            best = torch.where(take, s, best)
            who = torch.where(take, torch.full_like(who, k), who)
            loc = torch.where(take[:, None], o_l + s[:, None] * d_l, loc)
        return who, loc

    def proj(Xc):
        uv = (K @ Xc.T).T
        return torch.stack([(uv[:, 0] / uv[:, 2] + 0.5) * sx, (uv[:, 1] / uv[:, 2] + 0.5) * sy], -1)

    who0, _ = cast(0)
    Ds, dzs, revs, pxes = [], [], [], []
    for t in frames:
        who, loc = cast(t)
        hit = who >= 0
        k = who.clamp_min(0)
        back = torch.stack([_appearance_back(sc["shapes"][j], quat[0, j], quat[t, j]) for j in range(nK)])
        rel = (rot[t, k] @ loc[..., None])[..., 0]
        Xt = pos[t, k] + rel
        X0 = pos[0, k] + (back[k] @ rel[..., None])[..., 0]
        Xc0 = (R @ X0.T).T + tv
        Xct = (R @ Xt.T).T + tv
        q0, qt = proj(Xc0), proj(Xct)
        D = torch.where(hit[:, None], q0 - qt, torch.zeros_like(q0))
        dz = torch.where(hit, (Xct[:, 2] - Xc0[:, 2]) / z_ref, torch.zeros_like(Xct[:, 2]))
        pxe = torch.where(hit, fx * (Xt - X0).norm(dim=-1) / Xct[:, 2].clamp_min(1e-6), torch.zeros_like(Xct[:, 2]))
        Ds.append(D.view(H, W, 2).float())
        dzs.append(dz.view(H, W).float())
        revs.append(((who0 >= 0) & ~hit).view(H, W).float())
        pxes.append(pxe.view(H, W).float())
    return {"D": torch.stack(Ds), "dz": torch.stack(dzs), "rev": torch.stack(revs), "pxe": torch.stack(pxes),
            "who0": who0.view(H, W), "z_ref": z_ref}
