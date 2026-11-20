"""First-frame cells and their ground-truth (Lagrangian) motion. No learned parameters.

* Cells: the H x W first frame is cut into CELL x CELL pixel squares (Hc = H / CELL,
  Wc = W / CELL). Each cell belongs to the object that covers most of its pixels (ties
  go to the object; no object = background, which never moves). The representative
  point of a cell is the mean first-frame ray intersection of those pixels (world
  coordinates). Its first-frame depth z0 (divided by the scene reference depth z_ref):
  for object cells the camera depth of the representative point, for background cells
  the mean depth at which the pixel rays hit the simulated table plane
  (``table_top_z``); rays that never hit the table take the farthest table depth of
  the image. Fixed scene parts (ramps, walls) are not in the rollout and are treated
  as table.
* Trajectories: the representative point follows the rigid pose of its object,
  X_t = pos_t + M_t (X_0 - pos_0), where M_t is the minimal rotation allowed by the
  shape's symmetry (transpose of ``scene._appearance_back``). Projected, this gives the
  image displacement (du, dv) in pixels and the depth change dz / z_ref of every cell at
  every frame. After the end of a clip the last pose is held.

Projection and camera conventions: OpenCV pinhole, K given at the render resolution and
rescaled to H x W, pixel-corner coordinates.
"""
from __future__ import annotations

import numpy as np
import torch

from augur.geometry.scene import _hit, _qmul, _rotmat

CELL = 4
FPS = 24
N_CH = 4                                                                  # transport-map channels per cell


def _sgnsqrt(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.sqrt(x.abs())


def forward_rot(shape: str, quat: torch.Tensor) -> torch.Tensor:
    """(T,4) wxyz -> (T,3,3): minimal rotation from the first frame to frame t.

    Transpose of ``scene._appearance_back(shape, q0, qt)``; identity for spheres.
    """
    T = quat.shape[0]
    eye = torch.eye(3, dtype=quat.dtype, device=quat.device)
    if shape == "sphere":
        return eye.expand(T, 3, 3).clone()
    conj = torch.tensor([1.0, -1.0, -1.0, -1.0], device=quat.device, dtype=quat.dtype)
    qn = quat / quat.norm(dim=-1, keepdim=True)
    dq = _qmul(qn, (qn[0] * conj).expand_as(qn))
    if shape == "cylinder":
        axis = _rotmat(qn[0])[:, 2]
        tw = torch.cat([dq[:, :1], (dq[:, 1:] @ axis)[:, None] * axis[None]], 1)
        tw = tw / tw.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        dq = _qmul(dq, tw * conj)
    return _rotmat(dq)


def camera(sc: dict, H: int, W: int, dev, dtype=torch.float64) -> dict:
    W0, H0 = sc["res"]
    E = torch.as_tensor(sc["E"], device=dev, dtype=dtype)
    return {"K": torch.as_tensor(sc["K"], device=dev, dtype=dtype), "R": E[:3, :3], "t": E[:3, 3], "sx": W / W0, "sy": H / H0}


def project(cam: dict, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """World points (...,3) -> pixel-corner coordinates (u, v) on the H x W image and camera depth z."""
    Xc = X @ cam["R"].T + cam["t"]
    uv = Xc @ cam["K"].T
    return (uv[..., 0] / uv[..., 2] + 0.5) * cam["sx"], (uv[..., 1] / uv[..., 2] + 0.5) * cam["sy"], Xc[..., 2]


@torch.no_grad()
def first_frame_cells(sc: dict, H: int, W: int, dev, table_z: float, cell: int = CELL) -> dict:
    """Cells of the first frame by float64 ray casting.

    Returns ``obj`` (Hc,Wc) long (-1 = background), ``rel0`` (Hc,Wc,3) (representative point
    minus object centre, world), ``z0`` (Hc,Wc) (first-frame depth / z_ref, see module
    docstring), the per-pixel owner map ``who0`` (H,W), ``z_ref`` and ``sky`` (fraction of
    pixels whose ray never meets the table plane).
    """
    f64 = torch.float64
    if H % cell or W % cell:
        raise ValueError(f"image {H}x{W} is not a multiple of the cell size {cell}")
    cam = camera(sc, H, W, dev)
    K, R, tv, sx, sy = cam["K"], cam["R"], cam["t"], cam["sx"], cam["sy"]
    C = -R.T @ tv
    ys, xs = torch.meshgrid(torch.arange(H, device=dev, dtype=f64) + 0.5, torch.arange(W, device=dev, dtype=f64) + 0.5, indexing="ij")
    px = torch.stack([xs / sx - 0.5, ys / sy - 0.5, torch.ones_like(xs)], -1).view(-1, 3)
    dw = (R.T @ torch.linalg.solve(K, px.T)).T
    pos = torch.as_tensor(sc["pos"][0], device=dev, dtype=f64)
    rot = _rotmat(torch.as_tensor(sc["quat"][0], device=dev, dtype=f64))       # (K,3,3)
    half = torch.as_tensor(sc["half"], device=dev, dtype=f64)
    nK = pos.shape[0]
    best = torch.full((dw.shape[0],), float("inf"), device=dev, dtype=f64)
    who = torch.full((dw.shape[0],), -1, device=dev, dtype=torch.long)
    loc = torch.zeros_like(dw)
    for k in range(nK):
        o_l = (rot[k].T @ (C - pos[k]))[None].expand_as(dw)
        d_l = dw @ rot[k]
        s = _hit(sc["shapes"][k], half[k], o_l, d_l)
        take = s < best
        best = torch.where(take, s, best)
        who = torch.where(take, torch.full_like(who, k), who)
        loc = torch.where(take[:, None], o_l + s[:, None] * d_l, loc)
    hit = who >= 0
    X0 = torch.where(hit[:, None], pos[who.clamp_min(0)] + (rot[who.clamp_min(0)] @ loc[..., None])[..., 0], torch.zeros_like(loc))
    zc0 = (R @ pos.T).T[:, 2] + tv[2]
    z_ref = float(zc0.median()) if nK else 1.0
    Hc, Wc = H // cell, W // cell
    lab = who.view(Hc, cell, Wc, cell).permute(0, 2, 1, 3).reshape(Hc, Wc, cell * cell)
    cnt = torch.nn.functional.one_hot(lab + 1, nK + 1).sum(2)
    pref = cnt * 2 + (torch.arange(nK + 1, device=dev) > 0).long()
    obj = pref.argmax(-1) - 1
    Xp = X0.view(Hc, cell, Wc, cell, 3).permute(0, 2, 1, 3, 4).reshape(Hc, Wc, cell * cell, 3)
    m = (lab == obj[..., None]) & (obj[..., None] >= 0)
    Xm = (Xp * m[..., None]).sum(2) / m.sum(2).clamp_min(1)[..., None]
    rel0 = torch.where((obj >= 0)[..., None], Xm - pos[obj.clamp_min(0)], torch.zeros_like(Xm))
    _, _, zc = project(cam, Xm)
    s_t = (table_z - C[2]) / torch.where(dw[:, 2].abs() < 1e-12, torch.full_like(dw[:, 2], -1e-12), dw[:, 2])
    zt_pix = ((C[None] + s_t[:, None] * dw) @ R.T + tv)[:, 2]
    sky = s_t <= 0
    zt_pix = torch.where(sky, zt_pix[~sky].max() if bool((~sky).any()) else torch.full_like(zt_pix, z_ref), zt_pix)
    zb = zt_pix.view(Hc, cell, Wc, cell).permute(0, 2, 1, 3).reshape(Hc, Wc, cell * cell)
    mb = lab < 0
    zbg = (zb * mb).sum(2) / mb.sum(2).clamp_min(1)
    zbg = torch.where(mb.any(2), zbg, zb.mean(2))
    z0 = torch.where(obj >= 0, zc, zbg) / z_ref
    return {"obj": obj, "rel0": rel0, "z0": z0, "who0": who.view(H, W), "z_ref": z_ref, "sky": float(sky.float().mean())}


@torch.no_grad()
def object_motion(sc: dict, nwin: int, dev) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-frame object centres pos (nwin,K,3) and minimal rotations M (nwin,K,3,3) (float64; last pose held after the clip)."""
    pos = torch.as_tensor(sc["pos"], device=dev, dtype=torch.float64)
    quat = torch.as_tensor(sc["quat"], device=dev, dtype=torch.float64)
    T, nK = pos.shape[:2]
    if T < nwin:
        pos = torch.cat([pos, pos[-1:].expand(nwin - T, -1, -1)], 0)
        quat = torch.cat([quat, quat[-1:].expand(nwin - T, -1, -1)], 0)
    pos, quat = pos[:nwin], quat[:nwin]
    M = torch.stack([forward_rot(sc["shapes"][k], quat[:, k]) for k in range(nK)], 1) if nK else torch.zeros(nwin, 0, 3, 3, device=dev, dtype=torch.float64)
    return pos, M


def trajectories(obj: torch.Tensor, rel0: torch.Tensor, pos: torch.Tensor, M: torch.Tensor, cam: dict, z_ref: float) -> torch.Tensor:
    """(T,Hc,Wc,3): per-cell, per-frame (du, dv) in pixels and dz / z_ref; background = 0.

    Precision follows the inputs (float64 when building caches, float32 in training).
    """
    T = pos.shape[0]
    Hc, Wc = obj.shape
    out = torch.zeros(T, Hc, Wc, 3, device=rel0.device, dtype=rel0.dtype)
    sel = obj >= 0
    if not bool(sel.any()):
        return out
    k, r = obj[sel], rel0[sel]                                            # (S,), (S,3)
    X0 = pos[0, k] + r
    Xt = pos[:, k] + torch.einsum("tsij,sj->tsi", M[:, k], r)
    u0, v0, z0 = project(cam, X0)
    ut, vt, zt = project(cam, Xt)
    out[:, sel] = torch.stack([ut - u0, vt - v0, (zt - z0) / z_ref], -1)
    return out


def encode(ren: dict, H: int, W: int, scale) -> torch.Tensor:
    """Displacement encoding of a rendered map -> (T, N_CH, Hc, Wc).

    Channels: sgnsqrt(Du/W), sgnsqrt(Dv/H), sgnsqrt(dz), revealed, each divided by
    ``scale[c]``. Only used for the statistics written to the cells-cache meta file; the
    painter uses ``transport_map.encode_appear``.
    """
    D, dz, rev = ren["D"], ren["dz"], ren["rev"]
    c = torch.stack([_sgnsqrt((D[..., 0] / W).clamp(-1, 1)), _sgnsqrt((D[..., 1] / H).clamp(-1, 1)), _sgnsqrt(dz.clamp(-1, 1)),
                     rev.to(D.dtype)], 1)
    s = torch.as_tensor(scale, device=c.device, dtype=c.dtype).view(1, N_CH, 1, 1)
    return c / s


def moving_cells(ren: dict) -> torch.Tensor:
    """(T,Hc,Wc) bool: the cell content moved or was revealed at that frame (statistics only)."""
    return (ren["D"].abs().amax(-1) > 0) | ren["rev"] | (ren["dz"] != 0)
