"""First-frame cells for off-centre views with static props (furnished rooms).

Cells that are not won by a prop keep exactly the result of ``cells.first_frame_cells``.
Cells won by a prop become static objects whose representative point and depth come
from the rendered first-frame depth (camera axial Z, metres).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from augur.geometry import cells as C


@torch.no_grad()
def first_frame(sc: dict, depth: np.ndarray, prop_mask: np.ndarray, props: list,
                H: int, W: int, dev, table_z: float, nwin: int) -> dict:
    """Cells with props. ``depth`` is camera axial Z in metres; ``prop_mask`` labels
    1..n map to ``props`` (the render meta prop list), 0 is any other pixel.

    Instance masks are merged and cells are assigned by the same majority vote (ties go to the
    object). Only cells won by a prop are replaced; small props may own no cell. All other
    cells keep ``obj`` / ``rel0`` / ``z0`` unchanged (background depth still from the table
    plane). Props get identity rotations and constant positions, so their trajectories are 0.
    """
    if depth.ndim != 2 or prop_mask.shape != depth.shape:
        raise ValueError("depth / props0 must be 2-D maps of the same size")
    if not np.isfinite(prop_mask).all() or not np.array_equal(prop_mask, np.rint(prop_mask)):
        raise ValueError("props0 must contain finite integer labels")
    if prop_mask.min() < 0 or prop_mask.max() > len(props):
        raise ValueError("props0 labels exceed the number of props in the render meta")
    original = C.first_frame_cells(sc, H, W, dev, table_z)
    cam = C.camera(sc, H, W, dev)

    z = F.interpolate(torch.as_tensor(depth.copy(), device=dev, dtype=torch.float64)[None, None],
                      size=(H, W), mode="nearest-exact")[0, 0]
    pm = F.interpolate(torch.as_tensor(prop_mask.copy(), device=dev, dtype=torch.float64)[None, None],
                       size=(H, W), mode="nearest-exact")[0, 0].long()
    valid = torch.isfinite(z) & (z > 0) & (z < 1e8)
    if bool(((pm > 0) & ~valid).any()):
        raise ValueError("prop pixels without a valid metric depth")
    n_sim, n_prop = len(sc["names"]), len(props)
    if n_sim + n_prop >= 127:
        raise ValueError("too many objects for the int8 cell owner map")
    who = torch.where(pm > 0, pm + n_sim - 1, original["who0"])
    cell = C.CELL
    Hc, Wc = H // cell, W // cell

    def blocks(t):
        if t.ndim == 2:
            return t.reshape(Hc, cell, Wc, cell).permute(0, 2, 1, 3).reshape(Hc, Wc, cell * cell)
        return t.reshape(Hc, cell, Wc, cell, 3).permute(0, 2, 1, 3, 4).reshape(Hc, Wc, cell * cell, 3)

    lab = blocks(who)
    count = F.one_hot(lab + 1, n_sim + n_prop + 1).sum(2)
    prefer = count * 2 + (torch.arange(n_sim + n_prop + 1, device=dev) > 0).long()
    winner = prefer.argmax(-1) - 1
    prop_block = winner >= n_sim
    obj = torch.where(prop_block, winner, original["obj"])
    ys, xs = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float64) + 0.5,
                            torch.arange(W, device=dev, dtype=torch.float64) + 0.5, indexing="ij")
    pix = torch.stack([xs / cam["sx"] - 0.5, ys / cam["sy"] - 0.5, torch.ones_like(xs)], -1)
    rays = torch.linalg.solve(cam["K"], pix.reshape(-1, 3).T).T.reshape(H, W, 3)
    rays = rays / rays[..., 2:3]

    z = torch.where(pm > 0, z, torch.zeros_like(z))
    X = (rays * z[..., None] - cam["t"]) @ cam["R"]
    pos, M = C.object_motion(sc, nwin, dev)
    if props:
        p = torch.as_tensor([x["xyz"] for x in props], device=dev, dtype=torch.float64)
        pos = torch.cat([pos, p[None].expand(nwin, -1, -1)], 1)
        eye = torch.eye(3, device=dev, dtype=torch.float64)
        M = torch.cat([M, eye.expand(nwin, n_prop, 3, 3)], 1)
    selected = (lab == winner[..., None]) & prop_block[..., None]
    Xb = blocks(X)
    Xm = (Xb * selected[..., None]).sum(2) / selected.sum(2).clamp_min(1)[..., None]
    rel = torch.where(prop_block[..., None], Xm - pos[0, obj.clamp_min(0)], original["rel0"])
    zb = blocks(z)
    prop_z0 = ((zb * selected).sum(2) / selected.sum(2).clamp_min(1)) / original["z_ref"]
    z0 = torch.where(prop_block, prop_z0, original["z0"])
    names = list(sc["names"]) + [f"v2_prop_{i + 1}:{p['asset_id']}" for i, p in enumerate(props)]
    shapes = list(sc["shapes"]) + ["static_mesh"] * n_prop
    return {"obj": obj, "rel0": rel, "z0": z0, "pos": pos, "M": M, "names": names, "shapes": shapes,
            "z_ref": original["z_ref"], "sky": original["sky"], "n_sim": n_sim,
            "prop_block_fraction": float(prop_block.double().mean()),
            "rendered_invalid_depth_fraction": float((~valid).double().mean()),
            "prop_pixels": [int((pm == i + 1).sum()) for i in range(n_prop)],
            "prop_cells": [int((obj == n_sim + i).sum()) for i in range(n_prop)]}
