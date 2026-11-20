"""Simulated scene loading and ray/shape intersection helpers.

A scene is read from the released dataset: ``rollouts/<sid>.npz`` (per-frame rigid
poses ``positions`` / ``quaternions`` (wxyz), ``shapes``, ``names``, ``half_local``)
and the camera in ``render_meta/<sid>.json`` (OpenCV pinhole intrinsics ``K`` at the
render resolution and world-to-camera extrinsics). Cylinder sizes from
``specs/<sid>.json`` are used to recover a fixed geometry rotation that the rollout
file does not store (see ``load_scene``).

All geometry is computed in float64. Shapes are spheres, boxes and cylinders (local
z axis). Nothing here has learned parameters.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


# Candidate fixed rotations of a cylinder geometry relative to its rigid body:
# identity, 90 degrees about x, 90 degrees about y (wxyz).
_QFIX = (np.array([1.0, 0.0, 0.0, 0.0]),
         np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0]),
         np.array([np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0]))


def _cyl_aabb(h: np.ndarray, q: np.ndarray) -> np.ndarray:
    a = _rotmat(torch.as_tensor(q, dtype=torch.float64)).numpy()[:, 2]
    return 2 * (np.abs(a) * h[2] + h[0] * np.sqrt(np.clip(1 - a * a, 0, 1)))


def load_scene(data: Path, sid: str, n_frames: int) -> dict:
    """Load the poses, shapes and camera of one simulated clip.

    Cylinders: ``half_local`` is given along the local z axis, but about a third of the
    simulated cylinders carry an extra fixed geometry rotation relative to the rigid body
    that the rollout does not store. Among {identity, 90 deg about x, 90 deg about y} we
    pick the rotation whose first-frame world bounding box matches ``size_xyz_m`` from the
    scene spec and apply it to the whole quaternion track.

    Clips shorter than ``n_frames`` are padded with their last pose.
    Returns a dict with ``pos`` (T,K,3), ``quat`` (T,K,4), ``shapes``, ``half``, ``names``,
    camera ``K`` (3,3), ``E`` (4,4) and render resolution ``res`` (W0, H0).
    """
    z = np.load(Path(data) / "rollouts" / f"{sid}.npz", allow_pickle=False)
    cam = json.loads((Path(data) / "render_meta" / f"{sid}.json").read_text())["camera"]
    pos, quat = z["positions"], z["quaternions"].astype(np.float64).copy()
    shapes, names, half = [str(s) for s in z["shapes"]], [str(n) for n in z["names"]], z["half_local"].astype(np.float64)
    if "cylinder" in shapes:
        objs = {o.get("logical_id"): o for o in json.loads((Path(data) / "specs" / f"{sid}.json").read_text()).get("objects", [])}
        for k, (s, n) in enumerate(zip(shapes, names)):
            if s != "cylinder" or n not in objs or not objs[n].get("size_xyz_m"):
                continue
            size = np.asarray(objs[n]["size_xyz_m"], np.float64)
            err = [np.abs(_cyl_aabb(half[k], _qmul(torch.as_tensor(quat[0, k]), torch.as_tensor(Q)).numpy()) - size).max() for Q in _QFIX]
            Q = torch.as_tensor(_QFIX[int(np.argmin(err))])
            if int(np.argmin(err)):
                quat[:, k] = _qmul(torch.as_tensor(quat[:, k]), Q.expand(quat.shape[0], 4)).numpy()
    T = pos.shape[0]
    if T < n_frames:
        pos = np.concatenate([pos, np.repeat(pos[-1:], n_frames - T, 0)], 0)
        quat = np.concatenate([quat, np.repeat(quat[-1:], n_frames - T, 0)], 0)
    return {"pos": pos[:n_frames].astype(np.float64), "quat": quat[:n_frames], "shapes": shapes, "half": half, "names": names,
            "K": np.array(cam["intrinsics"]["K"], np.float64), "E": np.array(cam["extrinsics_world_to_camera"], np.float64),
            "res": tuple(cam["intrinsics"]["resolution_px"])}


def _rotmat(q: torch.Tensor) -> torch.Tensor:
    """wxyz quaternion (...,4) -> rotation matrix (...,3,3) (local -> world)."""
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(*q.shape[:-1], 3, 3)


def _hit(shape: str, h: torch.Tensor, o: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Intersect local-frame rays o + s*d (o, d: (N,3)) with a shape.

    Returns the nearest positive ray parameter s per ray (inf when the ray misses).
    """
    inf = torch.full(o.shape[:1], float("inf"), device=o.device, dtype=o.dtype)
    if shape == "sphere":
        r = h[0]
        b = (o * d).sum(-1)
        a = (d * d).sum(-1)
        c = (o * o).sum(-1) - r * r
        disc = b * b - a * c
        ok = disc >= 0
        sq = torch.sqrt(disc.clamp_min(0))
        s0, s1 = (-b - sq) / a, (-b + sq) / a
        s = torch.where(s0 > 0, s0, s1)
        return torch.where(ok & (s > 0), s, inf)
    if shape == "box":
        inv = 1.0 / torch.where(d.abs() < 1e-12, torch.full_like(d, 1e-12), d)
        t1, t2 = (-h - o) * inv, (h - o) * inv
        tn = torch.minimum(t1, t2).amax(-1)
        tf = torch.maximum(t1, t2).amin(-1)
        s = torch.where(tn > 0, tn, tf)
        return torch.where((tn <= tf) & (tf > 0), s, inf)
    if shape == "cylinder":
        r, hz = h[0], h[2]
        a = d[:, 0] ** 2 + d[:, 1] ** 2
        b = o[:, 0] * d[:, 0] + o[:, 1] * d[:, 1]
        c = o[:, 0] ** 2 + o[:, 1] ** 2 - r * r
        disc = b * b - a * c
        sq = torch.sqrt(disc.clamp_min(0))
        a_ = torch.where(a.abs() < 1e-12, torch.full_like(a, 1e-12), a)
        best = inf.clone()
        for s in ((-b - sq) / a_, (-b + sq) / a_):
            zz = o[:, 2] + s * d[:, 2]
            ok = (disc >= 0) & (a > 1e-12) & (s > 0) & (zz.abs() <= hz)
            best = torch.where(ok & (s < best), s, best)
        dz = torch.where(d[:, 2].abs() < 1e-12, torch.full_like(d[:, 2], 1e-12), d[:, 2])
        for zc in (hz, -hz):
            s = (zc - o[:, 2]) / dz
            xx, yy = o[:, 0] + s * d[:, 0], o[:, 1] + s * d[:, 1]
            ok = (s > 0) & (xx * xx + yy * yy <= r * r)
            best = torch.where(ok & (s < best), s, best)
        return best
    raise ValueError(f"unknown shape {shape}")


def _qmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def _appearance_back(shape: str, q0: torch.Tensor, qt: torch.Tensor) -> torch.Tensor:
    """Rotation that maps the current offset from the object centre back to the first frame.

    Uses the minimal rotation allowed by the shape's symmetry: the full dR^T for a box,
    identity for a sphere (any spin leaves it unchanged; shading follows the view, not the
    material), and for a cylinder the swing part only (the twist about its own axis is
    removed by a swing-twist decomposition). dR = R(t) R(0)^T.
    """
    eye = torch.eye(3, device=q0.device, dtype=q0.dtype)
    if shape == "sphere":
        return eye
    q0n, qtn = q0 / q0.norm(), qt / qt.norm()
    dq = _qmul(qtn, q0n * torch.tensor([1.0, -1.0, -1.0, -1.0], device=q0.device, dtype=q0.dtype))
    if shape == "cylinder":
        axis = _rotmat(q0n)[:, 2]
        tw = torch.cat([dq[:1], (dq[1:] @ axis) * axis])
        tw = tw / tw.norm().clamp_min(1e-12)
        dq = _qmul(dq, tw * torch.tensor([1.0, -1.0, -1.0, -1.0], device=q0.device, dtype=q0.dtype))
    return _rotmat(dq).T
