"""Detection of coplanar overlapping faces with the same orientation (generalises gate B2): two faces in one plane,
facing the same side and overlapping, flicker and render black in Blender.

Criterion: normals in the same direction (dot > 0.9999), plane distance < 0.2 mm, overlap area > 1 cm^2. Coplanar
faces facing opposite sides (a plate lying on another) are a contact and hide each other, so they do not count.
Cylinders: only the end faces (the side is curved).
"""
from __future__ import annotations

import numpy as np

PLANE_TOL = 2e-4          # the smooth plate top is 0.5 mm above the table and renders fine; only coplanar faces at distance 0 render black
MIN_AREA = 1e-4


def _R(q):
    w, x, y, z = [float(v) for v in q]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def faces_of(name, shape, pos, size, quat):
    """Returns [(name, normal n, face centre c, in-plane axes u, v, half lengths hu, hv)]. Box size is the full (x, y, z);
    cylinder size is (r, h).
    """
    R = _R(quat); c = np.asarray(pos, float)
    out = []
    if shape == "cylinder":
        r, h = float(size[0]), float(size[1])
        for s in (1.0, -1.0):
            n = s * R[:, 2]
            out.append((name, n, c + n * h / 2, R[:, 0], R[:, 1], r, r))      # end faces approximated by their bounding square (slightly conservative)
        return out
    hx, hy, hz = (float(v) / 2 for v in size[:3])
    half = (hx, hy, hz)
    for k in range(3):
        i, j = [a for a in range(3) if a != k]
        for s in (1.0, -1.0):
            n = s * R[:, k]
            out.append((name, n, c + n * half[k], R[:, i], R[:, j], half[i], half[j]))
    return out


def _clip(poly, x0, x1, y0, y1):
    """Clip a convex polygon to the rectangle [x0,x1]x[y0,y1] (Sutherland-Hodgman)."""
    def cut(p, inside, inter):
        out = []
        for a, b in zip(p, p[1:] + p[:1]):
            if inside(b):
                if not inside(a):
                    out.append(inter(a, b))
                out.append(b)
            elif inside(a):
                out.append(inter(a, b))
        return out
    for axis, lim, keep_ge in ((0, x0, True), (0, x1, False), (1, y0, True), (1, y1, False)):
        if not poly:
            return []
        ins = (lambda q, ax=axis, l=lim, g=keep_ge: q[ax] >= l if g else q[ax] <= l)
        def itx(a, b, ax=axis, l=lim):
            t = (l - a[ax]) / (b[ax] - a[ax]) if b[ax] != a[ax] else 0.0
            return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
        poly = cut(poly, ins, itx)
    return poly


def _area(p):
    return 0.5 * abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(p, p[1:] + p[:1]))) if len(p) >= 3 else 0.0


def coplanar_pairs(bodies):
    """bodies: [(name, shape, pos, size, quat)]. Returns [(name A, name B, overlap area m^2)]."""
    F = [f for b in bodies for f in faces_of(*b)]
    if len(F) < 2:
        return []
    N = np.array([f[1] for f in F]); C = np.array([f[2] for f in F])
    same = (N @ N.T > 0.9999) & (np.abs(np.einsum("ik,ijk->ij", N, C[None, :, :] - C[:, None, :])) <= PLANE_TOL)   # same orientation and coplanar (coarse filter first, then pairwise clipping)
    res = []
    for a, b in zip(*np.nonzero(np.triu(same, 1))):
        na, Na, Ca, Ua, Va, hua, hva = F[a]
        nb, Nb, Cb, Ub, Vb, hub, hvb = F[b]
        if na == nb:
            continue
        corners = [Cb + su * hub * Ub + sv * hvb * Vb for su, sv in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
        quad = [(float((p - Ca) @ Ua), float((p - Ca) @ Va)) for p in corners]
        ar = _area(_clip(quad, -hua, hua, -hva, hva))
        if ar > MIN_AREA:
            res.append((na, nb, ar))
    return res


def check_world(w):
    """World version: props + table."""
    bodies = [(p.name, "cylinder" if p.shape == "cylinder" else "box", p.pos, p.size, p.quat) for p in w.props]
    tx, ty = getattr(w, "table_xy", (1.1, 0.75))
    tc = getattr(w, "table_center", (0.0, 0.0))
    bodies.append(("table_top", "box", (tc[0], tc[1], w.table_top_z - 0.0225), (tx, ty, 0.045), (1.0, 0.0, 0.0, 0.0)))
    return coplanar_pairs(bodies)


def check_spec(sp):
    """Spec version (the geometry the renderer actually receives): props + table."""
    bodies = []
    for p in sp.get("props", []):
        if p.get("shape") == "cylinder":
            size = (float(p.get("radius_m", p["size_xyz_m"][0] / 2)), float(p["size_xyz_m"][2]))
            bodies.append((p["logical_id"], "cylinder", p["position_m"], size, p["quaternion_wxyz"]))
        else:
            bodies.append((p["logical_id"], "box", p["position_m"], p["size_xyz_m"], p["quaternion_wxyz"]))
    wb = sp["workbench"]
    th = float(wb.get("thickness_m", 0.045))
    bodies.append(("table_top", "box", (wb["center_xy_m"][0], wb["center_xy_m"][1], wb["top_z_m"] - th / 2),
                   (wb["size_xy_m"][0], wb["size_xy_m"][1], th), (1.0, 0.0, 0.0, 0.0)))
    return coplanar_pairs(bodies)
