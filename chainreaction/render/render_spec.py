"""Convert a World into the spec the renderer reads (re-uses the scene builder for materials, lights, camera and framing).

Rules:
1. The framing covers the action area (initial object positions + design travel), not the whole table.
2. Balls and lying cylinders carry visible stripes so that rolling is visible.
3. Object appearance is a function of the material only (one look per material).
4. The table texture is chosen by the rolling-friction tier (TABLE_LOOK).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from chainreaction.sim.world import MATERIALS, World

#
#
#
#
MAT_LOOK = {
    "steel":  {"base_color": [0.60, 0.62, 0.66, 1.0], "roughness": 0.20, "metallic": 0.95,
               "pattern": "banded", "band_color": [0.26, 0.27, 0.30, 1.0], "pattern_scale": 5.0},
    "glass":  {"base_color": [0.74, 0.88, 0.90, 1.0], "roughness": 0.06, "metallic": 0.0,
               "pattern": "banded", "band_color": [0.28, 0.52, 0.58, 1.0], "pattern_scale": 6.0},
    "wood":   {"base_color": [0.66, 0.45, 0.24, 1.0], "roughness": 0.62, "metallic": 0.0,
               "pattern": "banded", "band_color": [0.34, 0.20, 0.09, 1.0], "pattern_scale": 4.0},
    "rubber": {"base_color": [0.035, 0.035, 0.042, 1.0], "roughness": 0.95, "metallic": 0.0,
               "pattern": "banded", "band_color": [0.11, 0.11, 0.13, 1.0], "pattern_scale": 5.0},
}
NYLON_LOOK = [
    {"base_color": [0.80, 0.18, 0.10, 1.0], "roughness": 0.42, "metallic": 0.0,
     "pattern": "banded", "band_color": [0.30, 0.05, 0.03, 1.0], "pattern_scale": 4.0},
    {"base_color": [0.10, 0.34, 0.76, 1.0], "roughness": 0.42, "metallic": 0.0,
     "pattern": "banded", "band_color": [0.03, 0.08, 0.26, 1.0], "pattern_scale": 6.0},
    {"base_color": [0.94, 0.72, 0.08, 1.0], "roughness": 0.42, "metallic": 0.0,
     "pattern": "banded", "band_color": [0.30, 0.20, 0.02, 1.0], "pattern_scale": 4.0},
]


def look_of(mat: str, tint: int = 0) -> dict:
    """Material -> appearance; plastic picks one of three colours by tint, other materials ignore tint."""
    if mat == "nylon":
        return dict(NYLON_LOOK[int(tint) % len(NYLON_LOOK)])
    if mat not in MAT_LOOK:
        raise KeyError(f"no appearance defined for material {mat!r}; materials and looks must correspond one to one (no silent default colour)")
    return dict(MAT_LOOK[mat])




def to_spec(w: World, scene_id: str, *, seconds: float = 5.04,
            traj_bbox=None, cam: dict | None = None) -> dict:
    cam = cam or {}
    (x0, y0, z0), (x1, y1, z1) = w.action_bbox(pad=0.03)

    #
    #
    #
    if traj_bbox is not None:
        (x0, y0, z0), (x1, y1, z1) = traj_bbox

    objects = []
    for pd in getattr(w, "pendulums", []):
        t = look_of(pd.mat, pd.tint)
        objects.append({
            "logical_id": pd.name, "shape": "sphere", "body_kind": "dynamic",
            "real_world_role": "pendulum_bob",
            "position_m": [
                pd.pivot[0] - pd.length * math.sin(math.radians(pd.theta0_deg)),
                pd.pivot[1],
                w.table_top_z + pd.pivot_h - pd.length * math.cos(
                    math.radians(pd.theta0_deg))],
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            "material": dict(t), "contact_role": pd.mat,
            "scored": True, "radius_m": pd.r,
            "size_xyz_m": [2 * pd.r] * 3,
            "pivot_m": [pd.pivot[0], pd.pivot[1], w.table_top_z + pd.pivot_h],
            "rod_length_m": pd.length,
        })
    for hg in getattr(w, "hinges", []):
        t = look_of(hg.mat, hg.tint)
        th = math.radians(hg.theta0_deg)
        if hg.axis == "y":
            q = (math.cos(th / 2), 0.0, math.sin(th / 2), 0.0)
            R = ((math.cos(th), 0.0, math.sin(th)), (0.0, 1.0, 0.0), (-math.sin(th), 0.0, math.cos(th)))
        else:
            q = (math.cos(th / 2), 0.0, 0.0, math.sin(th / 2))
            R = ((math.cos(th), -math.sin(th), 0.0), (math.sin(th), math.cos(th), 0.0), (0.0, 0.0, 1.0))
        o = hg.offset
        c = [hg.pivot[0] + sum(R[0][j] * o[j] for j in range(3)), hg.pivot[1] + sum(R[1][j] * o[j] for j in range(3)),
             w.table_top_z + hg.pivot_h + sum(R[2][j] * o[j] for j in range(3))]
        objects.append({"logical_id": hg.name, "shape": "box", "body_kind": "dynamic", "real_world_role": "wooden_block",
                        "position_m": c, "quaternion_wxyz": list(q), "material": dict(t), "contact_role": hg.mat,
                        "scored": True, "size_xyz_m": list(hg.size), "hinge_axis": hg.axis,
                        "pivot_m": [hg.pivot[0], hg.pivot[1], w.table_top_z + hg.pivot_h]})
    for i, b in enumerate(w.bodies):
        t = look_of(b.mat, b.tint)
        o = {
            "logical_id": b.name,
            "shape": b.shape,
            "body_kind": "dynamic",
            "real_world_role": {"sphere": "ball", "box": "wooden_block",
                                "cylinder": "cylinder"}.get(b.shape, "block"),
            "position_m": list(b.pos),
            "quaternion_wxyz": list(b.quat),
            "material": dict(t),
            "contact_role": b.mat,
            "scored": bool(b.scored),
        }
        if b.shape == "sphere":
            o["radius_m"] = b.size[0]
            o["size_xyz_m"] = [2 * b.size[0]] * 3
        elif b.shape == "cylinder":
            o["radius_m"] = b.size[0]
            o["size_xyz_m"] = [2 * b.size[0], b.size[1], 2 * b.size[0]]
        else:
            o["size_xyz_m"] = list(b.size)
        objects.append(o)

    props = []
    for p in w.props:
        pr = {"logical_id": p.name, "shape": "box" if p.shape != "cylinder" else "cylinder",
              "body_kind": "static",
              "real_world_role": {"ramp": "ramp", "terrain": "ramp", "wall": "wall", "step": "platform",
                                  "post": "post", "rail": "wall",
                                  "stand": "post"}.get(p.kind, "platform"),
              "position_m": list(p.pos), "quaternion_wxyz": list(p.quat),
              "size_xyz_m": list(p.size) if len(p.size) == 3
                            else [2 * p.size[0], 2 * p.size[0], p.size[1]],
              "contact_role": p.mat,
              "material": ({"base_color": [0.055, 0.058, 0.065, 1.0], "roughness": 0.30,
                            "metallic": 0.85}
                           if p.kind == "stand" else
                           ({"base_color": [0.04, 0.045, 0.06, 1.0], "roughness": 0.08, "metallic": 0.0}
                            if (p.kind == "patch" and (p.mu_override or 1.0) < 0.15) else
                            {"base_color": [0.03, 0.03, 0.035, 1.0], "roughness": 0.95, "metallic": 0.0})
                           if p.kind == "patch" else
                           {"pbr_set": "plywood", "uv_scale": 2.0,
                            "tint": [0.72, 0.63, 0.48, 1.0], "roughness_override": 0.55}),
              "v6_kind": p.kind, "v6_side": p.side}
        if p.shape == "cylinder":
            pr["radius_m"] = p.size[0]
        props.append(pr)

    axis = 0.0 if abs(((w.motion_axis_deg + 90) % 180) - 90) < 45 else 90.0
    return {
        "schema": "chainreaction.scene",
        "scene_id": scene_id,
        "workbench": {
            "top_z_m": w.table_top_z,
            "size_xy_m": list(w.table_xy),
            "center_xy_m": list(w.table_center),
            "thickness_m": 0.045,
            "legs": True, "leg_height_m": w.table_top_z - 0.045,
            "leg_width_m": 0.055, "leg_inset_m": 0.06,
            #
            "material": {"pbr_set": _table_look(w)[0], "uv_scale": 1.6,
                         "tint": _table_look(w)[1],
                         "roughness_override": 0.62},
        },
        "objects": objects,
        "props": props,
        "trigger": {"kind": "launch_ramp",
                    "note": "launch ramp: the object starts at rest on a ramp and rolls down under gravity (no initial velocity, which would be invisible in the first frame)"},
        "framing_envelope": {"min": [x0, y0, z0], "max": [x1, y1, z1],
                             "note": "action area (initial object positions + design travel), without the table"},
        "camera": {
            "elevation_deg": float(cam.get("elevation_deg", 26.0)),
            "lens_mm": float(cam.get("lens_mm", 50.0)), "fstop": 2.6,
            "azimuth_mode": "perpendicular_to_motion",
            "azimuth_offset_deg": float(cam.get("azimuth_offset_deg", -90.0)),
            "motion_axis_deg": axis,
            "target_fill": 0.86,
            "note": "frontal: only the two frontal azimuths 0/90",
        },
        "render": {"resolution_px": [1280, 720], "fps": 24,
                   "seconds": seconds,
                   #     EV= 0    0.141 / 0.726 / 0.5%
                   #     EV=-1.5  0.248 / 0.538 / 0
                   #     EV=-2.5  0.318 / 0.392 / 0
                   "exposure": -2.0},
        "background": {"mode": "blurred_wall"},
        "gates": {"min_object_px": 40, "frame_fill_range": [0.45, 0.92]},
    }


TABLE_LOOK = (
    (0.005, "american_walnut_veneer", [0.42, 0.24, 0.14, 1.0]),
    (0.020, "cotton_jersey",          [0.07, 0.24, 0.13, 1.0]),
    (0.032, "anti_skid_tiles",        [0.30, 0.31, 0.32, 1.0]),
    (9.999, "asphalt_floor",          [0.15, 0.15, 0.16, 1.0]),
)


def _table_look(w):
    mur = float(getattr(w, "table_mu_r", 0.0) or 0.0)
    for thr, pbr, tint in TABLE_LOOK:
        if mur < thr:
            return pbr, tint
    return TABLE_LOOK[-1][1], TABLE_LOOK[-1][2]


def write(w: World, scene_id: str, out_dir: Path, *, seconds: float = 5.04,
          traj_bbox=None, cam: dict | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{scene_id}__spec.json"
    p.write_text(json.dumps(to_spec(w, scene_id, seconds=seconds, traj_bbox=traj_bbox,
                                    cam=cam),
                            ensure_ascii=False, indent=1))
    return p
