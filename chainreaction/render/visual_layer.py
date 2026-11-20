"""Visual layer of the canonical side view: same physics, different environment (table surface, background wall,
lighting, camera elevation and focal length), chosen per scene by crc32(scene id).

Only the environment changes, never the objects:
1. object appearance = f(material) (render_spec.look_of) is untouched, so appearance indicates density;
2. table appearance = f(rolling-friction tier): every tier has its own set of table textures and a texture belongs to
   exactly one tier, so the table look indicates the rolling friction;
3. walls, HDRIs (with rotation) and camera elevation / focal length are drawn independently of the outcome.
"""
from __future__ import annotations

import zlib

import numpy as np

TABLES = {
    "hardwood": [("american_walnut_veneer", [0.42, 0.24, 0.14, 1.0]),
                 ("ash_veneer", [0.62, 0.50, 0.36, 1.0]),
                 ("bamboo_veneer", [0.42, 0.33, 0.20, 1.0])],
    "felt":     [("cotton_jersey", [0.07, 0.24, 0.13, 1.0]),
                 ("cotton_jersey", [0.04, 0.09, 0.24, 1.0]),
                 ("cotton_jersey", [0.03, 0.14, 0.16, 1.0])],
    "tiles":    [("anti_skid_tiles", [0.30, 0.31, 0.32, 1.0]),
                 ("anti_skid_tiles", [0.34, 0.31, 0.28, 1.0]),
                 ("anti_skid_tiles", [0.26, 0.29, 0.33, 1.0])],
    "rough":    [("asphalt_floor", [0.15, 0.15, 0.16, 1.0]),
                 ("aerial_asphalt_01", [0.20, 0.20, 0.21, 1.0])],
}


def table_class(mu_r: float) -> str:
    """Same thresholds as `render_spec.TABLE_LOOK`."""
    return "hardwood" if mu_r < 0.005 else ("felt" if mu_r < 0.020 else ("tiles" if mu_r < 0.032 else "rough"))


WALLS = [{"base_color": [0.30, 0.29, 0.27, 1.0], "roughness": 0.9},
         {"base_color": [0.22, 0.25, 0.29, 1.0], "roughness": 0.9},
         {"base_color": [0.42, 0.38, 0.30, 1.0], "roughness": 0.9},
         {"pbr_set": "beige_wall_001", "uv_scale": 3.0, "tint": [0.55, 0.52, 0.47, 1.0]},
         {"pbr_set": "blue_plaster_wall", "uv_scale": 3.0, "tint": [0.45, 0.50, 0.55, 1.0]},
         {"pbr_set": "brushed_concrete", "uv_scale": 3.0, "tint": [0.45, 0.45, 0.45, 1.0]},
         {"pbr_set": "castle_brick_02_white", "uv_scale": 4.0, "tint": [0.50, 0.48, 0.45, 1.0]}]

HDRIS = ["art_studio_1k", "artist_workshop_1k", "aircraft_workshop_01_1k", "ballroom_1k", "anniversary_lounge_1k", "abandoned_workshop_1k"]
HDRI_STRENGTH = 1.6


def rng_of(sid: str) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(("v30k-look:" + sid).encode()))


def choose(sid: str, mu_r: float) -> dict:
    """Environment of this video; the returned dict is stored in the render meta (used by the environment-only leak test)."""
    g = rng_of(sid)
    tabs = TABLES[table_class(float(mu_r))]
    t = tabs[int(g.integers(len(tabs)))]
    return {"table": {"pbr_set": t[0], "tint": t[1]},
            "wall": WALLS[int(g.integers(len(WALLS)))],
            "hdri": HDRIS[int(g.integers(len(HDRIS)))],
            "hdri_rotation_deg": float(g.integers(0, 12) * 30),
            "elevation_deg": float(g.choice([22.0, 26.0, 30.0])),
            "lens_mm": float(g.choice([45.0, 50.0, 58.0]))}


def apply(spec: dict, sid: str, mu_r: float) -> dict:
    look = choose(sid, mu_r)
    m = spec["workbench"]["material"]
    m["pbr_set"], m["tint"] = look["table"]["pbr_set"], look["table"]["tint"]
    bg = spec.setdefault("background", {"mode": "blurred_wall"})
    bg["wall_material"] = look["wall"]
    bg["hdri"] = look["hdri"]; bg["hdri_rotation_deg"] = look["hdri_rotation_deg"]; bg["hdri_strength"] = HDRI_STRENGTH
    spec["camera"]["elevation_deg"] = look["elevation_deg"]
    spec["camera"]["lens_mm"] = look["lens_mm"]
    spec["visual_layer"] = look
    return spec
