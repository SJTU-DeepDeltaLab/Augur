"""Scene builder (Blender): builds the scene of a render spec (table, objects, props, materials, lights, background wall,
camera) and runs design-time checks on the first frame (support, toppling and sliding plausibility, scale, visible cause
of motion, composition). Used by the render scripts; standalone it renders a t=0 preview without simulating physics:

    blender -b --python scene_builder.py -- --spec X.json --out DIR
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

REAL_WORLD_SCALE_M = {
    "domino":              {"min_dim": (0.004, 0.020), "max_dim": (0.030, 0.120)},
    "contact_panel":       {"min_dim": (0.006, 0.030), "max_dim": (0.060, 0.220)},
    "rolling_ball":        {"radius": (0.008, 0.045)},
    "wheeled_sled":        {"max_dim": (0.040, 0.180)},
    "ramp":                {"max_dim": (0.080, 0.600)},
    "marble_track":        {"max_dim": (0.150, 1.200)},
    "wooden_block":        {"min_dim": (0.015, 0.045), "max_dim": (0.040, 0.150)},
    "large_block":         {"min_dim": (0.030, 0.070), "max_dim": (0.140, 0.260)},
    "queue_block":         {"min_dim": (0.015, 0.045), "max_dim": (0.030, 0.120)},
    "steel_ball":          {"radius": (0.008, 0.032)},
    "pendulum_bob":        {"radius": (0.010, 0.040)},
}

DEFAULT_GATES = {
    "support_max_gap_m": 0.002,
    "support_max_penetration_m": 0.0005,
    "min_object_px": 32,
    "frame_fill_range": (0.45, 0.70),
    "min_margin_px": 40,
    "require_visible_driver": True,
}


def _off_prop(spec: dict, o: dict) -> bool:
    """Whether an object lies outside the horizontal extent of the prop it claims to rest on (the support plane is
        infinite, a real prop is not).
    """
    ref = o.get("support_ref")
    if not ref or ref == "workbench":
        return False
    for pr in spec.get("props", []):
        if pr.get("logical_id") != ref:
            continue
        w = pr.get("wedge")
        if w:
            xs = sorted([float(w["x_start_m"]), float(w["x_end_m"])])
            yc, hw = float(w.get("y_center_m", 0.0)), float(w["width_m"]) / 2.0
        else:
            c, s = pr["position_m"], pr["size_xyz_m"]
            xs = [c[0] - s[0] / 2, c[0] + s[0] / 2]
            yc, hw = c[1], s[1] / 2.0
        x, y = o["position_m"][0], o["position_m"][1]
        r = float(o.get("radius_m", 0.0))
        return not (xs[0] - r <= x <= xs[1] + r and abs(y - yc) <= hw + r)
    return False


def check_support(spec: dict, gates: dict) -> list[dict]:
    """SUPPORT: every dynamic body must touch its supporting surface and really lie above the prop."""
    top_z = float(spec["workbench"]["top_z_m"])
    max_gap = gates["support_max_gap_m"]
    max_pen = gates["support_max_penetration_m"]
    out = []

    def _verdict(gap: float) -> str:
        if gap > max_gap:
            return "FLOATING"
        if gap < -max_pen:
            return "PENETRATING"
        return "OK"

    def _plane_gap(d: dict):
        """True criterion for an object resting on a slope: distance from its centre to the support plane minus its
                radius / half thickness (on flat ground: bottom z - table z; a vertical difference on a slope is 1/cos too large).
        """
        sp = d.get("support_plane")
        if not sp:
            return None
        n, p0, c = sp["normal"], sp["point_m"], d["position_m"]
        ln = math.sqrt(sum(v * v for v in n)) or 1.0
        perp = sum(n[i] * (c[i] - p0[i]) for i in range(3)) / ln
        if d.get("shape") == "sphere":
            return perp - float(d["radius_m"])
        q = d.get("quaternion_wxyz", [1, 0, 0, 0])
        return perp - _obb_half_extent_along(d["size_xyz_m"], q, [v / ln for v in n])

    def _half_height(o: dict) -> float:
        """Vertical distance from an object's centre to its lowest point."""
        if o.get("shape") == "sphere":
            return float(o["radius_m"])
        size = o["size_xyz_m"]
        q = o.get("quaternion_wxyz", [1, 0, 0, 0])
        if abs(q[1]) > 1e-6 or abs(q[2]) > 1e-6:
            return _obb_min_z_offset(size, q)
        return size[2] / 2.0

    for o in spec["objects"]:
        kind = o.get("body_kind", "dynamic")
        if kind == "suspended":
            piv = o.get("pivot_m")
            if piv:
                d = math.dist(piv, o["position_m"])
                err = abs(d - float(o.get("rod_length_m", d)))
                out.append({"id": o["logical_id"], "support_kind": "suspended",
                            "rod_length_err_m": round(err, 6),
                            "status": "OK" if err <= 1e-4 else "ROD_LENGTH_MISMATCH"})
            continue
        if kind != "dynamic":
            continue
        pg = _plane_gap(o)
        if pg is not None:
            oob = _off_prop(spec, o)
            out.append({"id": o["logical_id"], "support_ref": o.get("support_ref", "ramp"),
                        "perp_gap_m": round(pg, 6),
                        "outside_prop_footprint": oob,
                        "status": "OFF_SUPPORT_FOOTPRINT" if oob else _verdict(pg)})
            continue
        bottom = o["position_m"][2] - _half_height(o)
        ref_z = float(o["support_z_m"]) if "support_z_m" in o else top_z
        gap = bottom - ref_z
        out.append({"id": o["logical_id"], "bottom_z_m": round(bottom, 6),
                    "support_z_m": round(ref_z, 6), "support_ref": o.get("support_ref", "workbench"),
                    "gap_m": round(gap, 6), "status": _verdict(gap)})

    tr = spec.get("trigger", {})
    tk = tr.get("kind")
    if tk in ("rolling_ball", "pendulum"):
        if tk == "pendulum":
            piv = tr.get("pivot_m")
            d = math.dist(piv, tr["position_m"]) if piv else 0.0
            err = abs(d - float(tr.get("rod_length_m", d)))
            out.append({"id": "trigger_bob", "support_kind": "suspended",
                        "rod_length_err_m": round(err, 6),
                        "status": "OK" if err <= 1e-4 else "ROD_LENGTH_MISMATCH"})
            clr = (piv[2] - float(tr["rod_length_m"]) - tr["radius_m"]) - top_z
            out.append({"id": "trigger_bob_swing_clearance", "clearance_m": round(clr, 6),
                        "status": "OK" if clr >= -max_pen else "BOB_HITS_TABLE"})
        else:
            pg = _plane_gap({**tr, "shape": "sphere"})
            if pg is None:
                pg = tr["position_m"][2] - tr["radius_m"] - top_z
            out.append({"id": "trigger_ball", "gap_m": round(pg, 6),
                        "support_ref": tr.get("support_ref", "workbench"), "status": _verdict(pg)})
    elif tk == "sliding_block":
        pg = _plane_gap(tr)
        if pg is None:
            q = tr.get("quaternion_wxyz", [1, 0, 0, 0])
            pg = tr["position_m"][2] - _obb_min_z_offset(tr["size_xyz_m"], q) - top_z
        out.append({"id": "trigger_slider", "gap_m": round(pg, 6),
                    "support_ref": tr.get("support_ref", "ramp"), "status": _verdict(pg)})
    return out


def _obb_half_extent_along(size, q, n) -> float:
    """Half width of a box along an arbitrary unit direction n (support function)."""
    w, x, y, z = q
    cols = (
        (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)),
        (2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)),
        (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)),
    )
    return sum(abs(sum(cols[i][k] * n[k] for k in range(3))) * size[i] / 2.0 for i in range(3))


def check_topple(spec: dict, gates: dict) -> list[dict]:
    """TOPPLE: a standing block that must be toppled by an impact needs the impact point above the topple-before-slide height:
        sliding needs F > mu m g, toppling F z > m g (t/2), so it topples first only for z > t / (2 mu).
    """
    if not spec.get("topple_targets"):
        return []
    mu = gates.get("kinetic_friction_wood", 0.45)
    tr = spec.get("trigger", {})
    if tr.get("kind") == "pendulum":
        z_hit = float(tr["pivot_m"][2]) - float(tr["rod_length_m"])
    elif "radius_m" in tr:
        z_hit = float(tr["radius_m"]) + float(tr.get("delivery_height_m", 0.0))
    else:
        z_hit = float(tr.get("size_xyz_m", [0, 0, 0])[2]) / 2.0
    margin = gates.get("topple_margin", 1.10)
    out = []
    targets = [o for o in spec["objects"] if o["logical_id"] in spec["topple_targets"]]
    for k, o in enumerate(targets):
        t = min(o["size_xyz_m"][0], o["size_xyz_m"][1])
        h = o["size_xyz_m"][2]
        need_cm = h / 2.0
        if k == 0:
            need = max(t / (2.0 * mu), need_cm) * margin
            z_use, src = z_hit, "trigger_object"
        else:
            prev = targets[k - 1]
            h_prev = prev["size_xyz_m"][2]
            t_prev = min(prev["size_xyz_m"][0], prev["size_xyz_m"][1])
            gap = abs(o["position_m"][0] - prev["position_m"][0]) - (t + t_prev) / 2.0
            if gap >= h_prev:
                out.append({"id": o["logical_id"], "status": "PREV_CANNOT_REACH",
                            "gap_m": round(gap, 4), "prev_height_m": h_prev,
                            "note": "the previous block cannot reach this one even when it falls flat"})
                continue
            z_use = math.sqrt(max(h_prev ** 2 - gap ** 2, 0.0))
            need = need_cm * margin
            src = f"contact height when the previous block ({prev['logical_id']}) falls"
        out.append({"id": o["logical_id"], "impact_height_m": round(z_use, 4),
                    "impact_source": src, "required_m": round(need, 4),
                    "thickness_m": t, "height_m": h, "mu_k": mu,
                    "status": "OK" if z_use > need else "WILL_SLIDE_NOT_TOPPLE"})
    return out


def check_slip(spec: dict, gates: dict) -> list[dict]:
    """SLIP: an object that should slide down by itself needs a slope steeper than the static friction angle
        (tan(theta) <= mu_s does not start in reality; balls are exempt since rolling has no start threshold).
    """
    mu_s = gates.get("static_friction_wood", 0.35)
    margin = gates.get("slip_margin", 1.15)
    out = []
    for d in list(spec.get("objects", [])) + ([spec["trigger"]] if spec.get("trigger") else []):
        sp = d.get("support_plane")
        if not sp or d.get("shape") == "sphere" or not d.get("driven_by_gravity_on_slope"):
            continue
        n = sp["normal"]
        ln = math.sqrt(sum(v * v for v in n)) or 1.0
        theta = math.acos(max(-1.0, min(1.0, abs(n[2]) / ln)))
        need = math.atan(mu_s * margin)
        out.append({"id": d.get("logical_id", "trigger"),
                    "slope_deg": round(math.degrees(theta), 2),
                    "required_deg": round(math.degrees(need), 2),
                    "mu_s": mu_s,
                    "status": "OK" if theta >= need else "SLOPE_TOO_SHALLOW_TO_SLIDE"})
    return out


def _obb_min_z_offset(size, q) -> float:
    """Rotated box: vertical distance from the centre to the lowest corner."""
    w, x, y, z = q
    r20 = 2 * (x * z - w * y)
    r21 = 2 * (y * z + w * x)
    r22 = 1 - 2 * (x * x + y * y)
    hx, hy, hz = size[0] / 2, size[1] / 2, size[2] / 2
    return abs(r20) * hx + abs(r21) * hy + abs(r22) * hz


def check_scale(spec: dict) -> list[dict]:
    """SCALE: sizes must look like the real-world object."""
    out = []

    def _judge(ident: str, role: str, size_xyz=None, radius=None) -> dict | None:
        prior = REAL_WORLD_SCALE_M.get(role)
        if not prior:
            return None
        rec = {"id": ident, "role": role, "status": "OK", "reasons": []}
        if radius is not None:
            rec["radius_m"] = round(radius, 4)
            if "radius" in prior:
                lo, hi = prior["radius"]
                if not (lo <= radius <= hi):
                    rec["status"] = "UNREALISTIC"
                    rec["reasons"].append(f"radius {radius:.3f}m not in [{lo},{hi}]")
            return rec
        size = sorted(size_xyz)
        rec["size_xyz_m"] = [round(s, 4) for s in size_xyz]
        if "min_dim" in prior:
            lo, hi = prior["min_dim"]
            if not (lo <= size[0] <= hi):
                rec["status"] = "UNREALISTIC"
                rec["reasons"].append(f"shortest side {size[0]:.3f}m not in [{lo},{hi}]")
        if "max_dim" in prior:
            lo, hi = prior["max_dim"]
            if not (lo <= size[2] <= hi):
                rec["status"] = "UNREALISTIC"
                rec["reasons"].append(f"longest side {size[2]:.3f}m not in [{lo},{hi}]")
        return rec

    for o in spec["objects"]:
        role = o.get("real_world_role", "domino")
        rec = (_judge(o["logical_id"], role, radius=o.get("radius_m"))
               if o.get("shape") == "sphere"
               else _judge(o["logical_id"], role, size_xyz=o["size_xyz_m"]))
        if rec:
            out.append(rec)

    tr = spec.get("trigger", {})
    tk = tr.get("kind")
    role_by_kind = {"rolling_ball": "rolling_ball", "pendulum": "pendulum_bob",
                    "sliding_block": "queue_block", "wheeled_sled": "wheeled_sled"}
    if tk in role_by_kind:
        rec = (_judge(f"trigger_{tk}", role_by_kind[tk], radius=tr["radius_m"])
               if "radius_m" in tr
               else _judge(f"trigger_{tk}", role_by_kind[tk], size_xyz=tr["size_xyz_m"]))
        if rec:
            out.append(rec)
    for pr in spec.get("props", []):
        rec = _judge(pr["logical_id"], pr.get("real_world_role", ""), size_xyz=pr.get("size_xyz_m"))
        if rec:
            out.append(rec)
    return out


def check_affordance(spec: dict, gates: dict) -> dict:
    """AFFORDANCE: motion must have a visible cause in the image."""
    if not gates["require_visible_driver"]:
        return {"status": "SKIPPED"}
    tr = spec.get("trigger", {})
    kind = tr.get("kind")
    visible = {"rolling_ball", "wheeled_sled", "pendulum", "falling_weight", "sliding_block"}
    prop_roles = {p.get("real_world_role") for p in spec.get("props", [])}
    if kind in visible:
        if kind in ("sliding_block", "rolling_ball") and tr.get("needs_ramp", True):
            if not ({"ramp", "marble_track"} & prop_roles):
                return {"status": "NO_VISIBLE_ENERGY_SOURCE", "driver": kind,
                        "note": "slider / ball with an initial velocity but no ramp or track in view: the viewer cannot tell why it moves"}
        return {"status": "OK", "driver": kind,
                "note": "the driving object is visible in the image; neither model nor viewer has to guess"}
    return {"status": "NO_VISIBLE_DRIVER", "driver": kind,
            "note": "invisible triggers such as edited initial poses make objects move by themselves and invite hallucinated hands"}


def build_and_render(spec: dict, out_dir: Path, gates: dict, render: bool = True) -> dict:
    """With render=False only builds the scene and solves the camera, no image (EEVEE previews need a GPU graphics context,
        which minimal render environments lack).
    """ 
    import bpy
    import bmesh
    from mathutils import Vector, Quaternion

    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)

    scene = bpy.context.scene
    for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "BLENDER_WORKBENCH"):
        try:
            scene.render.engine = eng
            break
        except TypeError:
            continue
    ee = getattr(scene, "eevee", None)
    if ee is not None:
        for attr, val in (("use_shadows", True), ("shadow_ray_count", 4), ("shadow_step_count", 8),
                          ("use_raytracing", True), ("use_gtao", True), ("gtao_distance", 0.35),
                          ("use_soft_shadows", True), ("shadow_cube_size", "2048"),
                          ("shadow_cascade_size", "2048"), ("taa_render_samples", 96)):
            try:
                setattr(ee, attr, val)
            except (AttributeError, TypeError):
                pass
        rt = getattr(ee, "ray_tracing_options", None)
        if rt is not None:
            for attr, val in (("resolution_scale", "1"), ("use_denoise", True)):
                try:
                    setattr(rt, attr, val)
                except (AttributeError, TypeError):
                    pass

    W, H = spec.get("render", {}).get("resolution_px", [1280, 720])
    scene.render.resolution_x, scene.render.resolution_y = W, H
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "AgX"
    _ev = spec.get("render", {}).get("exposure")
    if _ev is None:
        _ev = os.environ.get("CHAINREACTION_EXPOSURE")
    if _ev is not None:
        scene.view_settings.exposure = float(_ev)

    wb = spec["workbench"]
    thick = wb.get("thickness_m", 0.045)
    _cx, _cy = wb.get("center_xy_m", [0.0, 0.0])
    bpy.ops.mesh.primitive_cube_add(size=1.0,
                                    location=(_cx, _cy, wb["top_z_m"] - thick / 2))
    table = bpy.context.object
    table.name = "workbench_top"
    table.scale = (wb["size_xy_m"][0], wb["size_xy_m"][1], thick)
    _assign_material(table, wb.get("material", {"base_color": [0.35, 0.22, 0.12, 1], "roughness": 0.55}))

    leg_h = wb.get("leg_height_m", 0.72)
    leg_w = wb.get("leg_width_m", 0.055)
    inset = wb.get("leg_inset_m", 0.08)
    if wb.get("legs", True):
        hx = wb["size_xy_m"][0] / 2 - inset
        hy = wb["size_xy_m"][1] / 2 - inset
        for sx in (-1, 1):
            for sy in (-1, 1):
                bpy.ops.mesh.primitive_cube_add(
                    size=1.0, location=(_cx + sx * hx, _cy + sy * hy,
                                        wb["top_z_m"] - thick - leg_h / 2))
                leg = bpy.context.object
                leg.name = f"leg_{sx}_{sy}"
                leg.scale = (leg_w, leg_w, leg_h)
                _assign_material(leg, wb.get("leg_material", wb.get("material")))

    built = {}

    def spawn(name: str, d: dict, default_mat: dict):
        shape = d.get("shape", "box")
        loc = tuple(d["position_m"])
        if shape == "sphere":
            bpy.ops.mesh.primitive_uv_sphere_add(radius=d["radius_m"], location=loc,
                                                 segments=48, ring_count=24)
            ob = bpy.context.object
            bpy.ops.object.shade_smooth()
        elif shape == "cylinder":
            _dep = d.get("length_m")
            if _dep is None:
                _sz = d.get("size_xyz_m") or [2 * d["radius_m"]] * 3
                _dep = float(_sz[2])
            bpy.ops.mesh.primitive_cylinder_add(radius=d["radius_m"], depth=float(_dep),
                                                location=loc, vertices=32)
            ob = bpy.context.object
            bpy.ops.object.shade_smooth()
        elif shape == "mesh":
            _before = set(bpy.data.objects)
            bpy.ops.wm.obj_import(filepath=str(_MESH_ROOT / Path(d["mesh_file"]).name))
            _new = [o for o in bpy.data.objects if o not in _before]
            ob = _new[0] if _new else bpy.context.object
            sc_ = float(d.get("mesh_scale", 1.0))
            ob.scale = (sc_, sc_, sc_)
            ob.location = tuple(loc)
            bpy.ops.object.shade_smooth()
        elif shape == "wedge":
            wd = d["wedge"]
            x0, x1 = wd["x_start_m"], wd["x_end_m"]
            hy = wd["width_m"] / 2.0
            yc, z0, h = wd.get("y_center_m", 0.0), wd.get("top_z_m", 0.0), wd["height_m"]
            he = wd.get("end_height_m", 0.0)
            me = bpy.data.meshes.new(name)
            dk = wd.get("deck_thickness_m")
            b0 = (lambda ze: ze - dk) if dk else (lambda ze: z0)
            vs = [(x0, yc - hy, b0(z0 + h)), (x1, yc - hy, b0(z0 + he)), (x1, yc - hy, z0 + he), (x0, yc - hy, z0 + h),
                  (x0, yc + hy, b0(z0 + h)), (x1, yc + hy, b0(z0 + he)), (x1, yc + hy, z0 + he), (x0, yc + hy, z0 + h)]
            fs = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 3, 7, 4), (1, 5, 6, 2),
                  (0, 4, 5, 1), (3, 2, 6, 7)]
            rh, rw = wd.get("rail_height_m", 0.0), wd.get("rail_width_m", 0.008)
            if rh > 0:
                for sgn in (-1, 1):
                    ya = yc + sgn * (hy - rw)
                    yb = yc + sgn * hy
                    b = len(vs)
                    vs += [(x0, ya, z0 + h), (x1, ya, z0 + he), (x1, ya, z0 + he + rh), (x0, ya, z0 + h + rh),
                           (x0, yb, z0 + h), (x1, yb, z0 + he), (x1, yb, z0 + he + rh), (x0, yb, z0 + h + rh)]
                    fs += [(b, b + 1, b + 2, b + 3), (b + 4, b + 7, b + 6, b + 5),
                           (b, b + 3, b + 7, b + 4), (b + 1, b + 5, b + 6, b + 2),
                           (b + 3, b + 2, b + 6, b + 7), (b, b + 4, b + 5, b + 1)]
            me.from_pydata(vs, [], fs)
            me.update()
            ob = bpy.data.objects.new(name, me)
            bpy.context.scene.collection.objects.link(ob)
            _assign_material(ob, d.get("material", default_mat))
            built[name] = ob
            return ob
        else:
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
            ob = bpy.context.object
            ob.scale = tuple(d["size_xyz_m"])
        ob.name = name
        ob.rotation_mode = "QUATERNION"
        ob.rotation_quaternion = Quaternion(d.get("quaternion_wxyz", [1, 0, 0, 0]))
        _assign_material(ob, d.get("material", default_mat))
        built[name] = ob
        return ob

    #
    #
    _cs = spec.get("camera", {}) or {}
    if _cs.get("azimuth_mode") == "perpendicular_to_motion":
        _az = math.radians(float(_cs.get("motion_axis_deg", 0.0))
                           + float(_cs.get("azimuth_offset_deg", -90.0)))
    else:
        _az = math.radians(float(_cs.get("azimuth_deg", -35.0)))
    _cam_dir = (math.cos(_az), math.sin(_az))
    for pr in spec.get("props", []):
        _sz = pr.get("size_xyz_m") or []
        _p = pr["position_m"]
        spawn(pr["logical_id"], pr, {"base_color": [0.42, 0.30, 0.19, 1], "roughness": 0.6})

    for o in spec["objects"]:
        spawn(o["logical_id"], o, {"base_color": [0.92, 0.90, 0.86, 1], "roughness": 0.45})
        if o.get("rod_length_m"):
            piv = Vector(o["pivot_m"]); bob = Vector(o["position_m"])
            d = bob - piv
            bpy.ops.mesh.primitive_cylinder_add(radius=0.0028, depth=max(d.length, 1e-4),
                                                location=tuple((piv + bob) / 2.0), vertices=16)
            rod = bpy.context.object
            rod.name = f"rod_{o['logical_id']}"
            rod.rotation_mode = "QUATERNION"
            rod.rotation_quaternion = d.to_track_quat("Z", "Y")
            _assign_material(rod, {"base_color": [0.32, 0.28, 0.25, 1], "roughness": 0.45})
            built[rod.name] = rod
            bpy.ops.mesh.primitive_cube_add(size=0.018, location=tuple(piv))
            anc = bpy.context.object; anc.name = f"anchor_{o['logical_id']}"
            _assign_material(anc, {"base_color": [0.30, 0.30, 0.32, 1], "roughness": 0.5})
            built[anc.name] = anc

    tr = spec.get("trigger", {})
    if tr.get("kind") == "pendulum":
        piv, bobp = tr["pivot_m"], tr["position_m"]
        spawn("trigger_bob", {**tr, "shape": "sphere"},
              {"base_color": [0.58, 0.59, 0.62, 1], "roughness": 0.16, "metallic": 0.9})
        d = Vector(bobp) - Vector(piv)
        mid = (Vector(piv) + Vector(bobp)) / 2.0
        bpy.ops.mesh.primitive_cylinder_add(radius=tr.get("rod_radius_m", 0.0018),
                                            depth=d.length, location=tuple(mid), vertices=16)
        rod = bpy.context.object
        rod.name = "trigger_rod"
        rod.rotation_mode = "QUATERNION"
        rod.rotation_quaternion = d.to_track_quat("Z", "Y")
        _assign_material(rod, {"base_color": [0.30, 0.30, 0.32, 1], "roughness": 0.4, "metallic": 0.7})
        built["trigger_rod"] = rod
    elif tr.get("kind") == "sliding_block":
        spawn("trigger_slider", tr, {"base_color": [0.72, 0.58, 0.36, 1], "roughness": 0.55})
    elif tr.get("kind") == "rolling_ball":
        bpy.ops.mesh.primitive_uv_sphere_add(radius=tr["radius_m"], location=tuple(tr["position_m"]), segments=48, ring_count=24)
        ball = bpy.context.object
        ball.name = "trigger_ball"
        bpy.ops.object.shade_smooth()
        _assign_material(ball, tr.get("material", {"base_color": [0.55, 0.09, 0.09, 1], "roughness": 0.25, "metallic": 0.1}))
        built["trigger_ball"] = ball
    elif tr.get("kind") == "wheeled_sled":
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=tuple(tr["position_m"]))
        sled = bpy.context.object
        sled.name = "trigger_sled"
        sled.scale = tuple(tr["size_xyz_m"])
        _assign_material(sled, {"base_color": [0.55, 0.57, 0.60, 1], "roughness": 0.28, "metallic": 0.85})
        built["trigger_sled"] = sled
        r = tr.get("wheel_radius_m", tr["size_xyz_m"][2] * 0.35)
        for sx in (-1, 1):
            for sy in (-1, 1):
                loc = (tr["position_m"][0] + sx * tr["size_xyz_m"][0] * 0.35,
                       tr["position_m"][1] + sy * tr["size_xyz_m"][1] * 0.5,
                       wb["top_z_m"] + r)
                bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=tr["size_xyz_m"][1] * 0.12,
                                                    location=loc, rotation=(math.pi / 2, 0, 0), vertices=24)
                w = bpy.context.object
                _assign_material(w, {"base_color": [0.08, 0.08, 0.09, 1], "roughness": 0.6})
                built[f"wheel_{sx}_{sy}"] = w

    cam_spec = spec["camera"]
    cam_data = bpy.data.cameras.new("cam")
    cam_data.lens = cam_spec.get("lens_mm", 50.0)
    if cam_spec.get("fstop"):
        cam_data.dof.use_dof = True
        cam_data.dof.aperture_fstop = cam_spec["fstop"]
    cam = bpy.data.objects.new("cam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    envelope = _design_envelope(spec)
    _place_camera_auto(cam, cam_data, envelope, cam_spec, W, H, scene, built)

    if spec.get("v2") is not None:
        _legacy_hdri = spec.get("background", {}).get("hdri")
        if _legacy_hdri and not (ASSET_ROOT / "hdri" / f"{_legacy_hdri}.hdr").is_file():
            raise FileNotFoundError(f"the original light calibration needs HDRI {ASSET_ROOT / 'hdri' / (_legacy_hdri + '.hdr')}; the original lights are not scaled silently")
    _add_lights(spec, envelope)

    bg = spec.get("background", {})
    if bg.get("mode", "blurred_wall") == "blurred_wall":
        _add_backdrop(envelope, bg)
    _set_world(bg)

    if spec.get("v2") is not None:
        import render_support as V2
        V2.prepare_scene(spec, envelope)

    comp = _check_composition(scene, cam, built, spec, gates, W, H)
    if not render:
        return {"preview_png": None, "composition": comp}
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{spec['scene_id']}__t0.png"
    scene.render.filepath = str(png)
    scene.render.image_settings.file_format = "PNG"
    bpy.ops.render.render(write_still=True)
    return {"preview_png": str(png), "composition": comp}


ASSET_ROOT = Path(os.environ.get("CHAINREACTION_ASSETS") or (Path(__file__).resolve().parents[3] / "assets"))


import os as _os
_MESH_ROOT = Path(_os.environ.get("CHAINREACTION_MESH_DIR")
                  or (ASSET_ROOT / "cmp_meshes"))
if not _MESH_ROOT.exists():
    for _c in (Path.cwd() / "assets" / "cmp_meshes",):
        if _c.exists():
            _MESH_ROOT = _c
            break


def _assign_material(obj, m: dict):
    """Plain colour or PBR textures; a pbr_set uses the Poly Haven texture triple (diff / rough / nor_gl)."""
    import bpy
    mat = bpy.data.materials.new(f"mat_{obj.name}")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if not bsdf:
        obj.data.materials.append(mat); return

    pbr = m.get("pbr_set")
    if pbr:
        tex_dir = ASSET_ROOT / "textures"
        scale = m.get("uv_scale", 1.0)
        texco = nt.nodes.new("ShaderNodeTexCoord")
        mapping = nt.nodes.new("ShaderNodeMapping")
        mapping.inputs["Scale"].default_value = (scale, scale, scale)
        nt.links.new(texco.outputs["UV"], mapping.inputs["Vector"])

        def hook(suffix, target_input, colorspace, extra=None):
            f = tex_dir / f"{pbr}_{suffix}_2k.jpg"
            if not f.exists():
                return None
            img = nt.nodes.new("ShaderNodeTexImage")
            img.image = bpy.data.images.load(str(f), check_existing=True)
            img.image.colorspace_settings.name = colorspace
            nt.links.new(mapping.outputs["Vector"], img.inputs["Vector"])
            if extra == "normal":
                nm = nt.nodes.new("ShaderNodeNormalMap")
                nm.inputs["Strength"].default_value = m.get("normal_strength", 0.8)
                nt.links.new(img.outputs["Color"], nm.inputs["Color"])
                nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
            else:
                nt.links.new(img.outputs["Color"], bsdf.inputs[target_input])
            return img

        hook("diff", "Base Color", "sRGB")
        hook("rough", "Roughness", "Non-Color")
        hook("nor_gl", "Normal", "Non-Color", extra="normal")
        if m.get("tint"):
            mix = nt.nodes.new("ShaderNodeMixRGB")
            mix.blend_type = "MULTIPLY"; mix.inputs["Fac"].default_value = 1.0
            mix.inputs["Color2"].default_value = tuple(m["tint"])
            for link in list(bsdf.inputs["Base Color"].links):
                nt.links.new(link.from_socket, mix.inputs["Color1"])
                nt.links.remove(link)
            nt.links.new(mix.outputs["Color"], bsdf.inputs["Base Color"])
    elif m.get("pattern") == "banded":
        tex = nt.nodes.new("ShaderNodeTexCoord")
        wave = nt.nodes.new("ShaderNodeTexWave")
        wave.wave_type = "BANDS"; wave.bands_direction = "Z"
        wave.inputs["Scale"].default_value = m.get("pattern_scale", 4.0)
        wave.inputs["Distortion"].default_value = 0.0
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.interpolation = "CONSTANT"
        ramp.color_ramp.elements[0].color = tuple(m.get("base_color", [0.75, 0.75, 0.78, 1]))
        ramp.color_ramp.elements[1].color = tuple(m.get("band_color", [0.16, 0.17, 0.20, 1]))
        ramp.color_ramp.elements[1].position = 0.5
        nt.links.new(tex.outputs["Generated"], wave.inputs["Vector"])
        nt.links.new(wave.outputs["Fac"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = m.get("roughness", 0.35)
    else:
        bsdf.inputs["Base Color"].default_value = tuple(m.get("base_color", [0.8, 0.8, 0.8, 1]))
        bsdf.inputs["Roughness"].default_value = m.get("roughness", 0.5)

    if "Metallic" in bsdf.inputs and m.get("metallic") is not None:
        bsdf.inputs["Metallic"].default_value = m.get("metallic", 0.0)
    if pbr and m.get("roughness_override") is not None:
        bsdf.inputs["Roughness"].default_value = m["roughness_override"]
    obj.data.materials.append(mat)


def _design_envelope(spec: dict) -> dict:
    """Design-space bounding box: by default only the static geometry of the spec, no motion results. The spec's framing
        envelope (union of the trajectories of all configurations of the mechanism) is used when present, so that objects
        stay in the picture without making the framing depend on one configuration's outcome.
    """
    _fe = spec.get("framing_envelope")
    if _fe:
        lo = [float(v) for v in _fe["min"]]; hi = [float(v) for v in _fe["max"]]
        return {"min": lo, "max": hi, "center": [(a + b) / 2 for a, b in zip(lo, hi)]}
    xs, ys, zs = [], [], []
    for o in spec["objects"]:
        p, s = o["position_m"], o["size_xyz_m"]
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    xs.append(p[0] + sx * s[0] / 2); ys.append(p[1] + sy * s[1] / 2); zs.append(p[2] + sz * s[2] / 2)
    for pr in spec.get("props", []):
        #
        #
        _s0 = pr.get("size_xyz_m") or []
        _is_guard = (len(_s0) == 3 and _s0[2] >= 0.05 and min(_s0[0], _s0[1]) <= 0.02)
        if _is_guard:
            _p, _h = pr["position_m"], [_s0[0] / 2.0, _s0[1] / 2.0]
            xs += [_p[0] - _h[0], _p[0] + _h[0]]
            ys += [_p[1] - _h[1], _p[1] + _h[1]]
            continue
        p, s = pr["position_m"], pr.get("size_xyz_m", [0.02, 0.02, 0.02])
        q = pr.get("quaternion_wxyz", [1, 0, 0, 0])
        if abs(q[1]) > 1e-6 or abs(q[2]) > 1e-6 or abs(q[3]) > 1e-6:
            h = [math.sqrt(sum((v / 2.0) ** 2 for v in s))] * 3
        else:
            h = [v / 2.0 for v in s]
        for i, arr in enumerate((xs, ys, zs)):
            arr += [p[i] - h[i], p[i] + h[i]]

    tr = spec.get("trigger", {})
    if tr.get("kind") == "pendulum":
        piv, L, r = tr["pivot_m"], float(tr["rod_length_m"]), tr["radius_m"]
        a_max = math.radians(float(tr.get("designed_release_deg", 45.0)))
        d = tr.get("direction", [1, 0, 0])
        for a in [(-a_max) * k / 8.0 for k in range(9)]:
            cx = piv[0] + d[0] * L * math.sin(a)
            cy = piv[1] + d[1] * L * math.sin(a)
            cz = piv[2] - L * math.cos(a)
            xs += [cx - r, cx + r]; ys += [cy - r, cy + r]; zs += [cz - r, cz + r]
        xs += [piv[0]]; ys += [piv[1]]; zs += [piv[2]]
    elif tr.get("position_m"):
        r = tr.get("radius_m", max(tr.get("size_xyz_m", [0.05])) / 2)
        run = tr.get("designed_run_m", 0.0)
        d = tr.get("direction", [1, 0, 0])
        for t in (0.0, run):
            cx = tr["position_m"][0] + d[0] * t
            cy = tr["position_m"][1] + d[1] * t
            xs += [cx - r, cx + r]; ys += [cy - r, cy + r]; zs += [tr["position_m"][2] - r, tr["position_m"][2] + r]
    hmax = max(max(o["size_xyz_m"]) for o in spec["objects"])
    wmax = max(min(o["size_xyz_m"]) for o in spec["objects"])
    span_x, span_y = max(xs) - min(xs), max(ys) - min(ys)
    if span_x >= span_y:
        pad_x, pad_y = hmax * 0.75, max(hmax * 0.30, wmax * 1.6)
    else:
        pad_x, pad_y = max(hmax * 0.30, wmax * 1.6), hmax * 0.75
    d = (spec.get("trigger", {}) or {}).get("direction", [1.0, 0.0, 0.0])
    fwd_x = pad_x if d[0] >= 0 else pad_x * 0.25
    back_x = pad_x * 0.25 if d[0] >= 0 else pad_x
    return {"min": [min(xs) - back_x, min(ys) - pad_y, min(zs)],
            "max": [max(xs) + fwd_x, max(ys) + pad_y, max(zs)],
            "center": [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2,
                       (min(zs) + max(zs)) / 2]}


def _place_camera_auto(cam, cam_data, env: dict, cs: dict, W: int, H: int, scene=None, built=None):
    """Iterate the camera distance until the design envelope fills target_fill of the frame, using projected feedback (the
        analytic estimate can be 3 times off for curved / branching layouts); only design-space geometry, no rollout.
    """
    from mathutils import Vector
    import math as m

    c = Vector(env["center"])
    fill = cs.get("target_fill", 0.60)
    el = m.radians(cs.get("elevation_deg", 18.0))
    #
    _AZ_MODES = {"perpendicular_to_motion", "fixed", None}
    _mode = cs.get("azimuth_mode")
    if _mode not in _AZ_MODES:
        raise ValueError(
            f"unknown camera azimuth_mode={_mode!r}; frontal cameras accept 'perpendicular_to_motion', fixed world azimuths need 'fixed' with azimuth_deg")
    if _mode == "perpendicular_to_motion":
        az = m.radians(cs.get("motion_axis_deg", 0.0) + cs.get("azimuth_offset_deg", -90.0))
    else:
        az = m.radians(cs.get("azimuth_deg", -35.0))
    span = max(env["max"][0] - env["min"][0], env["max"][1] - env["min"][1],
               env["max"][2] - env["min"][2])
    corners = [Vector((x, y, z))
               for x in (env["min"][0], env["max"][0])
               for y in (env["min"][1], env["max"][1])
               for z in (env["min"][2], env["max"][2])]

    def put(dist):
        cam.location = c + Vector((dist * m.cos(el) * m.cos(az),
                                   dist * m.cos(el) * m.sin(az),
                                   dist * m.sin(el)))
        d = (c - cam.location).normalized()
        cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()

    def _proj(points):
        from bpy_extras.object_utils import world_to_camera_view
        import bpy
        sc = scene or bpy.context.scene
        us, vs = [], []
        for p in points:
            co = world_to_camera_view(sc, cam, p)
            us.append(co.x); vs.append(co.y)
        return min(us), min(vs), max(us), max(vs)

    def measure():
        """Returns (fill of the scored objects, fill of the design envelope): the former is the target, the latter must stay in frame."""
        import bpy
        bpy.context.view_layer.update()
        pts = []
        if built:
            for ob in built.values():
                if hasattr(ob.data, "vertices"):
                    pts += [ob.matrix_world @ v.co for v in ob.data.vertices]
        if not pts:
            pts = corners
        x0, y0, x1, y1 = _proj(pts)
        ox0, oy0, ox1, oy1 = _proj(corners)
        return (x1 - x0, ox1 - ox0, max(ox1 - ox0, oy1 - oy0))

    dist = span * 2.2
    dbg = os.environ.get("CHAINREACTION_PREVIEW_DEBUG") == "1"
    for _it in range(28):
        put(dist)
        cur, env_w, env_max = measure()
        if dbg:
            print(f"    [cam] it={_it} dist={dist:.3f} obj={cur:.3f} env_w={env_w:.3f} env_max={env_max:.3f}")
        if cur <= 1e-4:
            dist *= 0.5; continue
        if env_max > 0.94:
            dist *= (env_max / 0.90) ** 0.9
            continue
        drive = env_w if cs.get("azimuth_mode") == "perpendicular_to_motion" else env_max
        ratio = drive / fill
        if abs(ratio - 1.0) < 0.01:
            break
        if ratio < 1.0 and env_max / max(ratio, 1e-6) > 0.94:
            break
        dist *= ratio ** 0.85
        dist = max(dist, span * 0.1)
    put(dist)
    if cam_data.dof.use_dof:
        cam_data.dof.focus_distance = (c - cam.location).length


def _add_lights(spec: dict, env: dict):
    import bpy
    from mathutils import Vector
    bg = spec.get("background", {})
    hdri_on = bool(bg.get("hdri")) and (ASSET_ROOT / "hdri" / f"{bg.get('hdri')}.hdr").exists()
    k = 0.35 if hdri_on else 1.0
    c = Vector(env["center"])
    span = max(env["max"][0] - env["min"][0], env["max"][1] - env["min"][1])
    _faz = bg.get("wall_follow_camera_az_deg")
    _rot = 0.0 if _faz is None else math.radians(float(_faz)) + math.pi / 2
    _cr, _sr = math.cos(_rot), math.sin(_rot)
    for name, offset, energy, size in (
        ("key", (span * 0.9, -span * 1.1, span * 1.3), 420.0, span * 0.22),
        ("fill", (-span * 1.0, -span * 0.6, span * 0.55), 70.0, span * 1.1),
        ("rim", (0.0, span * 1.2, span * 0.9), 90.0, span * 0.6),
    ):
        offset = (offset[0] * _cr - offset[1] * _sr, offset[0] * _sr + offset[1] * _cr, offset[2])
        d = bpy.data.lights.new(name, type="AREA")
        d.energy = k * energy * max(span, 0.2) ** 2
        d.size = max(size, 0.05)
        d.use_shadow = True
        try:
            d.use_contact_shadow = True
            d.contact_shadow_distance = 0.05
            d.contact_shadow_bias = 0.002
            d.contact_shadow_thickness = 0.004
        except AttributeError:
            pass
        o = bpy.data.objects.new(name, d)
        bpy.context.scene.collection.objects.link(o)
        o.location = c + Vector(offset)
        o.rotation_euler = (c - o.location).to_track_quat("-Z", "Y").to_euler()


def _add_backdrop(env: dict, bg: dict):
    """Background wall: scale reference and depth, defocused so that it has no recognisable detail."""
    import bpy
    span = max(env["max"][0] - env["min"][0], env["max"][1] - env["min"][1])
    dist = bg.get("wall_distance_factor", 2.2) * span
    wall_h = bg.get("wall_height_m", max(8.0, dist * 2.5))
    _faz = bg.get("wall_follow_camera_az_deg")
    if _faz is None:
        wx, wy, wrz = env["center"][0], env["center"][1] + dist, 0.0
    else:
        _a = math.radians(float(_faz))
        wx, wy = env["center"][0] - dist * math.cos(_a), env["center"][1] - dist * math.sin(_a)
        wrz = _a + math.pi / 2
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(wx, wy, env["center"][2] - 1.2 + wall_h / 2))
    wall = bpy.context.object
    wall.name = "backdrop"
    wall.scale = (max(span * 14, 8.0), wall_h, 1)
    wall.rotation_euler = (math.pi / 2, 0, wrz)
    _assign_material(wall, bg.get("wall_material", {"base_color": [0.30, 0.29, 0.27, 1], "roughness": 0.9}))


def _set_world(bg: dict):
    import bpy
    w = bpy.data.worlds.new("W") if not bpy.data.worlds else bpy.data.worlds[0]
    bpy.context.scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    bgn = nt.nodes.get("Background")
    if not bgn:
        return
    hdri = bg.get("hdri")
    f = ASSET_ROOT / "hdri" / f"{hdri}.hdr" if hdri else None
    if f and f.exists():
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(str(f), check_existing=True)
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(bg.get("hdri_rotation_deg", 0.0)))
        tc = nt.nodes.new("ShaderNodeTexCoord")
        nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
        nt.links.new(env.outputs["Color"], bgn.inputs[0])
        bgn.inputs[1].default_value = bg.get("hdri_strength", 1.0)
    else:
        bgn.inputs[0].default_value = tuple(bg.get("ambient_color", [0.05, 0.05, 0.06, 1]))
        bgn.inputs[1].default_value = bg.get("ambient_strength", 0.35)


def _check_composition(scene, cam, built: dict, spec: dict, gates: dict, W: int, H: int) -> dict:
    """COMPOSITION: project every object to the screen and measure pixel size, fill and margins."""
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    import bpy

    def obj_px_bbox(ob):
        pts = [ob.matrix_world @ v.co for v in ob.data.vertices]
        us, vs = [], []
        for p in pts:
            co = world_to_camera_view(scene, cam, p)
            us.append(co.x * W); vs.append((1 - co.y) * H)
        return min(us), min(vs), max(us), max(vs)

    scored = [o["logical_id"] for o in spec["objects"] if o.get("scored", True)]
    for tid in ("trigger_ball", "trigger_sled", "trigger_bob", "trigger_slider"):
        if tid in built:
            scored.append(tid)

    per_obj, allx0, ally0, allx1, ally1 = [], [], [], [], []
    for oid in scored:
        ob = built.get(oid)
        if ob is None or not hasattr(ob.data, "vertices"):
            continue
        x0, y0, x1, y1 = obj_px_bbox(ob)
        w_px, h_px = x1 - x0, y1 - y0
        allx0.append(x0); ally0.append(y0); allx1.append(x1); ally1.append(y1)
        per_obj.append({"id": oid, "min_side_px": round(min(w_px, h_px), 1),
                        "w_px": round(w_px, 1), "h_px": round(h_px, 1),
                        "status": "OK" if min(w_px, h_px) >= gates["min_object_px"] else "TOO_SMALL"})
    if not per_obj:
        return {"status": "NO_OBJECTS"}
    ux0, uy0, ux1, uy1 = min(allx0), min(ally0), max(allx1), max(ally1)
    fill_w_objects = (ux1 - ux0) / W
    env = _design_envelope(spec)
    ecorners = [Vector((x, y, z)) for x in (env["min"][0], env["max"][0])
                for y in (env["min"][1], env["max"][1]) for z in (env["min"][2], env["max"][2])]
    eus, evs = [], []
    for p in ecorners:
        co = world_to_camera_view(scene, cam, p)
        eus.append(co.x * W); evs.append((1 - co.y) * H)
    margins = {"left": min(eus), "right": W - max(eus), "top": min(evs), "bottom": H - max(evs)}
    fill_h_axis = (max(eus) - min(eus)) / W
    fill_v_axis = (max(evs) - min(evs)) / H
    frontal = spec.get("camera", {}).get("azimuth_mode") == "perpendicular_to_motion"
    fill_w = fill_h_axis if frontal else max(fill_h_axis, fill_v_axis)
    lo, hi = gates["frame_fill_range"]
    reasons = []
    if not (lo <= fill_w <= hi):
        reasons.append(f"apparatus fills{' (horizontal)' if frontal else ''} {fill_w:.2f}, not in [{lo},{hi}]")
    if min(margins.values()) < gates["min_margin_px"]:
        reasons.append(f"envelope margin {min(margins.values()):.0f}px < {gates['min_margin_px']}px (motion would leave the frame)")
    small = [p["id"] for p in per_obj if p["status"] == "TOO_SMALL"]
    if small:
        reasons.append(f"objects too small: {small}")
    return {"status": "OK" if not reasons else "FAIL", "reasons": reasons,
            "frame_fill_width": round(fill_w, 3),
            "fill_horizontal": round(fill_h_axis, 3), "fill_vertical": round(fill_v_axis, 3),
            "objects_fill_width": round(fill_w_objects, 3),
            "margins_px": {k: round(v, 1) for k, v in margins.items()},
            "objects": per_obj}


def main() -> int:
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    spec_path = out_dir = None
    for i, a in enumerate(argv):
        if a == "--spec":
            spec_path = Path(argv[i + 1])
        elif a == "--out":
            out_dir = Path(argv[i + 1])
    if not spec_path or not out_dir:
        print("usage: blender -b --python scene_builder.py -- --spec X.json --out DIR")
        return 2

    spec = json.loads(spec_path.read_text())
    gates = {**DEFAULT_GATES, **spec.get("gates", {})}

    report = {"scene_id": spec["scene_id"], "spec_path": str(spec_path)}
    report["support"] = check_support(spec, gates)
    report["scale"] = check_scale(spec)
    report["affordance"] = check_affordance(spec, gates)
    report["slip"] = check_slip(spec, gates)
    report["topple"] = check_topple(spec, gates)

    try:
        r = build_and_render(spec, out_dir, gates)
        report.update(r)
    except Exception as e:  # noqa: BLE001
        report["render_error"] = f"{type(e).__name__}: {e}"

    fails = []
    if any(s["status"] != "OK" for s in report["support"]):
        fails.append("SUPPORT")
    if any(s["status"] != "OK" for s in report["scale"]):
        fails.append("SCALE")
    if report["affordance"]["status"] not in ("OK", "SKIPPED"):
        fails.append("AFFORDANCE")
    if any(s["status"] != "OK" for s in report["slip"]):
        fails.append("SLIP")
    if any(s["status"] != "OK" for s in report["topple"]):
        fails.append("TOPPLE")
    if report.get("composition", {}).get("status") not in ("OK", None):
        fails.append("COMPOSITION")
    report["verdict"] = "PASS" if not fails else "FAIL"
    report["failed_gates"] = fails

    out_dir.mkdir(parents=True, exist_ok=True)
    rp = out_dir / f"{spec['scene_id']}__report.json"
    rp.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"[preview] {spec['scene_id']}: {report['verdict']}"
          + (f"  failed checks: {fails}" if fails else "")
          + f"  -> {report.get('preview_png','(no image)')}")
    for s in report["support"]:
        if s["status"] != "OK":
            print(f"    SUPPORT {s['id']}: {s['status']} gap={s['gap_m']}m")
    for s in report["scale"]:
        if s["status"] != "OK":
            print(f"    SCALE {s['id']}: {s['reasons']}")
    if report["affordance"]["status"] not in ("OK", "SKIPPED"):
        print(f"    AFFORDANCE: {report['affordance']['note']}")
    for r_ in report.get("composition", {}).get("reasons", []):
        print(f"    COMPOSITION: {r_}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
