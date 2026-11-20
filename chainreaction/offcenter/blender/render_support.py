"""Scene layer of the off-center views (rooms, floors, static props, reskinned objects, lens shift, first-frame depth and
prop-mask export). Specs without a "v2" section never import this module.

Prop placement reads only the frozen per-mechanism keep-out zones, the camera and v2.seed. The trajectory is used only
afterwards, to remove props that the motion would hit and for the prop-occlusion check; positions and camera are never
re-sampled from it.
"""
from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
_STATE = {}
MIN_MOVING_OBJECT_PX = 18.9


class PlacementError(ValueError):
    """This candidate cannot hold the required number of static props; the caller moves on to the next candidate in the frozen order."""


def asset_root():
    return Path(os.environ.get("CHAINREACTION_OFFCENTER_ASSETS", ROOT / "data/offcenter_assets"))


def _load_manifest():
    root = asset_root()
    path = Path(os.environ.get("CHAINREACTION_OFFCENTER_MANIFEST", root / "manifest.json"))
    manifest = json.loads(path.read_text())
    return root, {key: {x["id"]: x for x in manifest[key]} for key in ("hdri", "textures", "props", "looks")}


def validate_spec(spec):
    """Rejects misspelt parameters at every level of the "v2" section."""
    v2 = spec["v2"]
    schemas = [("v2", v2, {"seed", "background", "props", "reskin"}),
               ("v2.background", v2["background"], {"mode", "hdri", "hdri_rotation_deg", "floor", "table", "wall"}),
               ("v2.props", v2["props"], {"n", "n_outer_min", "asset_ids", "keepout", "margin_m"})]
    schemas += [(f"v2.reskin.{name}", cfg, {"look", "name"}) for name, cfg in v2.get("reskin", {}).items()]
    for name, cfg, known in schemas:
        if not isinstance(cfg, dict):
            raise ValueError(f"{name} must be an object")
        unknown = sorted(set(cfg) - known)
        missing = sorted(known - set(cfg))
        if unknown or missing:
            raise ValueError(f"{name}: unknown fields={unknown}, missing fields={missing}")
    if not isinstance(v2["seed"], int) or isinstance(v2["seed"], bool):
        raise ValueError("v2.seed must be an integer")


def _path(root, rel):
    p = Path(rel)
    p = p if p.is_absolute() else root / p
    if not p.is_file():
        raise FileNotFoundError(f"off-center asset missing: {p}")
    return p


def _texture_material(ob, entry, root, *, scale=1.0):
    import bpy
    mat = bpy.data.materials.new(f"v2_{ob.name}_{entry['id']}")
    mat.use_nodes = True
    nt = mat.node_tree
    bs = nt.nodes.get("Principled BSDF")
    bs.inputs["Roughness"].default_value = float(entry.get("roughness", 0.55))
    if entry.get("base_color"):
        color = entry["base_color"]
        bs.inputs["Base Color"].default_value = tuple(color) if len(color) == 4 else tuple(color) + (1.0,)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (scale, scale, scale)
    nt.links.new(tc.outputs["Generated"], mapping.inputs["Vector"])
    aliases = {"diff": ("diff", "diffuse", "base_color", "albedo"), "rough": ("rough", "roughness"), "nor_gl": ("nor_gl", "normal")}
    for kind, keys in aliases.items():
        rel = next((entry.get("files", {}).get(k) for k in keys if entry.get("files", {}).get(k)), None)
        if not rel:
            continue
        tx = nt.nodes.new("ShaderNodeTexImage")
        tx.image = bpy.data.images.load(str(_path(root, rel)), check_existing=True)
        tx.image.colorspace_settings.name = "sRGB" if kind == "diff" else "Non-Color"
        tx.projection = "BOX"
        tx.projection_blend = 0.15
        nt.links.new(mapping.outputs["Vector"], tx.inputs["Vector"])
        if kind == "nor_gl":
            nm = nt.nodes.new("ShaderNodeNormalMap")
            nm.inputs["Strength"].default_value = 0.45
            nt.links.new(tx.outputs["Color"], nm.inputs["Color"])
            nt.links.new(nm.outputs["Normal"], bs.inputs["Normal"])
        else:
            nt.links.new(tx.outputs["Color"], bs.inputs["Base Color" if kind == "diff" else "Roughness"])
    ob.data.materials.clear()
    ob.data.materials.append(mat)


def _bbox(ob):
    from mathutils import Vector
    pts = [ob.matrix_world @ Vector(p) for p in ob.bound_box]
    return [min(p[i] for p in pts) for i in range(3)], [max(p[i] for p in pts) for i in range(3)]


def _project(scene, points):
    from bpy_extras.object_utils import world_to_camera_view
    co = [world_to_camera_view(scene, scene.camera, p) for p in points]
    return [min(p.x for p in co), 1 - max(p.y for p in co), max(p.x for p in co), 1 - min(p.y for p in co), min(p.z for p in co)]


def _corners(lo, hi):
    from mathutils import Vector
    return [Vector((x, y, z)) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]


def apply_camera_shift(scene, camera_spec, envelope):
    """Apply the lens shift frozen in the plan; it is not adjusted to the trajectory (out of frame = invalid candidate)."""
    import bpy
    cd = scene.camera.data
    cd.shift_x = float(camera_spec.get("shift_x", 0.0))
    cd.shift_y = float(camera_spec.get("shift_y", 0.0))
    bpy.context.view_layer.update()
    box = _project(scene, _corners(envelope["min"], envelope["max"]))
    if box[0] < -1e-4 or box[1] < -1e-4 or box[2] > 1.0001 or box[3] > 1.0001 or box[4] <= 0:
        raise PlacementError(f"the frozen design envelope leaves the frame; the framing is not adjusted to the trajectory: {box}")
    return box


def _background(spec, root, manifest):
    import bpy
    bg = spec["v2"]["background"]
    if bg["mode"] not in ("room", "wall"):
        raise ValueError(f"unknown background.mode: {bg['mode']}")
    wall = bpy.data.objects.get("backdrop")
    if bg["mode"] == "room" and wall is not None:
        bpy.data.objects.remove(wall, do_unlink=True)
    elif wall is not None and bg.get("wall"):
        _texture_material(wall, manifest["textures"][bg["wall"]], root, scale=5)
    if bg.get("table"):
        _texture_material(bpy.data.objects["workbench_top"], manifest["textures"][bg["table"]], root, scale=2)
    if bg["mode"] == "room":
        for light in (ob for ob in bpy.data.objects if ob.type == "LIGHT"):
            light.hide_render = True
        if not bg.get("floor"):
            raise ValueError("room mode needs a real floor texture")
        wb = spec["workbench"]
        z = float(wb["top_z_m"]) - float(wb.get("thickness_m", .045)) - float(wb.get("leg_height_m", .72))
        cx, cy = wb.get("center_xy_m", (0, 0))
        floor_size = 200.0
        blend_radius = max(2.0, 2.5 * max(float(v) for v in wb["size_xy_m"]))
        bpy.ops.mesh.primitive_plane_add(size=floor_size, location=(cx, cy, z - .001))
        floor = bpy.context.object
        floor.name = "v2_room_floor"
        _texture_material(floor, manifest["textures"][bg["floor"]], root, scale=floor_size / 1.5)
        nt_floor = floor.data.materials[0].node_tree
        tex_floor = nt_floor.nodes.new("ShaderNodeTexCoord")
        sep = nt_floor.nodes.new("ShaderNodeSeparateXYZ")
        nt_floor.links.new(tex_floor.outputs["Object"], sep.inputs[0])
        combined = nt_floor.nodes.new("ShaderNodeCombineXYZ")
        nt_floor.links.new(sep.outputs["X"], combined.inputs["X"])
        nt_floor.links.new(sep.outputs["Y"], combined.inputs["Y"])
        dist = nt_floor.nodes.new("ShaderNodeVectorMath")
        dist.operation = "DISTANCE"
        dist.inputs[1].default_value = (0, 0, 0)
        nt_floor.links.new(combined.outputs[0], dist.inputs[0])
        fade = nt_floor.nodes.new("ShaderNodeMapRange")
        fade.inputs["From Min"].default_value = max(.8, max(float(v) for v in wb["size_xy_m"]) * .72)
        fade.inputs["From Max"].default_value = blend_radius
        fade.interpolation_type = "SMOOTHERSTEP"
        nt_floor.links.new(dist.outputs["Value"], fade.inputs["Value"])
        mix = nt_floor.nodes.new("ShaderNodeMixShader")
        transparent = nt_floor.nodes.new("ShaderNodeBsdfTransparent")
        nt_floor.links.new(fade.outputs[0], mix.inputs[0])
        nt_floor.links.new(nt_floor.nodes.get("Principled BSDF").outputs[0], mix.inputs[1])
        nt_floor.links.new(transparent.outputs[0], mix.inputs[2])
        nt_floor.links.new(mix.outputs[0], nt_floor.nodes.get("Material Output").inputs["Surface"])
    scene = bpy.context.scene
    world = scene.world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    node = nt.nodes.new("ShaderNodeBackground")
    strength = float(spec.get("background", {}).get("hdri_strength", 1.0))
    calibration_path = Path(os.environ.get("CHAINREACTION_HDRI_CALIBRATION", ROOT / "chainreaction/frozen/offcenter/hdri_calibration_video.json"))
    calibration = None
    if calibration_path.is_file():
        calibration = json.loads(calibration_path.read_text())
        strength = float(calibration["hdris"][bg["hdri"]][bg["mode"]]["strength"])
    elif os.environ.get("CHAINREACTION_CALIBRATING") != "1":
        raise FileNotFoundError(f"frozen HDRI calibration table missing: {calibration_path}")
    node.inputs["Strength"].default_value = strength
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    hdri = manifest["hdri"][bg["hdri"]]
    env.image = bpy.data.images.load(str(_path(root, hdri["file"])), check_existing=True)
    tex = nt.nodes.new("ShaderNodeTexCoord")
    rot = nt.nodes.new("ShaderNodeMapping")
    rot.inputs["Rotation"].default_value[2] = math.radians(float(bg["hdri_rotation_deg"]))
    nt.links.new(tex.outputs["Generated"], rot.inputs["Vector"])
    nt.links.new(rot.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], node.inputs["Color"])
    nt.links.new(node.outputs["Background"], out.inputs["Surface"])
    if bg["mode"] == "room" and bpy.data.objects.get("backdrop") is not None:
        raise AssertionError("background wall left in room mode")
    return {**bg, "hdri_category": hdri.get("category", "interior"), "hdri_strength": strength,
            "illumination": "HDRI only, original narrow lamps disabled" if bg["mode"] == "room" else "original camera-following lamps + calibrated HDRI",
            "calibration_file": str(calibration_path) if calibration is not None else None,
            "visible_backdrop": bpy.data.objects.get("backdrop") is not None,
            "active_lamps": [{"name": ob.name, "energy_w": float(ob.data.energy)} for ob in bpy.data.objects if ob.type == "LIGHT" and not ob.hide_render],
            **({"floor_size_m": floor_size, "floor_blend_radius_m": blend_radius,
                "floor_edge": "geometry outside frame; opaque under table, material fades to HDRI"} if bg["mode"] == "room" else {})}


def _reskin(spec, root, manifest):
    import bpy
    by_id = {o["logical_id"]: o for o in spec.get("objects", [])}
    tr = spec.get("trigger", {})
    if tr.get("contact_role"):
        by_id["trigger"] = tr
    for oid, cfg in spec["v2"].get("reskin", {}).items():
        if oid not in by_id:
            raise ValueError(f"reskin of an unknown object: {oid}")
        o = by_id[oid]
        if o.get("contact_role") not in ("wood", "nylon"):
            raise ValueError(f"reskin not allowed for {o.get('contact_role')}: {oid}")
        entry = manifest["looks"][cfg["look"]]
        shape = o.get("shape", "box")
        applies = entry["applies_to"]
        if entry["material"] != o["contact_role"] or shape not in (applies if isinstance(applies, list) else applies.split("|")):
            raise ValueError(f"look does not match material or shape: {oid}/{cfg['look']}")
        ob = bpy.data.objects.get(oid)
        if oid == "trigger":
            ob = next((bpy.data.objects.get(n) for n in ("trigger_ball", "trigger_slider", "trigger_bob", "trigger_sled") if bpy.data.objects.get(n)), None)
        if ob is None:
            raise ValueError(f"reskinned object was not built: {oid}")
        _texture_material(ob, entry, root)


def _import_prop(entry, root, index):
    import bpy
    from mathutils import Vector
    path = _path(root, entry["file"])
    before = set(bpy.data.objects)
    if path.suffix.lower() == ".obj":
        bpy.ops.wm.obj_import(filepath=str(path), forward_axis="Y", up_axis="Z")
    elif path.suffix.lower() in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(path))
    else:
        raise ValueError(f"unsupported prop format: {path.suffix}")
    new = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new if o.type == "MESH"]
    if not meshes:
        raise ValueError(f"prop model has no mesh: {entry['id']}")
    bpy.ops.object.select_all(action="DESELECT")
    for ob in meshes:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    ob = bpy.context.object
    ob.name = f"v2_prop_{index:02d}_{entry['id']}"
    mw = ob.matrix_world.copy()
    vv = [mw @ v.co for v in ob.data.vertices]
    lo = Vector(tuple(min(p[i] for p in vv) for i in range(3)))
    hi = Vector(tuple(max(p[i] for p in vv) for i in range(3)))
    center = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
    for v, p in zip(ob.data.vertices, vv):
        v.co = p - center
    ob.data.update()
    ob.parent = None
    ob.matrix_world.identity()
    for other in new:
        if other != ob and other.name in bpy.data.objects and other.type != "MESH":
            bpy.data.objects.remove(other, do_unlink=True)
    return ob, hi - lo


def _keepout(config):
    value = config["keepout"]
    if isinstance(value, str):
        p = Path(value)
        if not p.is_absolute():
            base = Path(os.environ.get("CMP_MV2_KEEP_ROOT", ROOT))
            p = base / p
        return json.loads(p.read_text())
    if isinstance(value, dict):
        return value
    return {"polygons_xy": value}


def _inside_polygon(x, y, points):
    inside = False
    for i, (ax, ay) in enumerate(points):
        bx, by = points[i - 1]
        if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax:
            inside = not inside
    return inside


def _forbidden(x, y, radius, keep):
    for a, b, c, d in keep.get("rectangles_xy", []):
        if a - radius <= x <= c + radius and b - radius <= y <= d + radius:
            return True
    for poly in keep.get("polygons_xy", []):
        if _inside_polygon(x, y, poly):
            return True
        for i, (ax, ay) in enumerate(poly):
            bx, by = poly[i - 1]
            dx, dy = bx - ax, by - ay
            t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / max(1e-20, dx * dx + dy * dy)))
            if math.hypot(x - ax - t * dx, y - ay - t * dy) <= radius:
                return True
    return False


def _available_radius(cx, cy, hx, hy, keep, margin):
    """Largest circle that fits between the mechanism keep-out zone and the table edge; only an upper bound on prop size,
        trajectories are not read.
    """
    import numpy as np
    x, y = np.meshgrid(np.linspace(cx - hx, cx + hx, 97), np.linspace(cy - hy, cy + hy, 65))
    distance = np.minimum(hx - np.abs(x - cx), hy - np.abs(y - cy)) - .004
    for x0, y0, x1, y1 in keep.get("rectangles_xy", []):
        dx = np.maximum(np.maximum(x0 - x, x - x1), 0)
        dy = np.maximum(np.maximum(y0 - y, y - y1), 0)
        distance = np.minimum(distance, np.hypot(dx, dy) - margin)
    if keep.get("polygons_xy"):
        for row in range(x.shape[0]):
            for col in range(x.shape[1]):
                if _forbidden(float(x[row, col]), float(y[row, col]), max(0.0, float(distance[row, col])) + margin, keep):
                    distance[row, col] = 0
    return max(0.0, float(distance.max()))


def prepare_scene(spec, envelope):
    """Called after the camera is built; there is no trajectory parameter, so placement cannot read the outcome."""
    import bpy
    validate_spec(spec)
    root, manifest = _load_manifest()
    scene = bpy.context.scene
    camera_box = apply_camera_shift(scene, spec["camera"], envelope)
    bg = _background(spec, root, manifest)
    _reskin(spec, root, manifest)
    cfg = spec["v2"]["props"]
    n, n_outer = int(cfg["n"]), int(cfg["n_outer_min"])
    if not 2 <= n <= 4 or n_outer < 2 or n_outer > n:
        raise ValueError("2-4 props are required, at least 2 near the border")
    ids = cfg["asset_ids"]
    if len(ids) < n:
        raise ValueError("asset_ids has fewer than n entries")
    keep = _keepout(cfg)
    if not keep.get("rectangles_xy") and not keep.get("polygons_xy"):
        raise ValueError("empty mechanism keep-out zone: props without a keep-out zone are not allowed")
    rng = random.Random(int(spec["v2"]["seed"]))
    wb = spec["workbench"]
    cx, cy = wb.get("center_xy_m", (0, 0))
    hx, hy = [float(v) / 2 for v in wb["size_xy_m"]]
    z = float(wb["top_z_m"])
    margin = float(cfg["margin_m"])
    free_radius = _available_radius(cx, cy, hx, hy, keep, margin)
    placed, records = [], []
    for idx, asset_id in enumerate(ids[:n]):
        ob, original_size = _import_prop(manifest["props"][asset_id], root, idx)
        footprint_ratio = math.hypot(original_size.x, original_size.y) / (2 * max(original_size))
        size_limit = min(.135, .82 * free_radius / max(footprint_ratio, 1e-8))
        if size_limit < .03:
            raise PlacementError(f"no room for a 3 cm prop outside the mechanism keep-out zone: {asset_id}, largest free circle radius={free_radius:.4f} m")
        size_max = rng.uniform(.03, size_limit)
        sc = size_max / max(original_size)
        ob.scale = (sc, sc, sc)
        yaw = rng.uniform(-math.pi, math.pi)
        ob.rotation_euler = (0, 0, yaw)
        radius = math.hypot(original_size.x, original_size.y) * sc / 2
        found = False
        for trial in range(1600):
            x = rng.uniform(cx - hx + radius + .004, cx + hx - radius - .004)
            y = rng.uniform(cy - hy + radius + .004, cy + hy - radius - .004)
            if _forbidden(x, y, radius + margin, keep):
                continue
            if any(math.hypot(x - p[0], y - p[1]) < radius + p[2] + .015 for p in placed):
                continue
            ob.location = (x, y, z + .0003)
            bpy.context.view_layer.update()
            lo, hi = _bbox(ob)
            box = _project(scene, _corners(lo, hi))
            u, v = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            outer = abs(u - .5) > .2 or abs(v - .5) > .2
            if box[0] < .01 or box[1] < .01 or box[2] > .99 or box[3] > .99 or box[4] <= 0:
                continue
            if idx < n_outer and not outer:
                continue
            found = True
            placed.append((x, y, radius))
            records.append({"asset_id": asset_id, "xyz": list(ob.location), "yaw": yaw, "scale": sc,
                            "bbox2d": box[:4], "outer": outer, "object_name": ob.name,
                            "size_xyz_m": [float(v) * sc for v in original_size], "prop_id": idx + 1,
                            "placement_trials": trial + 1, "design_free_radius_m": free_radius})
            ob.pass_index = idx + 1
            break
        if not found:
            raise PlacementError(f"candidate cannot place prop {idx + 1}/{n}: {asset_id}")
    state = {"props": records, "background": bg, "camera_shift": [float(scene.camera.data.shift_x), float(scene.camera.data.shift_y)],
             "reskin": spec["v2"].get("reskin", {}), "dropped_props": [], "envelope_bbox2d": camera_box[:4],
             "placement_source": "mechanism_keepout+frozen_camera+v2.seed"}
    _STATE.clear()
    _STATE.update(state)
    return state


def first_frame_quality(scene, obj_of, names, envelope, threshold=MIN_MOVING_OBJECT_PX):
    """Checks only the placed first frame; every simulated dynamic body counts, whether or not it moves later."""
    from mathutils import Vector
    threshold = float(threshold)
    if not math.isfinite(threshold) or threshold < MIN_MOVING_OBJECT_PX:
        raise ValueError(f"the minimum object size cannot be below {MIN_MOVING_OBJECT_PX} px")
    objects = {}
    for i, ob in obj_of.items():
        box = _project(scene, [ob.matrix_world @ Vector(p) for p in ob.bound_box])
        size = math.sqrt(max(0.0, (box[2]-box[0])*640*(box[3]-box[1])*360))
        objects[names[i]] = {"bbox2d": box[:4], "size_px": size}
    center = [(a+b)/2 for a,b in zip(envelope["min"], envelope["max"])]
    projected = _project(scene, [Vector(center)])
    uv = projected[:2]
    du, dv = uv[0]-.5, uv[1]-.5
    bb = _STATE["envelope_bbox2d"]
    bdu, bdv = (bb[0]+bb[2])/2-.5, (bb[1]+bb[3])/2-.5
    directions = ["right", "down-right", "down", "down-left", "left", "up-left", "up", "up-right"]
    direction = directions[int(round(math.atan2(dv,du)/(math.pi/4))) % 8] if max(abs(du),abs(dv)) > 1e-9 else "center"
    minimum = min((v["size_px"] for v in objects.values()), default=0.0)
    result = {"reference_resolution": [640,360], "object_size_metric": "sqrt(pixel_bbox_width * pixel_bbox_height)",
              "objects": objects, "minimum_object_px": minimum, "threshold_px": threshold,
              "size_pass": minimum >= threshold, "envelope_center_uv": uv,
              "envelope_offset_uv": [du,dv], "envelope_offset_max": max(abs(du),abs(dv)), "envelope_offset_direction": direction,
              "envelope_bbox_center_offset_uv": [bdu,bdv], "envelope_bbox_center_offset_max": max(abs(bdu),abs(bdv)),
              "offset_convention": "projected 3D mechanism-envelope center; max(abs(du/W),abs(dv/H)); v down",
              "source": "user MSG_06/08: own-data 983 moving objects p10=18.9px", "uses_future_trajectory": False}
    _STATE["first_frame_quality"] = result
    return result


def collision_safety(spec, obj_of, n_frames, set_pose):
    """Post-hoc collision safety only (no re-placement): union of AABBs over consecutive frames so that thin props are not skipped."""
    import bpy
    props = list(_STATE["props"])
    pboxes = {p["object_name"]: _bbox(bpy.data.objects[p["object_name"]]) for p in props}
    hit = {}
    previous = {}
    for f in range(n_frames):
        set_pose(f)
        for i, ob in obj_of.items():
            lo, hi = _bbox(ob)
            old = previous.get(i, (lo, hi))
            sweep_lo = [min(a, b) for a, b in zip(lo, old[0])]
            sweep_hi = [max(a, b) for a, b in zip(hi, old[1])]
            previous[i] = (lo, hi)
            for name, (plo, phi) in pboxes.items():
                if name not in hit and all(sweep_lo[k] <= phi[k] + .002 and sweep_hi[k] >= plo[k] - .002 for k in range(3)):
                    hit[name] = {"frame": f, "moving_object": ob.name, "reason": "trajectory_swept_aabb_safety"}
    kept = []
    for p in props:
        if p["object_name"] in hit:
            _STATE["dropped_props"].append({**p, **hit[p["object_name"]]})
            bpy.data.objects.remove(bpy.data.objects[p["object_name"]], do_unlink=True)
        else:
            p["prop_id"] = len(kept) + 1
            bpy.data.objects[p["object_name"]].pass_index = p["prop_id"]
            kept.append(p)
    _STATE["props"] = kept
    set_pose(0)
    if len(kept) < 2 or sum(p["outer"] for p in kept) < int(spec["v2"]["props"]["n_outer_min"]):
        raise PlacementError("fewer than 2 outer props remain after removing those hit by the trajectory; positions are not re-sampled")
    return _STATE


def camera_intrinsics(scene):
    """Calibrate the true principal point with Blender's projection (the sign of the lens shift is corrected for these views only)."""
    from mathutils import Vector
    from bpy_extras.object_utils import world_to_camera_view
    cam = scene.camera
    w, h = scene.render.resolution_x, scene.render.resolution_y
    center = world_to_camera_view(scene, cam, cam.matrix_world @ Vector((0, 0, -1)))
    right = world_to_camera_view(scene, cam, cam.matrix_world @ Vector((1, 0, -1)))
    up = world_to_camera_view(scene, cam, cam.matrix_world @ Vector((0, 1, -1)))
    return [[(right.x - center.x) * w, 0.0, center.x * w], [0.0, (up.y - center.y) * h, (1 - center.y) * h], [0.0, 0.0, 1.0]]


def setup_depth(scene, out_dir, sid):
    """Write the raw 32-bit Z of the first frame and the non-anti-aliased object index; later frames skip the compositor."""
    import bpy
    scene.view_layers[0].use_pass_z = True
    scene.view_layers[0].use_pass_object_index = True
    scene.use_nodes = True
    nt = scene.node_tree
    nt.nodes.clear()
    layers = nt.nodes.new("CompositorNodeRLayers")
    composite = nt.nodes.new("CompositorNodeComposite")
    nt.links.new(layers.outputs["Image"], composite.inputs["Image"])
    nodes = []
    for socket, tag in (("Depth", "depth0_ray"), ("IndexOB", "props0")):
        node = nt.nodes.new("CompositorNodeOutputFile")
        node.base_path = str(out_dir)
        node.format.file_format = "OPEN_EXR"
        node.format.color_mode = "RGB"
        node.format.color_depth = "32"
        node.format.exr_codec = "ZIP"
        node.file_slots[0].path = f"{sid}__{tag}_"
        nt.links.new(layers.outputs[socket], node.inputs[0])
        nodes.append((tag, node))
    return nodes


def save_depth(scene, out_dir, sid, nodes):
    import bpy
    import numpy as np
    h, w = scene.render.resolution_y, scene.render.resolution_x
    arrays = {}
    for tag, node in nodes:
        p = Path(out_dir) / f"{sid}__{tag}_{scene.frame_current:04d}.exr"
        im = bpy.data.images.load(str(p), check_existing=False)
        arr = np.asarray(im.pixels[:], dtype=np.float32).reshape(h, w, im.channels)[::-1, :, 0].copy()
        arrays[tag] = arr
        bpy.data.images.remove(im)
    raw_z = arrays["depth0_ray"]
    valid = np.isfinite(raw_z) & (raw_z > 0) & (raw_z < float(scene.camera.data.clip_end))
    K = camera_intrinsics(scene)
    yy, xx = np.mgrid[:h, :w]
    ray_factor = np.sqrt(1 + ((xx + .5 - K[0][2]) / K[0][0]) ** 2 + ((yy + .5 - K[1][2]) / K[1][1]) ** 2)
    z = np.where(valid, raw_z, 0).astype(np.float32)
    ray = np.where(valid, raw_z * ray_factor, 0).astype(np.float32)
    mask = np.rint(arrays["props0"]).astype(np.uint16)
    if mask.max(initial=0) > len(_STATE["props"]):
        raise ValueError("unknown index in the props ID pass")
    for tag, value in (("depth0", z), ("depth0_ray", ray), ("props0", mask)):
        path = Path(out_dir) / f"{sid}__{tag}.npy"
        with path.open("xb") as f:
            np.save(f, value, allow_pickle=False)
    _STATE["depth"] = {"file": f"{sid}__depth0.npy", "ray_file": f"{sid}__depth0_ray.npy", "props_mask_file": f"{sid}__props0.npy",
                       "shape": [h, w], "units": "m", "convention": "OpenCV camera positive z", "raw_pass": "Blender 4.2.1 Cycles Z, axial_z",
                       "raw_pass_file": f"{sid}__depth0.npy", "ray_semantics": "derived Euclidean ray distance = axial_z * pixel_ray_norm",
                       "invalid": 0.0, "mask_background": 0, "mask_ids": "1..n in v2.props order", "anti_aliasing": False,
                       "alpha_threshold": float(scene.view_layers[0].pass_alpha_threshold), "pixel_centers": "x+0.5,y+0.5",
                       "source": "https://docs.blender.org/manual/en/4.2/render/layers/passes.html"}
    scene.use_nodes = False
    return _STATE["depth"]


def state():
    return _STATE
