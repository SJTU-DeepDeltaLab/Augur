"""Render a simulated pose sequence to video frames in Blender.

Re-uses the scene construction of scene_builder.py (materials, lights, camera, background), so the first rendered frame
is the same image as the design-time preview: the conditioning frame is the first frame of the video.

The camera is solved from the design envelope only, never from the simulated outcome (no outcome leakage through the
framing). Optional modes: visibility check of the whole clip (--vis_check / --vis_only, used for camera selection),
camera pools (--cam_pool), condition passes.

Usage (inside Blender):
  blender -b --python chainreaction/render/blender/render_rollout.py -- --spec <spec.json> --rollout <rollout.npz> \\
      --out <dir> --engine CYCLES --samples 128 --scale 1.0 --persistent 1
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

REPO = Path(os.environ.get("CHAINREACTION_ROOT", Path(__file__).resolve().parents[3])).resolve()
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> int:
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    a = {}
    for i, t in enumerate(argv):
        if t.startswith("--"):
            val = argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith("--") else "1"
            a[t[2:]] = val
            a[t[2:].replace("-", "_")] = val
    spec_path, roll_path, out_dir = Path(a["spec"]), Path(a["rollout"]), Path(a["out"])
    engine = a.get("engine", "EEVEE").upper()
    cond = bool(a.get("cond_buffers", False))
    KNOWN = {"spec", "rollout", "out", "name", "engine", "samples", "scale", "seed",
             "jitter", "fps", "seconds", "settle", "cond_buffers",
             "max_frames", "persistent", "adaptive", "adaptive_threshold",
             "vis_check", "vis_max_occ", "vis_abs_occ", "vis_step", "vis_only", "vis_floor", "cam_pool", "min_object_px", "render_first_frame_only", "threads"}
    unknown = sorted(k for k in a if "-" not in k and k not in KNOWN)
    if unknown:
        raise ValueError(f"unknown arguments of the first-frame renderer: {unknown}")
    samples = int(a.get("samples", 64))
    scale = float(a.get("scale", 1.0))
    max_frames = int(a.get("max_frames", 0))
    first_frame_only = a.get("render_first_frame_only", "0") == "1"
    if a.get('render_first_frame_only','0') not in ('0','1'):
        raise ValueError('render_first_frame_only accepts only 0/1')
    persist = a.get("persistent", "0") == "1"
    threads = int(a.get("threads", 0))
    if threads<0:raise ValueError('threads must be >= 0 (0 = Blender\'s command-line setting)')

    import numpy as np
    import bpy
    from mathutils import Quaternion, Vector
    import scene_builder as P

    spec = json.loads(spec_path.read_text())
    is_v2 = spec.get("v2") is not None
    if is_v2:
        import render_support as V2
        a.setdefault("vis_check", "1")
        a.setdefault("vis_max_occ", "0.2")
        if unknown:
            raise ValueError(f"unknown renderer arguments: {unknown}")
        if cond:
            raise ValueError("first-frame depth and static-prop index are not combined with the condition buffers")
    data = np.load(roll_path, allow_pickle=False)
    pos, quat, names = data["positions"], data["quaternions"], [str(x) for x in data["names"]]
    fps = int(data["fps"])
    n_frames = len(pos) if max_frames <= 0 else min(len(pos), max_frames)

    gates = {**P.DEFAULT_GATES, **spec.get("gates", {})}
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        P.build_and_render(spec, out_dir / "_t0probe", gates, render=False)
    except ValueError as e:
        if is_v2 and isinstance(e, V2.PlacementError):
            (out_dir / f"{spec['scene_id']}__visfail.json").write_text(json.dumps({"reason": str(e), "stage": "v2_placement", "v2_reject": "placement"}, ensure_ascii=False))
            return 7
        raise

    scene = bpy.context.scene
    try:
        scene.render.use_persistent_data = persist
    except AttributeError:
        pass
    if threads > 0:
        scene.render.threads_mode = "FIXED"
        scene.render.threads = threads
    if engine == "CYCLES":
        scene.render.engine = "CYCLES"
        scene.cycles.samples = samples
        scene.cycles.use_denoising = True
        if a.get("adaptive", "0") == "1":
            scene.cycles.use_adaptive_sampling = True
            scene.cycles.adaptive_threshold = float(a.get("adaptive_threshold", 0.01))
            scene.cycles.adaptive_min_samples = 0
        else:
            scene.cycles.use_adaptive_sampling = False
        denoise_gpu = a.get("denoise_gpu", "1") == "1"
        try:
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
        except Exception:  # noqa: BLE001
            pass
        try:
            scene.cycles.denoising_use_gpu = denoise_gpu
            if bool(scene.cycles.denoising_use_gpu) != denoise_gpu:
                print("[render] warning: GPU denoising was not enabled, denoising on the CPU (about 2.4 times slower)", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[render] warning: this Blender does not support the GPU denoising switch ({e}); denoising on the CPU", flush=True)
        picked = None
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            for backend in ("OPTIX", "CUDA"):
                prefs.compute_device_type = backend
                prefs.get_devices()
                gpus = [d for d in prefs.devices if d.type == backend]
                print(f"[render] probing {backend}: {[(d.name, d.type) for d in prefs.devices]}", flush=True)
                if gpus:
                    for d in prefs.devices:
                        d.use = (d.type == backend)
                    scene.cycles.device = "GPU"
                    picked = backend
                    print(f"[render] Cycles backend {backend}: {[d.name for d in gpus]}", flush=True)
                    break
        except Exception as e:  # noqa: BLE001
            print(f"[render] enabling the GPU failed: {e}", flush=True)
        if picked is None:
            if a.get("allow_cpu", "0") == "1":
                print("[render] warning: no GPU; continuing on the CPU because of --allow_cpu (very slow)", flush=True)
            else:
                print("[render] FATAL no usable OptiX/CUDA device; not falling back to the CPU silently (add --allow_cpu 1 to use the CPU)", flush=True)
                return 8
        print(f"[render] engine={engine} backend={picked or 'CPU'} samples={samples} persistent={persist} threads={threads or 'auto'}", flush=True)
    else:
        scene.eevee.taa_render_samples = samples
    W, H = spec.get("render", {}).get("resolution_px", [1280, 720])
    scene.render.resolution_x = int(W * scale)
    scene.render.resolution_y = int(H * scale)

    obj_of = {}
    for i, nm in enumerate(names):
        key = nm
        if nm == "trigger":
            for cand in ("trigger_ball", "trigger_slider", "trigger_bob", "trigger_sled"):
                if cand in bpy.data.objects:
                    key = cand
                    break
        ob = bpy.data.objects.get(key)
        if ob is not None:
            ob.rotation_mode = "QUATERNION"
            obj_of[i] = ob
    missing = [names[i] for i in range(len(names)) if i not in obj_of]
    if missing:
        print(f"[render] warning: these trajectory objects are not in the scene and stay still: {missing}")
        if is_v2:
            raise ValueError(f"trajectory objects missing in the scene: {missing}")

    frames_dir = out_dir / f"{spec['scene_id']}__frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    scene.render.image_settings.file_format = "PNG"
    if cond:
        vl = bpy.context.view_layer
        vl.use_pass_normal = True
        vl.use_pass_position = True
        vl.use_pass_object_index = True
        scene.render.filter_size = 0.0
        scene.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
        scene.render.image_settings.color_depth = "32"
        scene.render.image_settings.exr_codec = "ZIP"
        if engine != "CYCLES":
            print(f"[cond] condition-pass mode requires CYCLES, got {engine} (EEVEE has no IndexOB pass, the tracking ids would be missing); re-run with --engine CYCLES")
            return 4
        print("[cond] condition-pass mode: Normal + Position + IndexOB, filter_size=0, EXR float32 (CYCLES)")

    cam = scene.camera
    RW, RH = scene.render.resolution_x, scene.render.resolution_y
    cd = cam.data
    sw, sh = cd.sensor_width, cd.sensor_height
    fit = cd.sensor_fit
    if fit == "AUTO":
        fit = "HORIZONTAL" if RW >= RH else "VERTICAL"
    f_px = cd.lens / sw * RW if fit == "HORIZONTAL" else cd.lens / sh * RH
    K = [[f_px, 0.0, RW / 2.0 + cd.shift_x * max(RW, RH)],
         [0.0, f_px, RH / 2.0 - cd.shift_y * max(RW, RH)],
         [0.0, 0.0, 1.0]]
    if is_v2:
        K = V2.camera_intrinsics(scene)
    mw = cam.matrix_world
    from mathutils import Matrix
    w2c = (mw @ Matrix.Diagonal((1.0, -1.0, -1.0, 1.0))).inverted()
    camera_block = {
        "intrinsics": {"K": K, "f_px": round(f_px, 4), "lens_mm": cd.lens,
                       "sensor_mm": [sw, sh], "sensor_fit": fit,
                       "resolution_px": [RW, RH], "pixel_aspect": 1.0,
                       "convention": "OpenCV pinhole: x right, y down, z forward; no distortion"},
        "extrinsics_world_to_camera": [[round(float(v), 8) for v in row] for row in w2c],
        "blender_matrix_world": [[round(float(v), 8) for v in row] for row in mw],
        "location_m": [round(float(v), 6) for v in cam.location],
        "dof": {"use": bool(cd.dof.use_dof), "focus_distance_m": round(float(cd.dof.focus_distance), 4),
                "fstop": round(float(cd.dof.aperture_fstop), 3)},
        "static": True,
        "projection": "u,v,w = K @ (R|t) @ [X,Y,Z,1];  px = u/w, py = v/w",
    }

    from bpy_extras.object_utils import world_to_camera_view

    def bbox2d(ob):
        xs, ys, zs = [], [], []
        for c in ob.bound_box:
            p = ob.matrix_world @ Vector(c)
            co = world_to_camera_view(scene, cam, p)
            xs.append(co.x)
            ys.append(1.0 - co.y)
            zs.append(co.z)
        return [round(min(xs), 5), round(min(ys), 5), round(max(xs), 5), round(max(ys), 5),
                round(min(zs), 4)]
    if cond:
        idx_map = {}
        for i, ob in obj_of.items():
            ob.pass_index = i + 1
            idx_map[names[i]] = i + 1
        print(f"[cond] object index {idx_map}")
        miss = [names[i] for i in range(len(names)) if i not in obj_of]
        if miss:
            print(f"[cond] these objects are not in the scene, the condition passes will lack them: {miss}")
            return 3
    tracks_2d = {names[i]: [] for i in obj_of}

    tr = spec.get("trigger", {})
    is_pend = tr.get("kind") == "pendulum"
    pend_rod = {o["logical_id"]: o["pivot_m"] for o in spec.get("objects", [])
                if o.get("rod_length_m")}
    t_start = time.time()

    def set_pose(f):
        """Place all objects at their trajectory pose of frame f (shared by rendering and the visibility check)."""
        for i, ob in obj_of.items():
            if is_pend and names[i] == "trigger":
                piv = Vector(tr["pivot_m"])
                q = Quaternion([float(v) for v in quat[f, i]])
                ob.location = piv + q @ Vector((0.0, 0.0, -float(tr["rod_length_m"])))
                ob.rotation_quaternion = q
                rod = bpy.data.objects.get("trigger_rod")
                if rod is not None:
                    d = ob.location - piv
                    rod.location = (piv + ob.location) / 2.0
                    rod.rotation_mode = "QUATERNION"
                    rod.rotation_quaternion = d.to_track_quat("Z", "Y")
                continue
            ob.location = tuple(float(v) for v in pos[f, i])
            ob.rotation_quaternion = Quaternion([float(v) for v in quat[f, i]])
            _rl = pend_rod.get(names[i])
            if _rl is not None:
                _rod = bpy.data.objects.get(f"rod_{names[i]}")
                if _rod is not None:
                    _piv = Vector(_rl)
                    _d = ob.location - _piv
                    _rod.location = (_piv + ob.location) / 2.0
                    _rod.rotation_mode = "QUATERNION"
                    _rod.rotation_quaternion = _d.to_track_quat("Z", "Y")
        bpy.context.view_layer.update()

    if is_v2:
        set_pose(0)
        _quality = V2.first_frame_quality(scene, obj_of, names, P._design_envelope(spec), float(a.get("min_object_px", V2.MIN_MOVING_OBJECT_PX)))
        if not _quality["size_pass"]:
            (out_dir / f"{spec['scene_id']}__visfail.json").write_text(json.dumps({"stage": "first_frame_size", "v2_reject": "first_frame_size",
                "reason": f"smallest moving object in the first frame {_quality['minimum_object_px']:.4f}px < {_quality['threshold_px']:.4f}px",
                "first_frame_quality": _quality}, ensure_ascii=False))
            return 7
        if min(_quality["envelope_offset_max"], _quality["envelope_bbox_center_offset_max"]) < .10:
            (out_dir / f"{spec['scene_id']}__visfail.json").write_text(json.dumps({"stage": "first_frame_offset", "v2_reject": "first_frame_offset",
                "reason": "policy B requires both the 3D envelope centre and the projected box centre to be offset by >= 0.10",
                "first_frame_quality": _quality}, ensure_ascii=False))
            return 7
        try:
            V2.collision_safety(spec, obj_of, n_frames, set_pose)
        except V2.PlacementError as e:
            (out_dir / f"{spec['scene_id']}__visfail.json").write_text(json.dumps({"reason": str(e), "stage": "v2_collision", "v2_reject": "collision", "v2": V2.state()}, ensure_ascii=False))
            return 7
    vis_report = None
    if a.get("vis_check", "0") == "1" or a.get("cam_pool"):
        vis_max = float(a.get("vis_max_occ", 0.3))
        vis_abs = float(a.get("vis_abs_occ", 0.6))
        vis_step = max(1, int(a.get("vis_step", 6)))
        if is_v2:
            vis_step = 1
        cam_loc = cam.matrix_world.translation.copy()
        top_z = float((spec.get("workbench") or {}).get("top_z_m", -1e9))
        fr_chk = sorted(set(list(range(0, n_frames, vis_step)) + [n_frames - 1]))
        _tv = time.time()
        surf = {}
        for i, ob in obj_of.items():
            me = ob.data
            cs = [pl.center.copy() for pl in me.polygons] if hasattr(me, "polygons") else []
            vv = [v.co.copy() for v in me.vertices] if hasattr(me, "vertices") else []
            cs = cs[:: max(1, len(cs) // 60)] if len(cs) > 60 else cs
            vv = vv[:: max(1, len(vv) // 40)] if len(vv) > 40 else vv
            surf[i] = cs + vv

        def occ_along(deps, ob, pts, origin_of):
            """Visible / occluded counts of a set of world points (back faces excluded); origin_of(p) gives the ray origin (camera
                position, or a far point for orthographic projection). Returns (visible, occluded, {occluder: points}).
            """
            n_vis = n_occ = 0
            by = {}
            for p in pts:
                o = origin_of(p)
                dv = p - o
                dist = dv.length
                hit, loc, _n, _ix, hob, _m = scene.ray_cast(deps, o, dv.normalized(), distance=max(dist - 1e-4, 1e-4))
                if is_v2 and hit and hob is not None and hob.name.startswith("v2_prop_"):
                    n_occ += 1
                    by[hob.name] = by.get(hob.name, 0) + 1
                    continue
                if not hit or (loc - p).length < 0.02:
                    n_vis += 1
                elif hob is not None and hob.name == ob.name:
                    continue
                else:
                    n_occ += 1
                    k = hob.name if hob is not None else "?"
                    by[k] = by.get(k, 0) + 1
            return n_vis, n_occ, by

        def pts_of(i, ob):
            mw = ob.matrix_world
            return [q for q in (mw @ v for v in surf[i]) if q.z >= top_z + 0.002]

        floor_f = a.get("vis_floor")
        floor_clip = None
        if floor_f and Path(floor_f).exists():
            try:
                _fl = json.loads(Path(floor_f).read_text())
                if _fl.get("frames") == fr_chk:
                    floor_clip = float(_fl["floor_clip"])
            except Exception:                                        # noqa: BLE001
                floor_clip = None
        if floor_clip is None:
            _ma = float((spec.get("camera") or {}).get("motion_axis_deg", 0.0))
            _pd = []
            for e in (15, 35):
                for dl in (30, 50, 70, 90, 110, 130, 150):
                    for sg in (1, -1):
                        z = math.radians(_ma + sg * dl)
                        _pd.append(Vector((math.cos(math.radians(e)) * math.cos(z), math.cos(math.radians(e)) * math.sin(z), math.sin(math.radians(e)))))
            _bd = bpy.data.objects.get("backdrop")
            _v2_floor_props = []
            if is_v2:
                for _prop in V2.state()["props"]:
                    _ob = bpy.data.objects[_prop["object_name"]]
                    _v2_floor_props.append((_ob, _ob.location.copy()))
                    _ob.location.z -= 1000.0
            _bd_loc = _bd.location.copy() if _bd is not None else None
            if _bd is not None:
                _bd.location = (_bd_loc.x, _bd_loc.y, _bd_loc.z - 1000.0)
            worst_d = [0.0] * len(_pd)
            for f in fr_chk:
                set_pose(f)
                deps = bpy.context.evaluated_depsgraph_get()
                deps.update()
                for i, ob in obj_of.items():
                    pts = pts_of(i, ob)
                    for k, d in enumerate(_pd):
                        nv, no, _b = occ_along(deps, ob, pts, lambda p, d=d: p + d * 2.0)
                        worst_d[k] = max(worst_d[k], no / max(1, nv + no))
            if _bd is not None:
                _bd.location = _bd_loc
                bpy.context.view_layer.update()
            for _ob, _loc in _v2_floor_props:
                _ob.location = _loc
            if _v2_floor_props:
                bpy.context.view_layer.update()
            floor_clip = round(min(worst_d, default=0.0), 4)
            if floor_f:
                Path(floor_f).write_text(json.dumps({"frames": fr_chk, "floor_clip": floor_clip, "worst_by_dir": [round(x, 4) for x in worst_d]}))
        _t_floor = time.time() - _tv

        v2_prop_occlusions = []
        v2_visibility_samples = []
        def cam_pass(cam_obj):
            c_loc = cam_obj.matrix_world.translation.copy()
            w_abs = {names[i]: 0.0 for i in obj_of}
            w_at = {names[i]: -1 for i in obj_of}
            w_by = {names[i]: {} for i in obj_of}
            for f in fr_chk:
                set_pose(f)
                deps = bpy.context.evaluated_depsgraph_get()
                deps.update()
                for i, ob in obj_of.items():
                    pts = pts_of(i, ob)
                    inside, n_out = [], 0
                    for q in pts:
                        co = world_to_camera_view(scene, cam_obj, q)
                        if 0.0 <= co.x <= 1.0 and 0.0 <= co.y <= 1.0 and co.z > 0:
                            inside.append(q)
                        else:
                            n_out += 1
                    nv, no, by = occ_along(deps, ob, inside, lambda p: c_loc)
                    if is_v2:
                        _blocked = {k: v for k, v in by.items() if k.startswith("v2_prop_")}
                        if _blocked:
                            v2_prop_occlusions.append({"frame": f, "object": names[i], "occluders": _blocked})
                        v2_visibility_samples.append({"frame": f, "object": names[i], "visible": nv,
                            "physical_occluded": no, "props_occluded": sum(_blocked.values()),
                            "out_of_frame": n_out, "surface_points": len(pts), "occluders": dict(by)})
                    occ = (no + n_out) / max(1, nv + no + n_out)
                    if n_out:
                        by["_out_of_frame"] = n_out
                    nm = names[i]
                    if occ > w_abs[nm]:
                        w_abs[nm], w_at[nm], w_by[nm] = occ, f, by
            return w_abs, w_at, w_by

        if a.get("cam_pool"):
            pool = json.loads(Path(a["cam_pool"]).read_text())
            _bd = bpy.data.objects.get("backdrop")
            if _bd is not None:
                _bd.location = (_bd.location.x, _bd.location.y, _bd.location.z - 1000.0)
            env = P._design_envelope(spec)
            W_, H_ = scene.render.resolution_x, scene.render.resolution_y
            res = []
            for c in pool:
                cs = dict(spec.get("camera") or {})
                cs.update(azimuth_mode="fixed", azimuth_deg=c["azimuth_deg"], elevation_deg=c["elevation_deg"], lens_mm=c["lens_mm"],
                          target_fill=c["target_fill"])
                cs.pop("azimuth_offset_deg", None)
                cam.data.lens = float(c["lens_mm"])
                P._place_camera_auto(cam, cam.data, env, cs, W_, H_, scene, None)
                bpy.context.view_layer.update()
                w_abs, w_at, w_by = cam_pass(cam)
                om = max(w_abs.values(), default=0.0)
                wk = max(w_abs, key=w_abs.get) if w_abs else None
                res.append({"occ_max": round(om, 3), "excess": round(max(0.0, om - floor_clip), 3), "worst_obj": wk,
                            "worst_at": w_at.get(wk), "occluders": w_by.get(wk), "cam_loc": [round(float(v), 4) for v in cam.location]})
            (out_dir / f"{spec['scene_id']}__campool.json").write_text(json.dumps(
                {"scene_id": spec["scene_id"], "floor_clip": floor_clip, "frames_checked": len(fr_chk), "n_objects": len(obj_of),
                 "seconds": round(time.time() - _tv, 2), "seconds_floor": round(_t_floor, 2), "results": res}, ensure_ascii=False))
            print(f"[vis] camera pool {len(pool)} cameras, floor {floor_clip}, {time.time() - _tv:.1f}s", flush=True)
            return 0

        cam_loc = cam.matrix_world.translation.copy()
        worst_abs, worst_at, worst_by = cam_pass(cam)
        if is_v2:
            for f in range(n_frames):
                if f in fr_chk:
                    continue
                set_pose(f)
                deps = bpy.context.evaluated_depsgraph_get()
                deps.update()
                for i, ob in obj_of.items():
                    pts = pts_of(i, ob)
                    _, _, by = occ_along(deps, ob, pts, lambda p: cam_loc)
                    blocked = {k: v for k, v in by.items() if k.startswith("v2_prop_")}
                    if blocked:
                        v2_prop_occlusions.append({"frame": f, "object": names[i], "occluders": blocked})
        occ_max = max(worst_abs.values(), default=0.0)
        vis_report = {"excess_max": round(max(0.0, occ_max - floor_clip), 3), "occ_max": round(occ_max, 3), "floor_clip": floor_clip,
                      "max_occ": {k: round(v, 3) for k, v in worst_abs.items()}, "at_frame": worst_at, "occluders": worst_by,
                      "frames_checked": len(fr_chk), "threshold_excess": vis_max, "threshold_abs": vis_abs,
                      "seconds": round(time.time() - _tv, 2), "seconds_floor": round(_t_floor, 2)}
        print(f"[vis] visibility check over {len(fr_chk)} frames: max occlusion per object {vis_report['max_occ']}; worst over the clip {vis_report['occ_max']} (limit {vis_abs}); best fixed direction {floor_clip}; excess {vis_report['excess_max']} (limit {vis_max}); {vis_report['seconds']}s (floor {vis_report['seconds_floor']}s)", flush=True)
        if is_v2:
            vis_report["v2_prop_occlusions"] = v2_prop_occlusions
            vis_report["v2_props_frames_checked"] = n_frames
            vis_report["v2_props_surface_sampling"] = "mesh face centers (up to 60) + vertices (up to 40), each frame"
            vis_report["v2_all_frames"] = True
            vis_report["v2_floor_frames_checked"] = len(fr_chk)
            vis_report["v2_required_thresholds"] = {"excess": .2, "absolute": .6}
            vis_report["v2_visibility_samples"] = v2_visibility_samples
        if vis_report["excess_max"] > vis_max or vis_report["occ_max"] > vis_abs or (is_v2 and v2_prop_occlusions):
            if is_v2:
                vis_report["v2_reject"] = "props_occlusion" if v2_prop_occlusions else "original_visibility"
                vis_report["stage"] = vis_report["v2_reject"]
                vis_report["reason"] = ("prop occludes a dynamic surface sample in at least one frame" if v2_prop_occlusions
                                        else "full-frame mechanism visibility exceeds excess 0.2 or absolute 0.6")
            (out_dir / f"{spec['scene_id']}__visfail.json").write_text(json.dumps({**vis_report, "camera": camera_block}, ensure_ascii=False))
            print("[vis] an object is occluded too much; not rendering (exit code 7)", flush=True)
            return 7
        if a.get("vis_only", "0") == "1":
            (out_dir / f"{spec['scene_id']}__vis.json").write_text(json.dumps({**vis_report, "camera": camera_block,
                **({"v2": V2.state()} if is_v2 else {})}, ensure_ascii=False))
            if not first_frame_only:
                return 0

    if is_v2:
        depth_nodes = V2.setup_depth(scene, out_dir, spec["scene_id"])
        frame_seconds = []
    rendered_frames = 1 if first_frame_only else n_frames
    for f in range(rendered_frames):
        set_pose(f)
        for i, ob in obj_of.items():
            tracks_2d[names[i]].append(bbox2d(ob))
        scene.render.filepath = str(frames_dir / (f"c{f:04d}.exr" if cond else f"f{f:04d}.png"))
        _t = time.time()
        bpy.ops.render.render(write_still=True)
        dt_f = time.time() - _t
        if is_v2:
            frame_seconds.append(dt_f)
            if f == 0:
                V2.save_depth(scene, out_dir, spec["scene_id"], depth_nodes)
        if f < 3 or f % 10 == 0 or f == n_frames - 1:
            el = time.time() - t_start
            print(f"[render] frame {f+1}/{rendered_frames} (visibility checked on {n_frames} frames)  this frame {dt_f:.1f}s  elapsed {el/60:.1f} min  about {(el/(f+1))*(rendered_frames-f-1)/60:.1f} min left", flush=True)

    print(f"[render] DONE {rendered_frames} frames @ {fps}fps -> {frames_dir}")
    (out_dir / f"{spec['scene_id']}__render.json").write_text(json.dumps(
        {"scene_id": spec["scene_id"], "frames": rendered_frames, "motion_frames_checked": n_frames, "first_frame_preflight_only": first_frame_only, "fps": fps,
         "engine": engine, "samples": samples,
         "resolution": [scene.render.resolution_x, scene.render.resolution_y],
         "render_scale": scale, "persistent_data": persist,
         "blender_version": ".".join(str(v) for v in bpy.app.version),
         "cycles_device": (getattr(scene.cycles, "device", None) if engine == "CYCLES" else None),
         "denoising": (bool(scene.cycles.use_denoising) if engine == "CYCLES" else None),
         "color_management": {"view_transform": scene.view_settings.view_transform,
                              "look": scene.view_settings.look,
                              "exposure": round(float(scene.view_settings.exposure), 4),
                              "gamma": round(float(scene.view_settings.gamma), 4)},
         "camera": camera_block,
         "visibility": vis_report,
         "tracks_2d": {"format": "[x0,y0,x1,y1,nearest_depth_m] normalised to 0-1, y down",
                       "per_object": tracks_2d},
         "frames_dir": str(frames_dir),
         **({"v2": {**V2.state(), "frame_seconds": frame_seconds}} if is_v2 else {})}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
