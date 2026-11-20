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
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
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
             "max_frames", "persistent", "adaptive", "adaptive_threshold"}
    unknown = sorted(k for k in a if "-" not in k and k not in KNOWN)
    if unknown:
        print(f"[render] warning: unknown arguments {unknown} (misspelt?); they have no effect")
    samples = int(a.get("samples", 64))
    scale = float(a.get("scale", 1.0))
    max_frames = int(a.get("max_frames", 0))
    persist = a.get("persistent", "0") == "1"
    threads = int(a.get("threads", 0))

    import numpy as np
    import bpy
    from mathutils import Quaternion, Vector
    import scene_builder as P

    spec = json.loads(spec_path.read_text())
    data = np.load(roll_path, allow_pickle=False)
    pos, quat, names = data["positions"], data["quaternions"], [str(x) for x in data["names"]]
    fps = int(data["fps"])
    n_frames = len(pos) if max_frames <= 0 else min(len(pos), max_frames)

    gates = {**P.DEFAULT_GATES, **spec.get("gates", {})}
    P.build_and_render(spec, out_dir / "_t0probe", gates, render=False)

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

    for f in range(n_frames):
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
        for i, ob in obj_of.items():
            tracks_2d[names[i]].append(bbox2d(ob))
        scene.render.filepath = str(frames_dir / (f"c{f:04d}.exr" if cond else f"f{f:04d}.png"))
        _t = time.time()
        bpy.ops.render.render(write_still=True)
        dt_f = time.time() - _t
        if f < 3 or f % 10 == 0 or f == n_frames - 1:
            el = time.time() - t_start
            print(f"[render] frame {f+1}/{n_frames}  this frame {dt_f:.1f}s  elapsed {el/60:.1f} min  about {(el/(f+1))*(n_frames-f-1)/60:.1f} min left", flush=True)

    print(f"[render] DONE {n_frames} frames @ {fps}fps -> {frames_dir}")
    (out_dir / f"{spec['scene_id']}__render.json").write_text(json.dumps(
        {"scene_id": spec["scene_id"], "frames": n_frames, "fps": fps,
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
         "tracks_2d": {"format": "[x0,y0,x1,y1,nearest_depth_m] normalised to 0-1, y down",
                       "per_object": tracks_2d},
         "frames_dir": str(frames_dir)}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
