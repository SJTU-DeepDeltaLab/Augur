"""Per-view prompt fields of the off-center views: given an existing metadata row and a new camera, recompute the prompt
fields of the clip for that camera (left/right and near/far in the camera frame, camera words, room and props sentences,
object appearance names, lens-shift midline).

    from chainreaction.prompts.offcenter import prompt_fields_for_view, row_for_view, fields_from_render_json
    f = prompt_fields_for_view(row, world_to_camera_4x4, intrinsics)      # only the prompt-related fields
"""
from __future__ import annotations

import copy
import json
import math
import pathlib

import numpy as np

from chainreaction.prompts.offcenter_materials import MAT, TABLE, _is_obj_contact
from chainreaction.prompts.offcenter_geometry import BOARD_IDS, LAT_MIN, ORD, PROMPT_VERSION, RIDGE_PAST, STILL_BOB_DEG, Board, _an, _cap, _cyl, _deg, _desc, _half_along, _mm, _noun, _rolls, _side_y, _tip_deg, _unit, _upright

DATASET_ROOT = pathlib.Path("data/sideview")
SENSOR_W_MM = 36.0
EPS_DIR = 0.02
ELEV_WELL_ABOVE = 32.0


def _snap(v: float) -> float:
    """Snap floating-point noise of order 1e-7 to 0 (+0.0) so that axis-aligned cameras give exact 0 / +-1."""
    return 0.0 if abs(v) < 1e-6 else float(v) + 0.0


class View:
    """Left/right and near/far frame of a camera on the table: right(r) = horizontal unit vector of the camera +x axis (image
        right), far(f) = horizontal unit vector of the camera +z axis (view direction); cx(p) = r . p_xy (> 0 on the right),
        cy(p) = f . p_xy (> 0 farther from the camera), relative to the world origin.
    """

    def __init__(self, world_to_camera, intrinsics=None, *, motion_axis_deg: float = 0.0,
                 elevation_deg: float | None = None, lens_mm: float | None = None):
        E = np.asarray(world_to_camera, float).reshape(4, 4)
        R = E[:3, :3]
        fz = np.array([float(R[2, 0]), float(R[2, 1])])
        n = math.hypot(*fz)
        if n < 1e-6:
            raise ValueError("camera looks straight down: no horizontal view direction, left/right and near/far undefined")
        fx_, fy_ = _snap(fz[0] / n), _snap(fz[1] / n)
        if fx_ == 0.0:
            fy_ = 1.0 if fy_ > 0 else -1.0
        elif fy_ == 0.0:
            fx_ = 1.0 if fx_ > 0 else -1.0
        self.f = (fx_, fy_)
        self.r = (fy_ + 0.0, -fx_ + 0.0)
        rx = np.array([float(R[0, 0]), float(R[0, 1])])
        if np.linalg.norm(rx) < 0.9 or float(np.dot(rx / np.linalg.norm(rx), self.r)) < 0.999:
            raise ValueError("camera has roll or is not in the OpenCV convention (x right, y down, z forward): image right is not horizontal")
        self.E = E
        self.C = -R.T @ E[:3, 3]
        self.x_ref = _snap(self.cx(self.C))
        self.intrinsics = _intrinsics_dict(intrinsics) if intrinsics is not None else None
        self.K = None if self.intrinsics is None else np.asarray(self.intrinsics["K"], float)
        self.az = math.degrees(math.atan2(-fy_, -fx_)) + 0.0
        self.motion_axis_deg = float(motion_axis_deg)
        self.delta = (self.az - self.motion_axis_deg + 180.0) % 360.0 - 180.0
        el = math.degrees(math.asin(max(-1.0, min(1.0, -float(R[2, 2])))))
        self.el = float(elevation_deg) if elevation_deg is not None else round(el, 2)
        if lens_mm is not None:
            self.lens = float(lens_mm)
        elif self.intrinsics is not None and self.intrinsics.get("lens_mm") is not None:
            self.lens = float(self.intrinsics["lens_mm"])
        elif self.K is not None:
            w = float((self.intrinsics.get("resolution_px") or [2 * self.K[0, 2]])[0])
            self.lens = round(float(self.K[0, 0]) * SENSOR_W_MM / w, 2)
        else:
            self.lens = None
        self.claims = []
        self.top = 0.0

    def cx(self, v) -> float:
        return self.r[0] * float(v[0]) + self.r[1] * float(v[1])

    def cy(self, v) -> float:
        return self.f[0] * float(v[0]) + self.f[1] * float(v[1])

    def is_original_side(self) -> bool:
        return self.r == (1.0, 0.0) and self.f == (0.0, 1.0)

    def angle_words(self) -> str:
        phi = abs(abs(self.delta) - 90.0)
        if phi <= 15.0:
            return "from the side"
        if phi <= 45.0:
            return "at an angle from the side"
        if phi <= 75.0:
            return "at an angle from one end"
        return "from one end"

    def height_words(self) -> str:
        return "slightly above" if self.el <= ELEV_WELL_ABOVE else "from well above"

    def _p3(self, p):
        p = [float(v) for v in p]
        return p if len(p) == 3 else p[:2] + [self.top]

    def claim(self, kind: str, word: str, a, b, tag: str):
        """kind='lr': a is image-left/right of b; 'nf': a is nearer/farther than b (camera z); 'lr0'/'nf0': a relative to the
            dividing plane through the origin, b is the corresponding point on that plane.
        """
        self.claims.append({"kind": kind, "word": word, "a": self._p3(a), "b": None if b is None else self._p3(b), "tag": tag})

    def dir_claim(self, word: str, at, vec2, tag: str):
        """Directional claims: 2 cm from `at` along the horizontal vector vec2 goes towards `word` in the image."""
        at3 = self._p3(at)
        u = _unit(np.asarray([float(vec2[0]), float(vec2[1])], float))
        a = [at3[0] + EPS_DIR * float(u[0]), at3[1] + EPS_DIR * float(u[1]), at3[2]]
        kind = "lr" if word in ("left", "right") else "nf"
        self.claims.append({"kind": kind, "word": word, "a": a, "b": at3, "tag": tag})

    def lr0(self, p, tag: str) -> str:
        """Whether an object is in the left or right half of the image (divided by the image midline, see x_ref); for the
            original camera identical to the original "left if x < 0 else right".
        """
        p3 = self._p3(p)
        if self.K is None or not self.intrinsics.get("resolution_px"):
            raise ValueError("left/right needs K and the real resolution_px for off-center views")
        width = float(self.intrinsics["resolution_px"][0])
        pc = self.E[:3,:3] @ np.asarray(p3) + self.E[:3,3]
        u = float((self.K @ pc)[0] / pc[2])
        w = "left" if u < width/2 else "right"
        pb = pc.copy(); pb[0] = (width/2-self.K[0,2])*pc[2]/self.K[0,0]
        wb = self.E[:3,:3].T @ (pb-self.E[:3,3])
        self.claims.append({"kind":"lr0","word":w,"a":p3,"b":wb.tolist(),"tag":tag,"image_mid_u":width/2})
        return w

    def nf0(self, p, tag: str) -> str:
        """Whether an object is on the near or far half of the table (divided by the vertical plane through the table centre =
            world origin, perpendicular to the view direction); originally "near if y < 0 else far".
        """
        w = "near" if self.cy(p) < 0 else "far"
        p3 = self._p3(p)
        k = self.cy(p3)
        self.claims.append({"kind": "nf0", "word": w, "a": p3, "b": [p3[0] - k * self.f[0], p3[1] - k * self.f[1], p3[2]], "tag": tag})
        return w

    def side_word(self, vec2, at, tag: str) -> str:
        """Camera-frame version of the side-view _side_word: near / far side when depth dominates, left / right otherwise."""
        vx, vy = self.cx(vec2), self.cy(vec2)
        if abs(vy) >= abs(vx):
            w = _side_y(vy)
            self.dir_claim(w, at, vec2, tag)
            return f"the {w} side"
        w = "right" if vx > 0 else "left"
        self.dir_claim(w, at, vec2, tag)
        return "the right" if vx > 0 else "the left"

    def info(self) -> dict:
        return {"generator": "prompts_offcenter", "azimuth_deg": round(self.az, 3), "motion_axis_deg": self.motion_axis_deg,
                "delta_deg": round(self.delta, 3), "elevation_deg": self.el, "lens_mm": self.lens,
                "right_xy": list(self.r), "far_xy": list(self.f), "principal_axis_x_ref": round(self.x_ref, 6),
                "image_mid_u": float(self.intrinsics["resolution_px"][0])/2 if self.intrinsics else None,
                "principal_point_u": float(self.K[0,2]) if self.K is not None else None,
                "angle_words": self.angle_words(), "height_words": self.height_words(),
                "original_side_frame": self.is_original_side()}


def _intrinsics_dict(intr) -> dict:
    if isinstance(intr, dict):
        return copy.deepcopy(intr)
    K = np.asarray(intr, float).reshape(3, 3)
    return {"K": K.tolist(), "f_px": round(float(K[0, 0]), 4), "resolution_px": [int(round(2 * K[0, 2])), int(round(2 * K[1, 2]))]}


def one_view(sid, spec_path, npz_path, V: View):
    sp = copy.deepcopy(spec_path) if isinstance(spec_path, dict) else json.loads(pathlib.Path(spec_path).read_text())
    z = np.load(npz_path, allow_pickle=True)
    names = [str(v) for v in z["names"]]
    P, Q = np.asarray(z["positions"], float), np.asarray(z["quaternions"], float)
    T = len(P)
    fps = float(z["fps"]) if "fps" in z else 24.0
    d = np.linalg.norm(P - P[0:1], axis=2)
    first = {}
    for i, nm in enumerate(names):
        hit = np.nonzero(d[:, i] > 0.002)[0]
        first[nm] = int(hit[0]) if len(hit) else -1
    top = float(sp["workbench"]["top_z_m"])
    V.top = top
    by = {o["logical_id"]: o for o in sp["objects"]}
    for oid, look in (sp.get("v2", {}).get("reskin") or {}).items():
        if oid not in by or by[oid].get("contact_role") not in ("wood", "nylon"):
            raise ValueError(f"invalid reskinned object / material: {oid}")
        by[oid]["_v2_name"] = look["name"]
    role = {k: o.get("real_world_role") for k, o in by.items()}
    props = sp.get("props") or []
    pid = [str(p.get("logical_id", "")) for p in props]
    boards = [Board(p, top) for p in props if p.get("shape") == "box" and (
        p.get("real_world_role") in ("ramp", "platform") or str(p.get("logical_id", "")).startswith(BOARD_IDS))]
    bd = {}
    for b in boards:
        bd.setdefault(b.id, b)

    try:
        fc = json.loads(str(z["frame_contacts"]))
    except Exception:                                          # noqa: BLE001
        fc = []

    def pos(nm):
        return np.asarray(by[nm]["position_m"], float)

    def support(nm):
        o = by[nm]
        for b in boards:
            if b.supports(pos(nm), _half_along(o, b.n)):
                return b
        for k in range(min(2, len(fc))):
            for key in fc[k]:
                a_, _, b_ = key.partition("|")
                other = b_ if a_ == nm else (a_ if b_ == nm else "")
                if other.startswith("prop:"):
                    hit = next((b for b in boards if b.id == other[len("prop:"):]), None)
                    if hit is not None:
                        return hit
        return None

    def on_slope(nm):
        sb = support(nm)
        if sb is not None and sb.ang > 0.5 and float(np.dot(pos(nm)[:2] - sb.lo[:2], -sb.down)) > 0.005:
            return sb
        return None

    def bob_geo(nm):
        o = by[nm]
        p0 = pos(nm)
        pv = np.asarray(o.get("pivot_m") or p0.tolist(), float)
        L = float(o.get("rod_length_m") or np.linalg.norm(p0 - pv))
        th = math.degrees(math.atan2(math.hypot(p0[0] - pv[0], p0[1] - pv[1]), max(1e-9, pv[2] - p0[2])))
        return th, pv, L

    try:
        pend = {str(v) for v in z["pendulums"]}
    except Exception:                                          # noqa: BLE001
        pend = set()

    def first_contact(a, pred):
        return next((k for k, fr in enumerate(fc) if any(pred(a, q) for q in fr)), None)

    def meets(nm, key):
        a_, _, b_ = key.partition("|")
        if nm not in (a_, b_):
            return False
        other = b_ if a_ == nm else a_
        return _is_obj_contact(key) or other.startswith("prop:post")

    still_bobs = [nm for nm in names if role.get(nm) == "pendulum_bob" and nm in by and bob_geo(nm)[0] < STILL_BOB_DEG]
    launched = set()
    for k in range(min(2, len(fc))):
        for key in fc[k]:
            x, _, y = key.partition("|")
            for u, v in ((x, y), (y, x)):
                if u in names and v.startswith(("prop:ramp", "prop:track")):
                    launched.add(u)
    launched |= {nm for nm in names if role.get(nm) == "pendulum_bob" and nm not in still_bobs}

    def self_mover(nm):
        f = first[nm]
        if f < 0 or _upright(by.get(nm, {})):
            return False
        kc = first_contact(nm, lambda a, q: a in q.split("|") and _is_obj_contact(q))
        if kc is not None and kc <= f:
            return False
        end = min(T - 1, f + 12, kc if kc is not None else T - 1)
        moved = float(d[f:end + 1, names.index(nm)].max())
        return moved >= 0.015 or (kc is not None and kc - f < 12 and moved >= 0.005)
    for nm in names:
        if nm in by and role.get(nm) != "pendulum_bob" and _rolls(by[nm]):
            if on_slope(nm) is not None:
                launched.add(nm)
    mv = [first[nm] for nm in names if self_mover(nm)]
    hinged = [nm for nm in names if nm in pend and role.get(nm) != "pendulum_bob"]
    launched = [nm for nm in names if nm in launched and nm not in hinged and nm not in still_bobs and nm in by]
    if not launched:
        launched = [min((nm for nm in names if nm not in hinged and nm in by), key=lambda nm: first[nm] if first[nm] >= 0 else 10 ** 9)]
    resting = [nm for nm in names if nm not in launched and nm not in hinged and nm in by]
    bobs = [nm for nm in launched if role.get(nm) == "pendulum_bob"]
    rollers = [nm for nm in launched if nm not in bobs]
    shared = bd.get("ramp:same_lane")
    if shared is not None and len(rollers) == 2:
        lead = max(rollers, key=lambda nm: pos(nm)[0])
    else:
        lead = rollers[0] if rollers else launched[0]
    lead_is_bob = lead in bobs
    lead_noun = "bob" if lead_is_bob else _noun(by[lead])
    x0y0 = pos(lead)[:2].copy()

    if lead_is_bob:
        pv = bob_geo(lead)[1]
        lead_dir = _unit([pv[0] - x0y0[0], 0.0]) if abs(pv[0] - x0y0[0]) > 1e-6 else np.array([1.0, 0.0])
    else:
        sup0 = support(lead)
        lead_dir = sup0.down if sup0 is not None else np.array([1.0, 0.0])
    r_lead = _half_along(by[lead], lead_dir)

    pin = next((p for p in props if str(p.get("logical_id")) == "rail:in"), None)
    uturn = None
    if pin is not None:
        xc = float(pin["position_m"][0]) + float((pin.get("size_xyz_m") or [0])[0]) / 2
        r_wall = abs(float(pin["position_m"][1]))
        sgn = 1.0 if float(pin["position_m"][1]) > 0 else -1.0
        r_lane = r_wall - float(by[lead].get("radius_m") or r_lead) - 0.006
        uturn = (xc, r_lane, sgn)
        lead_dir = np.array([1.0, 0.0])

    def s_of(x, y):
        if uturn is None:
            return float(np.dot(np.array([x, y]) - x0y0, lead_dir))
        xc_, r_, sg = uturn
        if x <= xc_:
            if sg * y >= 0:
                return float(x) - float(x0y0[0])
            return (xc_ - float(x0y0[0])) + math.pi * r_ + (xc_ - float(x))
        th = math.atan2(float(x) - xc_, sg * float(y))
        return (xc_ - float(x0y0[0])) + r_ * th

    def on_return(y):
        return uturn is not None and uturn[2] * float(y) < -0.03

    def lat_off(x, y):
        if uturn is not None:
            yl = -uturn[2] * uturn[1] if on_return(y) else uturn[2] * uturn[1]
            return np.array([0.0, float(y) - yl])
        v = np.array([x, y]) - x0y0
        return v - float(np.dot(v, lead_dir)) * lead_dir

    def ahead(x, y, half=0.0):
        return s_of(x, y) - r_lead - half

    lane_phrase = "the returning lane" if uturn is not None else "the lane"

    def lane_of(y):
        return ("the returning lane" if on_return(y) else "the outgoing lane") if uturn is not None else "the lane"

    def lr_board(b, partner_id):
        other = bd.get(partner_id)
        if other is not None:
            w = "left" if V.cx(b.c) < V.cx(other.c) else "right"
            V.claim("lr", w, b.c, other.c, f"board {b.id} named {w}")
            return w
        return V.lr0(b.c, f"board {b.id} named")

    far_end = "at the far end" if V.cy(lead_dir) > -0.25 else "at the end of the lane"

    wm = sp["workbench"].get("material") or {}
    tbl = TABLE.get(wm.get("pbr_set"), "a workbench")
    if wm.get("pbr_set") == "cotton_jersey":
        t_ = wm.get("tint") or [0.07, 0.24, 0.13]
        tbl = ("a dark blue cloth-covered workbench" if t_[2] > t_[1] * 1.8 else
               "a dark teal cloth-covered workbench" if t_[2] > t_[1] * 0.9 else "a dark green cloth-covered workbench")
    # MV-1
    parts = [f"A fixed-camera video of a tabletop physics setup, seen {V.angle_words()} and {V.height_words()}. The scene sits on {tbl}."]
    stage = []
    if uturn is not None:
        near_out = V.cy((0.0, uturn[2])) < 0
        V.claim("nf", "near" if near_out else "far", (float(x0y0[0]), uturn[2] * uturn[1], top), (float(x0y0[0]), -uturn[2] * uturn[1], top),
                "outgoing lane vs returning lane")
        stage.append(f"a curved wooden guide rail turns the lane back on itself by 180 degrees; the bend's centre line has a radius "
                     f"of about {_mm(uturn[1])} mm, so the outgoing lane ({'nearer the camera' if near_out else 'farther away'}) "
                     f"and the returning lane run about {_mm(2 * uturn[1])} mm apart")
    if "basin_left" in bd and "basin_right" in bd:
        bl, br = bd["basin_left"], bd["basin_right"]
        flat = float(br.lo[0] - bl.lo[0])
        if abs(bl.rise - br.rise) < 0.004 and abs(bl.ang - br.ang) < 1.0:
            stage.append(f"two wooden slopes face each other across the table, forming a trough: each rises about {_mm(bl.rise)} mm "
                         f"over {_mm(bl.run)} mm (about {_deg(bl.ang)} degrees), with a flat bottom about {_mm(flat)} mm wide between them")
        else:
            L_, R_ = (bl, br) if lr_board(bl, "basin_right") == "left" else (br, bl)
            stage.append(f"two wooden slopes face each other across the table, forming a trough: the left one rises about {_mm(L_.rise)} mm "
                         f"over {_mm(L_.run)} mm (about {_deg(L_.ang)} degrees), the right one about {_mm(R_.rise)} mm over {_mm(R_.run)} mm "
                         f"(about {_deg(R_.ang)} degrees), with a flat bottom about {_mm(flat)} mm wide between them")
    if "valley_left" in bd and "valley_right" in bd:
        vl, vr = bd["valley_left"], bd["valley_right"]
        # MV-4
        L_, R_ = (vl, vr) if lr_board(vl, "valley_right") == "left" else (vr, vl)
        stage.append(f"two long wooden boards tilt down toward each other, forming a shallow V-shaped valley about "
                     f"{_mm(vl.run + vr.run)} mm across; the left board drops about {_mm(L_.rise - L_.low_h)} mm over {_mm(L_.run)} mm "
                     f"(about {_deg(L_.ang)} degrees) and the right one about {_mm(R_.rise - R_.low_h)} mm over {_mm(R_.run)} mm "
                     f"(about {_deg(R_.ang)} degrees), so anything rolling in it keeps rolling back toward the middle")
    rls = sorted([b for b in boards if b.id == "ridge_left"], key=lambda b: b.c[0])
    rrs = sorted([b for b in boards if b.id == "ridge_right"], key=lambda b: b.c[0])
    ridges = []
    for rl, rr in zip(rls, rrs):
        crest = (rl.hi + rr.hi) / 2
        ridges.append({"h": max(rl.rise, rr.rise), "base": float(np.linalg.norm((rr.lo - rl.lo)[:2])), "ang": max(rl.ang, rr.ang),
                       "foot": rl.lo[:2] if s_of(*rl.lo[:2]) <= s_of(*rr.lo[:2]) else rr.lo[:2], "crest": crest[:2]})
    ridges.sort(key=lambda rg: s_of(*rg["crest"]))
    in_trough = "basin_left" in bd
    if len(ridges) == 1:
        rg = ridges[0]
        where = ("in the middle of the trough" if in_trough else
                 f"across {lane_of(rg['foot'][1])}, its foot about {_mm(ahead(*rg['foot']))} mm ahead of the {lead_noun}"
                 + (f" along the lane ({_mm(uturn[0] - float(rg['foot'][0]))} mm past the end of the bend)"
                    if uturn is not None and on_return(rg['foot'][1]) else (" along the lane" if uturn is not None else "")))
        stage.append(f"a small wooden ridge about {_mm(rg['h'])} mm high ({_mm(rg['base'])} mm wide at its base, sides of about "
                     f"{_deg(rg['ang'])} degrees) rises {where}")
    elif ridges:
        bits_r = [f"the {ORD[k]} about {_mm(rg['h'])} mm high ({_mm(rg['base'])} mm wide at its base, sides of about {_deg(rg['ang'])} degrees), "
                  f"its foot about {_mm(ahead(*rg['foot']))} mm ahead of the {lead_noun}" + (" along the lane" if uturn is not None else "")
                  for k, rg in enumerate(ridges)]
        stage.append(f"{len(ridges)} small wooden ridges rise across {'the trough' if in_trough else lane_phrase}, one after the other: "
                     + "; ".join(bits_r))
    for bid in ("step", "high_step"):
        if bid in bd:
            b = bd[bid]
            edge_xy = b.c[:2] + lead_dir * b.L / 2
            edge = float(np.dot(edge_xy - x0y0, lead_dir))
            bl = bd.get("basin_left")
            if bl is not None and abs(float(bl.hi[0]) - float(edge_xy[0])) < 0.03:
                # MV-5
                stage.append(f"a raised wooden platform {_mm(b.top_h)} mm high and {_mm(b.L)} mm long leads into the trough: its edge, about "
                             f"{_mm(edge - r_lead)} mm ahead of the {lead_noun}, drops about {_mm(b.top_h - bl.rise)} mm onto the top of the "
                             f"trough's {lr_board(bl, 'basin_right')} slope")
            else:
                stage.append(f"a raised wooden platform {_mm(b.top_h)} mm high and {_mm(b.L)} mm long ends in a step down to the tabletop "
                             f"(the step's edge is about {_mm(edge - r_lead)} mm ahead of the {lead_noun})")
    if "gentle_ramp" in bd:
        b = bd["gentle_ramp"]
        w_ = "right" if V.cx(b.down) > 0 else "left"
        V.claim("lr", w_, b.lo, b.hi, "gentle board slopes down toward")
        stage.append(f"a long wooden board, about {_mm(b.run)} mm long, slopes gently down toward the {w_} "
                     f"at about {b.ang:.1f} degrees (its high end is about {_mm(b.rise)} mm above the tabletop)")
    pegs = [p for p in props if str(p.get("logical_id")) in ("post", "postL", "postR")]
    if len(pegs) == 1:
        pg = pegs[0]
        pr = float(pg.get("radius_m") or pg["size_xyz_m"][0] / 2)
        off = lat_off(*pg["position_m"][:2])
        # MV-7
        line = (f"its centre sits directly on the {lead_noun}'s line" if np.linalg.norm(off) < LAT_MIN else
                f"the {lead_noun}'s line passes {_mm(np.linalg.norm(off))} mm to "
                f"{V.side_word(-off, pg['position_m'][:2], 'line passes peg centre on')} of its centre")
        stage.append(f"a short wooden peg {_mm(2 * pr)} mm across stands in the lane about "
                     f"{_mm(ahead(*pg['position_m'][:2], pr))} mm ahead of the {lead_noun}; {line}")
    elif len(pegs) == 2:
        pr = float(pegs[0].get("radius_m") or pegs[0]["size_xyz_m"][0] / 2)
        c0, c1 = (np.asarray(p["position_m"][:2], float) for p in pegs)
        gap = float(np.linalg.norm(c1 - c0)) - 2 * pr
        mid = (c0 + c1) / 2
        off = lat_off(*mid)
        # MV-8
        line = ("aimed straight at the middle of the gap" if np.linalg.norm(off) < 0.001 else
                f"aimed {_mm(np.linalg.norm(off))} mm to {V.side_word(-off, mid, 'aimed beside gap middle')} of the middle of the gap")
        stage.append(f"two short wooden pegs, each {_mm(2 * pr)} mm across, stand side by side across the lane about "
                     f"{_mm(ahead(*mid, pr))} mm ahead of the {lead_noun}, leaving a {_mm(gap)} mm gap between them "
                     f"(the {lead_noun} is {_mm(2 * r_lead)} mm across); the {lead_noun} is {line}")
    if "deliv" in bd:
        dv = bd["deliv"]
        edge = float(np.dot(dv.c[:2] + lead_dir * dv.L / 2 - x0y0, lead_dir))
        stage.append(f"a raised wooden delivery platform {_mm(dv.top_h)} mm high carries the {lead_noun}'s track and ends about "
                     f"{_mm(edge - r_lead)} mm ahead of the {lead_noun}")
    if stage:
        parts.append(" ".join(_cap(s) + "." for s in stage))

    def travel_dir(nm):
        if nm in bobs:
            pv = bob_geo(nm)[1]
            return _unit([pv[0] - pos(nm)[0], pv[1] - pos(nm)[1]])
        sp_ = support(nm)
        return sp_.down if sp_ is not None else lead_dir

    gates = []
    for p_ in props:
        if str(p_.get("logical_id")) in ("post", "postL", "postR"):
            pr_ = float(p_.get("radius_m") or p_["size_xyz_m"][0] / 2)
            gates.append((s_of(*p_["position_m"][:2]) + pr_, "the pegs" if sum(str(q.get("logical_id")) in ("postL", "postR") for q in props) == 2 else "the peg"))
    for bid_ in ("step", "high_step"):
        if bid_ in bd and "basin_left" not in bd:
            b_ = bd[bid_]
            gates.append((float(np.dot(b_.c[:2] + lead_dir * b_.L / 2 - x0y0, lead_dir)), "the step's edge"))
    _fl = sorted([nm for nm in hinged if any(n.startswith("gate_frame:beam:") and n.endswith(":" + nm) for n in pid)], key=lambda m: s_of(*pos(m)[:2]))
    _dr = sorted([nm for nm in hinged if f"gate_post:{nm}" in pid], key=lambda m: s_of(*pos(m)[:2]))
    for grp_, word in ((_fl, "flap"), (_dr, "door")):
        for k_, nm in enumerate(grp_):
            gates.append((s_of(*pos(nm)[:2]) + float((by[nm].get("size_xyz_m") or [0])[0]) / 2,
                          f"the {word}" if len(grp_) == 1 else f"the {ORD[k_]} {word}"))

    def where_extra(nm):
        o = by[nm]
        x, y = float(pos(nm)[0]), float(pos(nm)[1])
        out_ = []
        if uturn is not None and on_return(y) and x <= uturn[0]:
            out_.append(f"about {_mm(uturn[0] - x - _half_along(o, (1, 0, 0)))} mm past the end of the bend")
        sup = support(nm)
        sl = on_slope(nm)
        if sl is not None and sl.id in ("valley_left", "valley_right"):
            out_.append(f"about {_mm(abs(x - float(sl.lo[0])))} mm up the board from the bottom of the valley")
        elif sup is not None and sup.id in ("valley_left", "valley_right"):
            out_.append("at the bottom of the valley")
        if "basin_left" in bd and "basin_right" in bd and sl is None and float(bd["basin_left"].lo[0]) < x < float(bd["basin_right"].lo[0]):
            br_ = bd["basin_right"]
            gap_ = float(np.dot(pos(nm) - (br_.c + br_.n * br_.T / 2), br_.n)) - _half_along(o, br_.n)
            hgap = float(br_.lo[0]) - x - _half_along(o, (1, 0, 0))
            nm_r = lr_board(br_, "basin_left")
            out_.append(f"on the flat bottom of the trough, right against the foot of the {nm_r} slope" if min(gap_, hgap) <= 0.002 else
                        f"on the flat bottom of the trough, about {_mm(hgap)} mm from the foot of the {nm_r} slope")
        s_near = s_of(x, y) - _half_along(o, lead_dir)
        behind = [g for g in gates if g[0] < s_near]
        if behind and nm not in hinged:
            g = max(behind)
            out_.append(f"about {_mm(s_near - g[0])} mm past {g[1]}")
        return ", ".join(out_)

    labels = {}
    if len(launched) == 1:
        labels[lead] = "the pendulum bob" if lead_is_bob else f"the released {_noun(by[lead])}"
    else:
        nouns = [_noun(by[nm]) for nm in launched]
        if len(set(nouns)) == len(nouns):
            for nm in launched:
                labels[nm] = f"the {_noun(by[nm])}"
        elif shared is not None and len(rollers) == 2:
            for nm in rollers:
                labels[nm] = f"the {'front' if nm == lead else 'rear'} {_noun(by[nm])}"
        else:
            xs = [V.cx(pos(nm)) for nm in launched]
            ys = [V.cy(pos(nm)) for nm in launched]
            for nm in launched:
                p0 = pos(nm)
                px, py = V.cx(p0), V.cy(p0)
                others = [m for m in launched if m != nm]
                if nm in bobs and len(bobs) == 2:
                    pvs = {m: bob_geo(m)[1] for m in bobs}
                    w = 'left' if V.cx(pvs[nm]) == min(V.cx(pvs[m]) for m in bobs) else 'right'
                    for m in bobs:
                        if m != nm:
                            V.claim("lr", w, pvs[nm], pvs[m], "label: the bob on the")
                    labels[nm] = f"the bob on the {w}"
                elif nm not in bobs and abs(V.cx(travel_dir(nm))) < 0.5:
                    labels[nm] = f"the {_noun(by[nm])} from the {V.nf0(p0, 'label: from the near/far side')} side"
                elif (max(xs) > V.x_ref) == (min(xs) > V.x_ref) and max(ys) - min(ys) > 0.03:
                    w = 'near' if py == min(ys) else 'far'
                    for m in others:
                        V.claim("nf", w, p0, pos(m), "label: the near/far X")
                    labels[nm] = f"the {w} {_noun(by[nm])}"
                elif max(xs) - min(xs) > 0.05:
                    w = 'left' if px == min(xs) else 'right'
                    for m in others:
                        V.claim("lr", w, p0, pos(m), "label: the X on the left/right")
                    labels[nm] = f"the {_noun(by[nm])} on the {w}"
                else:
                    w = 'near' if py == min(ys) else 'far'
                    for m in others:
                        V.claim("nf", w, p0, pos(m), "label: the near/far X (fallback)")
                    labels[nm] = f"the {w} {_noun(by[nm])}"

    lp = []
    if shared is not None and len(rollers) == 2:
        rear = next(m for m in rollers if m != lead)
        o0 = by[lead]
        same_look = _desc(by[lead], art="") == _desc(by[rear], art="")
        lp.append((f"two identical {_noun(o0)}s (each {_desc(o0)})" if same_look else f"{_desc(o0)} and, behind it, {_desc(by[rear])}") +
                  f" start on the same {_mm(shared.run)} mm long wooden ramp on the {V.lr0(shared.c, 'shared ramp on the')}, "
                  f"which slopes down at about {shared.ang:.1f} degrees")
        for nm in (lead, rear):
            word = labels[nm]
            if support(nm) is shared:
                lp.append(f"{word} sits on the ramp about {_mm(pos(nm)[2] - _half_along(by[nm], (0, 0, 1)) - top)} mm above the tabletop")
            else:
                lp.append(f"{word} already waits on the tabletop just past the foot of the ramp")
        gap = float(pos(lead)[0] - pos(rear)[0]) - _half_along(by[lead], (1, 0, 0)) - _half_along(by[rear], (1, 0, 0))
        lp.append(f"there is about {_mm(gap)} mm of clear space between them")
    else:
        for nm in launched:
            o = by[nm]
            p0 = pos(nm)
            # MV-11
            side = "left" if V.cx(p0) < V.x_ref else "right"
            if nm in bobs:
                th, pv, L = bob_geo(nm)
                raised = L - float(pv[2] - p0[2])
                toward = "left" if V.cx(p0) < V.cx(pv) else "right"
                V.claim("lr", toward, p0, (float(pv[0]), float(pv[1]), float(p0[2])), "bob pulled back to the")
                where_b = ""
                if len(bobs) + len(still_bobs) > 1:
                    oth = [m for m in bobs + still_bobs if m != nm]
                    others = [V.cx(bob_geo(m)[1]) for m in oth]
                    wb = 'left' if V.cx(pv) < min(others) else 'right'
                    m0 = oth[int(np.argmin(others))]
                    V.claim("lr", wb, pv, bob_geo(m0)[1], "bob hangs on the")
                    where_b = f" on the {wb}"
                lp.append(f"{_desc(o)}{where_b} hangs on a thin {_mm(L)} mm rod from an overhead arm; "
                          f"it is pulled back about {_deg(th)} degrees to the {toward} (about {_mm(raised)} mm higher than the bottom "
                          f"of its swing) and held at rest")
                continue
            sup = support(nm)
            h = _mm(p0[2] - _half_along(o, (0, 0, 1)) - top)
            if len(launched) == 2 and "on the" not in labels[nm] and labels[nm].split()[1] in ("near", "far"):
                side_word = f"{side}, {'nearer the camera' if labels[nm].split()[1] == 'near' else 'farther from the camera'}"
            else:
                side_word = side
            uses_side = not (sup is not None and sup.id in ("basin_left", "basin_right", "valley_left", "valley_right", "gentle_ramp"))
            if sup is not None and sup.id in ("basin_left", "basin_right"):
                lp.append(f"{_desc(o)} rests high on the {lr_board(sup, 'basin_right' if sup.id == 'basin_left' else 'basin_left')} slope of the trough, "
                          f"raised about {h} mm above the tabletop")
            elif sup is not None and sup.id in ("valley_left", "valley_right"):
                lp.append(f"{_desc(o)} rests on the {lr_board(sup, 'valley_right' if sup.id == 'valley_left' else 'valley_left')} board of the valley, {where_extra(nm)}, "
                          f"raised about {h} mm above the tabletop")
            elif sup is not None and sup.id == "gentle_ramp":
                lp.append(f"{_desc(o)} rests at the high end of the sloping board, raised about {h} mm above the tabletop")
            elif sup is not None and sup.id == "track":
                lp.append(f"{_desc(o)} rests at the top of a gently sloping wooden track on the {side} (about {sup.ang:.1f} degrees), "
                          f"raised about {h} mm above the tabletop")
            elif sup is not None and sup.id in ("step", "high_step", "deliv"):
                lp.append(f"{_desc(o)} rests on the raised platform on the {side}, {h} mm above the tabletop")
            elif sup is not None:
                dv = sup.down
                dvx, dvy = V.cx(dv), V.cy(dv)
                if abs(dvx) < 0.5:
                    uses_side = False
                    frm = V.nf0(p0, "ramp on the near/far side of the table")
                    lp.append(f"{_desc(o)} rests on a short wooden ramp on the {frm} side of the table that points across it "
                              f"(about {_deg(sup.ang)} degrees), raised about {h} mm above the tabletop")
                else:
                    tilt = math.degrees(math.atan2(abs(dvy), abs(dvx)))
                    if tilt >= 3:
                        V.dir_claim(_side_y(dvy), p0, dv, "ramp angled toward the")
                    aim = (f", angled about {_deg(tilt)} degrees toward the {_side_y(dvy)} side" if tilt >= 3 else "")
                    lp.append(f"{_desc(o)} rests on a short wooden ramp on the {side_word} (about {_deg(sup.ang)} degrees{aim}), "
                              f"raised about {h} mm above the tabletop")
            elif h > 4:
                lp.append(f"{_desc(o)} rests on the {side_word}, raised about {h} mm above the tabletop")
            else:
                lp.append(f"{_desc(o)} rests on the tabletop on the {side_word}")
            if uses_side:
                V.lr0(p0, "launched object on the left/right")
    if lp:
        parts.append(" ".join(_cap(s) + "." for s in lp))

    act_pair = ""
    if len(rollers) == 2 and shared is None:
        a, b2 = rollers
        da, db = travel_dir(a), travel_dir(b2)
        ang = math.degrees(math.acos(float(np.clip(np.dot(da, db), -1, 1))))
        pa, pb = pos(a)[:2], pos(b2)[:2]
        if ang > 175:
            gap = float(np.dot(pb - pa, da)) - _half_along(by[a], da) - _half_along(by[b2], da)
            off = (pb - pa) - float(np.dot(pb - pa, da)) * da
            act_pair = (f"Both are released at the same moment and roll straight toward each other; at the start there is about {_mm(gap)} mm "
                        f"of clear space between them" + (f", and their lines are offset sideways by about {_mm(np.linalg.norm(off))} mm."
                                                            if np.linalg.norm(off) >= LAT_MIN else ", and they are on the same line."))
        elif ang < 5:
            along = float(np.dot(pb - pa, da))
            off = (pb - pa) - along * da
            act_pair = ("Both are released at the same moment and roll off in the same direction"
                        + (f", on lines about {_mm(np.linalg.norm(off))} mm apart." if np.linalg.norm(off) >= LAT_MIN else ", one behind the other."))
        else:
            try:
                t_, s_ = np.linalg.solve(np.array([da, -db]).T, pb - pa)
            except np.linalg.LinAlgError:
                t_ = s_ = float("nan")
            verb = "cross" if ang >= 60 else "converge"
            if np.isfinite(t_) and t_ > 0 and s_ > 0:
                act_pair = (f"Both are released at the same moment. Their paths {verb} at an angle of about {_deg(ang)} degrees, about "
                            f"{_mm(t_ - _half_along(by[a], da))} mm ahead of {labels[a]} and {_mm(s_ - _half_along(by[b2], db))} mm ahead "
                            f"of {labels[b2]}.")
            else:
                act_pair = f"Both are released at the same moment; their paths run at an angle of about {_deg(ang)} degrees to each other."

    rest = sorted(resting, key=lambda nm: (round(s_of(*pos(nm)[:2]), 3), float(pos(nm)[1])))
    ref, pair_of, seg = {}, set(), []
    groups, i = [], 0
    while i < len(rest):
        nm = rest[i]
        tol = max(_half_along(by[nm], lead_dir), 0.01)
        grp = [nm] + [m for m in rest[i + 1:] if abs(s_of(*pos(m)[:2]) - s_of(*pos(nm)[:2])) < tol]
        groups.append(grp[:2] if len(grp) >= 2 else [nm])
        i += 2 if len(grp) >= 2 else 1
    singles = [g[0] for g in groups if len(g) == 1 and g[0] not in still_bobs]
    n_noun = {}
    for m in singles:
        n_noun[_noun(by[m])] = n_noun.get(_noun(by[m]), 0) + 1
    k_noun = {}

    def lat_txt(m):
        off = lat_off(*pos(m)[:2])
        return (f"on the {lead_noun}'s line" if np.linalg.norm(off) < LAT_MIN else
                f"{_mm(np.linalg.norm(off))} mm to {V.side_word(off, pos(m)[:2] - off, 'pair member beside line')} of the {lead_noun}'s line")

    prev, k_ord = None, 0
    for gi, g in enumerate(groups):
        if len(g) == 2:
            gw = sorted(g, key=lambda m: float(pos(m)[1]))
            g2 = sorted(g, key=lambda m: V.cy(pos(m)))
            V.claim("nf", "near", pos(g2[0]), pos(g2[1]), "side-by-side pair: near member")
            for m in g2:
                ref[m] = f"the {'near' if m == g2[0] else 'far'} {_noun(by[m])} of the side-by-side pair"
            pair_of |= set(g2)
            dist = ahead(*pos(gw[0])[:2], _half_along(by[gw[0]], lead_dir))
            if gi == 0:
                where = ""
            elif prev is not None:
                gap_p = (s_of(*pos(gw[0])[:2]) - _half_along(by[gw[0]], lead_dir)) - (s_of(*pos(prev)[:2]) + _half_along(by[prev], lead_dir))
                where = f", {_mm(gap_p)} mm of clear space beyond the one before it"
            else:
                where = f" about {_mm(dist)} mm ahead of the {lead_noun}"
            gap_y = float(pos(gw[1])[1] - pos(gw[0])[1]) - _half_along(by[gw[0]], (0, 1, 0)) - _half_along(by[gw[1]], (0, 1, 0))
            we = where_extra(gw[0])
            seg.append(f"a side-by-side pair{where}{', ' + we if we else ''}: {_desc(by[g2[0]])} on the near side ({lat_txt(g2[0])}) "
                       f"and {_desc(by[g2[1]])} on the far side ({lat_txt(g2[1])}), with about {_mm(gap_y)} mm of clear space between the two")
            prev = None
            continue
        nm = g[0]
        o = by[nm]
        if nm in still_bobs:
            th, pv, L = bob_geo(nm)
            # MV-13
            ref[nm] = "the hanging bob" if len(still_bobs) == 1 else f"the hanging bob on the {V.lr0(pos(nm), 'hanging bob on the')}"
            where = ("" if lead_is_bob or gi == 0 else
                     f", about {_mm(ahead(*pos(nm)[:2], _half_along(o, lead_dir)))} mm ahead of the {lead_noun}")
            we = where_extra(nm)
            seg.append(f"{_desc(o)} hanging still on a thin {_mm(L)} mm rod from an overhead arm"
                       + ("" if uturn is None else f" over {lane_of(pos(nm)[1])}") + where + (", " + we if we else ""))
            prev = nm
            continue
        k_ord += 1
        k_noun[_noun(o)] = k_noun.get(_noun(o), 0) + 1
        ref[nm] = (f"the waiting {_noun(o)}" if n_noun[_noun(o)] == 1 else f"the {ORD[k_noun[_noun(o)] - 1]} waiting {_noun(o)}")
        extra = [] if len(singles) == 1 else [f"{ORD[k_ord - 1]} in line"]
        if prev is not None:
            gap = s_of(*pos(nm)[:2]) - s_of(*pos(prev)[:2]) - _half_along(o, lead_dir) - _half_along(by[prev], lead_dir)
            extra.append(f"{_mm(gap)} mm of clear space beyond the one before it")
        elif gi > 0:
            extra.append(f"about {_mm(ahead(*pos(nm)[:2], _half_along(o, lead_dir)))} mm ahead of the {lead_noun}")
        if uturn is not None:
            extra.append(f"on {lane_of(pos(nm)[1])}")
        off = lat_off(*pos(nm)[:2])
        if np.linalg.norm(off) >= LAT_MIN:
            extra.append(f"set {_mm(np.linalg.norm(off))} mm to {V.side_word(off, pos(nm)[:2] - off, 'target beside line')} of the {lead_noun}'s line")
        sup = support(nm)
        sl = on_slope(nm)
        up = float(pos(nm)[2] - _half_along(o, (0, 0, 1)) - top)
        if sup is not None and sup.ang > 0.5 and sl is None:
            sup = None
        if sup is not None and sup.id == "gentle_ramp":
            extra.append(f"standing on the sloping board about {_mm(up)} mm above the tabletop")
        elif sup is not None and sup.id in ("basin_left", "basin_right"):
            extra.append(f"resting on the {lr_board(sup, 'basin_right' if sup.id == 'basin_left' else 'basin_left')} slope of the trough about {_mm(up)} mm up")
        elif sup is not None and sup.id in ("valley_left", "valley_right"):
            extra.append(f"resting on the {lr_board(sup, 'valley_right' if sup.id == 'valley_left' else 'valley_left')} board of the valley about {_mm(up)} mm up")
        elif sup is not None and sup.id in ("step", "high_step", "deliv"):
            extra.append(f"standing on the raised platform {_mm(up)} mm up")
        elif sup is not None and sup.ang > 0.5:
            extra.append(f"resting on a wooden slope about {_mm(up)} mm up")
        elif up > 0.004:
            extra.append(f"raised {_mm(up)} mm above the tabletop")
        we = where_extra(nm)
        if we:
            extra.append(we)
        seg.append(f"{_desc(o)}" + "".join(", " + e for e in extra))
        prev = nm
    if seg:
        parts.append("Waiting at rest: " + "; ".join(seg) + ".")

    fx = []
    flaps = sorted([nm for nm in hinged if any(n.startswith("gate_frame:beam:") and n.endswith(":" + nm) for n in pid)], key=lambda m: s_of(*pos(m)[:2]))
    doors = sorted([nm for nm in hinged if f"gate_post:{nm}" in pid], key=lambda m: s_of(*pos(m)[:2]))
    for k, nm in enumerate(flaps):
        o = by[nm]
        s = o.get("size_xyz_m") or [0, 0, 0]
        bottom = float(pos(nm)[2] - float(s[2]) / 2 - top)
        under = [b.top_h for b in boards if b.ang < 0.5 and b.supports(np.array([pos(nm)[0], pos(nm)[1], top + b.top_h]), 0.0)]
        ref[nm] = "the flap" if len(flaps) == 1 else f"the {ORD[k]} flap"
        art = "a" if len(flaps) == 1 else ("a first" if k == 0 else "a second")
        we = where_extra(nm)
        fx.append(f"{art} {MAT.get(o.get('contact_role'), 'wooden')} flap {_mm(s[0])} mm thick, {_mm(s[1])} mm wide and {_mm(s[2])} mm tall "
                  f"hangs from a crossbar over {lane_of(pos(nm)[1])}, free to swing; its lower edge is about {_mm(bottom - max(under + [0.0]))} mm "
                  f"above the surface below it, and it is about {_mm(ahead(*pos(nm)[:2], float(s[0]) / 2))} mm ahead of the {lead_noun}"
                  + (" along the lane" if uturn is not None else "") + (f" ({we})" if we else "")
                  + (f", {_mm(s_of(*pos(nm)[:2]) - s_of(*pos(flaps[k - 1])[:2]))} mm beyond the first flap" if k > 0 else ""))
    for k, nm in enumerate(doors):
        o = by[nm]
        s = o.get("size_xyz_m") or [0, 0, 0]
        pv = o.get("pivot_m") or pos(nm).tolist()
        ref[nm] = "the door" if len(doors) == 1 else f"the {ORD[k]} door"
        we = where_extra(nm)
        hy = float(pv[1]) - float(pos(nm)[1])
        w_h = _side_y(V.cy((0.0, hy)))
        if abs(hy) > 1e-9:
            V.dir_claim(w_h, pos(nm), (0.0, hy), "door hinged on its near/far side")
        fx.append(f"a {MAT.get(o.get('contact_role'), 'wooden')} door {_mm(s[1])} mm wide, {_mm(s[2])} mm tall and {_mm(s[0])} mm thick "
                  f"stands across {lane_of(pos(nm)[1])} about {_mm(ahead(*pos(nm)[:2], float(s[0]) / 2))} mm ahead of the {lead_noun}"
                  + (" along the lane" if uturn is not None else "") + (f" ({we})" if we else "")
                  + f", hinged on a post on its {w_h} side so it can swing open")
    if resting:
        last = max(resting, key=lambda nm: s_of(*pos(nm)[:2]) + _half_along(by[nm], lead_dir))
        far_s, far_what = s_of(*pos(last)[:2]) + _half_along(by[last], lead_dir), "the last object"
    else:
        far_s = r_lead
        far_what = f"the front {lead_noun}" if (shared is not None and len(rollers) == 2) else f"the {lead_noun}"
    rel = "beyond" if resting else "ahead of"
    for bid in ("catch_ramp", "return_ramp"):
        b = bd.get(bid)
        if b is None:
            continue
        foot_s = s_of(float(b.lo[0]), float(b.lo[1]))
        if bid == "catch_ramp":
            where = "at the end of the returning lane" if uturn is not None else far_end            # MV-16
            fx.append(f"a short wooden ramp {_mm(b.rise)} mm high stands {where}, its foot about {_mm(foot_s - far_s)} mm {rel} {far_what}"
                      + (" along the lane" if uturn is not None else "") + ", to catch anything rolling toward the table edge")
        else:
            face = -_unit((b.hi - b.lo)[:2])
            tw = math.degrees(math.atan2(abs(float(face[1])), abs(float(face[0]))))
            fy_ = V.cy((0.0, float(face[1])))
            if tw >= 0.5:
                V.dir_claim(_side_y(fy_), b.lo, (0.0, float(face[1])), "return ramp face turned toward the")
            turn = ("square to the lane" if tw < 0.5 else
                    f"turned about {tw:.1f} degrees so that its face points slightly toward the {_side_y(fy_)} side")
            fx.append(f"{far_end} a wooden ramp rises about {_mm(b.rise)} mm (about {_deg(b.ang)} degrees), {turn}; its foot is about "
                      f"{_mm(foot_s - far_s)} mm {rel} {far_what}, so whatever rolls up it comes back down")
    if fx:
        parts.append(" ".join(_cap(s) + "." for s in fx))

    first_tgt = rest[0] if rest else None

    def first_what():
        return "the side-by-side pair" if first_tgt in pair_of else ref.get(first_tgt, "the first one")

    if bobs and rollers:
        bo, ro = bobs[0], rollers[0]
        th, pv, L = bob_geo(bo)
        dd = abs(float(pv[0] - pos(ro)[0])) - _half_along(by[ro], (1, 0, 0)) - float(by[bo].get("radius_m") or 0)
        offy = float(pv[1] - pos(ro)[1])
        w_o = _side_y(V.cy((0.0, offy)))
        if abs(offy) >= LAT_MIN:
            V.dir_claim(w_o, pos(ro), (0.0, offy), "bob swing bottom beside the line")
        act = (f"Both are released at the same moment: {labels[ro]} rolls down its ramp while {labels[bo]} swings down toward it. "
               f"The bottom of the bob's swing is about {_mm(dd)} mm ahead of {labels[ro]}"
               + (f", {_mm(abs(offy))} mm to the {w_o} side of its line." if abs(offy) >= LAT_MIN else ", on its line."))
    elif len(bobs) == 2:
        (a, b2) = bobs
        pa, pb = bob_geo(a)[1], bob_geo(b2)[1]
        gap = abs(float(pb[0] - pa[0])) - float(by[a].get("radius_m") or 0) - float(by[b2].get("radius_m") or 0)
        act = f"Both bobs are let go at the same moment and swing toward each other; at the bottoms of their swings they would be {_mm(gap)} mm apart."
    elif bobs:
        act = "The bob is let go and swings down."
        pv = bob_geo(bobs[0])[1]
        if first_tgt is not None:
            dd = abs(float(pos(first_tgt)[0] - pv[0])) - _half_along(by[first_tgt], (1, 0, 0)) - float(by[bobs[0]].get("radius_m") or 0)
            act += (f" At the lowest point of its swing it just reaches {first_what()}." if dd <= 0.002 else
                    f" The lowest point of its swing is about {_mm(dd)} mm short of {first_what()}.")
    elif len(rollers) > 1:
        act = act_pair or "Both are released at the same moment and roll off in the same direction, one behind the other."
    else:
        lo = by[lead]
        verb = "rolls" if _rolls(lo) else "slides"
        sup = support(lead)
        sid_ = sup.id if sup is not None else ""
        if sid_ in ("basin_left", "basin_right"):
            act = f"The {_noun(lo)} is released and {verb} down into the trough."
        elif sid_ in ("valley_left", "valley_right"):
            act = f"The {_noun(lo)} is released and {verb} down into the valley."
        elif sid_ == "gentle_ramp":
            act = f"The {_noun(lo)} is released and {verb} down the sloping board."
        elif "step" in bd or "high_step" in bd:
            act = f"The {_noun(lo)} is released, {verb} down the ramp and along the platform."
        elif sid_ == "track":
            act = f"The {_noun(lo)} is released and {verb} down the track."
        elif sup is not None:
            act = f"The {_noun(lo)} is released and {verb} down the ramp onto the tabletop."
        else:
            act = f"The {_noun(lo)} is set moving."
        if first_tgt is not None:
            run = ahead(*pos(first_tgt)[:2], _half_along(by[first_tgt], lead_dir))
            if run > 0:
                act += (f" It has about {_mm(run)} mm to travel along its lane and around the bend before it reaches {first_what()}."
                        if uturn is not None and on_return(pos(first_tgt)[1]) else
                        f" It has about {_mm(run)} mm to cover before it reaches {first_what()}.")
    parts.append(act)
    base = _an(" ".join(parts)) + " Continue the video from this first frame and show what happens next. Keep the camera fixed and the lighting unchanged."

    ev = []
    self_fall, self_move = [], []
    for nm in rest:
        if nm in still_bobs:
            continue
        i_ = names.index(nm)
        kc = first_contact(nm, lambda a, q: a in q.split("|") and _is_obj_contact(q))
        t_end = T if kc is None else kc
        if t_end <= 0:
            continue
        if _upright(by[nm]) and max(_tip_deg(by[nm], Q[0, i_], Q[t, i_]) for t in range(t_end)) > 45:
            self_fall.append(nm)
        elif float(d[:t_end, i_].max()) >= 0.015:
            self_move.append(nm)
    for nm in rest:
        i = names.index(nm)
        o = by[nm]
        disp = float(d[:, i].max())
        if nm in still_bobs:
            pv = bob_geo(nm)[1]
            sw = max(math.degrees(math.atan2(math.hypot(P[t, i, 0] - pv[0], P[t, i, 1] - pv[1]), max(1e-9, pv[2] - P[t, i, 2]))) for t in range(T))
            v = f"is struck and swings up to about {_deg(sw)} degrees" if sw >= 2 else "is never touched"
        else:
            tip = _tip_deg(o, Q[0, i], Q[-1, i]) if _upright(o) or (o.get("shape") == "cylinder" and _cyl(o)[1] == "flat") else 0.0
            move = ("does not move at all" if disp < 0.005 else
                    f"is only nudged, shifting about {_mm(disp)} mm" if disp < 0.030 else
                    f"is knocked {'rolling' if _rolls(o) else 'sliding'} away, travelling about {_mm(disp)} mm")
            if nm in self_fall:
                v = "falls over by itself before anything reaches it"
            elif nm in self_move:
                v = f"{'rolls' if _rolls(o) else 'slides'} away by itself before anything reaches it, travelling about {_mm(disp)} mm"
            elif _upright(o) and tip > 60:
                v = ("topples over" if o.get("shape") == "box" else "falls over") + (f" and ends up about {_mm(float(np.linalg.norm(P[-1, i, :2] - P[0, i, :2])))} mm from where it stood" if disp >= 0.03 else "")
            elif _upright(o) and tip > 15 and disp < 0.03:
                v = f"is tipped about {_deg(tip)} degrees but does not fall" + ("" if disp < 0.005 else f", shifting about {_mm(disp)} mm")
            elif _upright(o) and disp >= 0.005:
                v = move + ", staying upright"
            elif o.get("shape") == "cylinder" and _cyl(o)[1] == "flat" and tip > 60:
                v = move + ", ending up on its edge"
            else:
                v = move
        ev.append((first[nm] if first[nm] >= 0 else 10 ** 9, f"{ref.get(nm, 'the ' + _noun(o))} {v}"))
    for nm in hinged:
        i = names.index(nm)
        q0 = Q[0, i]
        ang = max(math.degrees(2 * math.acos(min(1.0, abs(float(np.dot(q0, Q[t, i])))))) for t in range(T))
        kind = "flap" if nm in flaps else ("door" if nm in doors else "hinged board")
        lab = ref.get(nm, f"the {kind}")
        if ang < 3:
            v = f"{lab} is never pushed"
        elif kind == "flap":
            v = f"{lab} is pushed up to about {ang:.0f} degrees and swings back down"
        elif kind == "door":
            v = f"{lab} is pushed open about {ang:.0f} degrees"
        else:
            v = f"{lab} turns about {ang:.0f} degrees"
        ev.append((first[nm] if first[nm] >= 0 else 10 ** 9, v))
    ev.sort()
    bits = [v for _, v in ev]

    li = names.index(lead)
    s_traj = np.array([s_of(P[t, li, 0], P[t, li, 1]) for t in range(T)])
    who = labels.get(lead, f"the {lead_noun}")
    handled = False
    stuck_in_bend = (uturn is not None and len(rollers) == 1
                     and s_traj.max() < (uturn[0] - float(x0y0[0])) + math.pi * uturn[1])
    if ridges and not stuck_in_bend:
        handled = True
        crests = [s_of(*rg["crest"]) for rg in ridges]
        n_cross = sum(1 for c in crests if s_traj.max() > c + RIDGE_PAST)
        reached = s_traj.max() + r_lead > s_of(*ridges[0]["foot"])
        back = s_traj[-1] < s_traj.max() - 0.05
        if not reached:
            bits.append(f"{who} never reaches the {'ridge' if len(ridges) == 1 else 'first ridge'}")
        elif len(ridges) == 1:
            bits.append(f"{who} {'rolls over the ridge' if n_cross else 'cannot get over the ridge'}" + (" and later rolls back" if back and n_cross else (" and rolls back" if back else "")))
        elif True:
            bits.append(f"{who} gets over {'neither' if n_cross == 0 else ('only the first' if n_cross == 1 else 'both')} of the ridges"
                        + ((" and later rolls back" if n_cross else " and rolls back") if back else ""))
    gate_bits = []
    for nm in ([] if stuck_in_bend else flaps + doors):
        handled = True
        fs = s_of(*pos(nm)[:2])
        margin = r_lead + _half_along(by[nm], lead_dir) + 0.005
        state, n_pass = -1, 0
        for sv in s_traj:
            if state < 0 and sv > fs + margin:
                state, n_pass = 1, n_pass + 1
            elif state > 0 and sv < fs - margin:
                state, n_pass = -1, n_pass + 1
        touched = first_contact(lead, lambda a, q: set(q.split("|")) == {a, nm}) is not None
        if n_pass == 0:
            gate_bits.append(f"{'pushes against ' + ref[nm] + ' but cannot get through' if touched else 'never reaches ' + ref[nm]}")
            break
        elif n_pass == 1:
            gate_bits.append(f"gets through {ref[nm]}")
        elif n_pass == 2:
            gate_bits.append(f"gets through {ref[nm]} and later comes back through it")
        else:
            gate_bits.append(f"passes through {ref[nm]} {n_pass} times")
    if gate_bits:
        bits.append(f"{who} " + (" but ".join(gate_bits) if len(gate_bits) == 2 and "never reaches" in gate_bits[1] else ", then ".join(gate_bits)))
    if stuck_in_bend:
        handled = True
        bits.append(f"{who} never makes it out of the bend" + (", rolling back the way it came" if s_traj[-1] < s_traj.max() - 0.05 else ""))
    if uturn is not None and len(rollers) == 2:
        handled = True
        a, b2 = rollers
        kf = first_contact(a, lambda x_, q: set(q.split("|")) == {a, b2})
        rear = next(m for m in rollers if m != lead)
        if kf is None:
            bits.append(f"{labels[rear]} never catches {labels[lead]}")
        else:
            x, y = P[kf, names.index(lead), 0], P[kf, names.index(lead), 1]
            if on_return(y) and x <= uturn[0]:
                where = "after the bend, on the returning lane"
            elif x > uturn[0]:
                where = "in the bend"
            elif x > uturn[0] - 0.06:
                where = f"just as {labels[lead]} reaches the bend"
            else:
                where = f"before the bend, about {_mm(uturn[0] - x)} mm short of it"
            bits.append(f"{labels[rear]} catches {labels[lead]} {where}")
    if not handled and shared is not None and len(rollers) == 2:
        handled = True
        rear = next(m for m in rollers if m != lead)
        kf = first_contact(lead, lambda a, q: set(q.split("|")) == {a, rear})
        if kf is None:
            bits.append(f"{labels[rear]} never catches up with {labels[lead]}")
        else:
            xf = float(P[kf, names.index(lead), 0]) - _half_along(by[lead], (1, 0, 0))
            past = xf - float(shared.lo[0])
            bits.append(f"{labels[rear]} catches up with {labels[lead]} " +
                        ("while both are still on the ramp" if past < -0.005 else
                         "right at the foot of the ramp" if past < 0.005 else f"about {_mm(past)} mm beyond the foot of the ramp"))
    if not handled and (len(launched) > 1 or not rest or pegs):
        pair_bits, none_met = [], False
        if len(launched) == 2 and all(first_contact(m, meets) is None for m in launched):
            pair_bits.append(f"{labels[launched[0]]} and {labels[launched[1]]} never meet")
            none_met = True
        for nm in ([] if none_met else launched):
            if nm in bobs:
                ib = names.index(nm)
                kf = first_contact(nm, meets)
                if kf is None:
                    pair_bits.append(f"{labels.get(nm, 'the bob')} never meets anything")
                elif 2 <= kf < T - 4:
                    v0 = float(P[kf, ib, 0] - P[kf - 2, ib, 0])
                    v1 = float(P[kf + 4, ib, 0] - P[kf + 1, ib, 0])
                    pair_bits.append(f"{labels.get(nm, 'the bob')} " + ("is knocked back" if v0 * v1 < 0 else "carries on through its swing"))
                continue
            i = names.index(nm)
            w = labels.get(nm, f"the {_noun(by[nm])}")
            kf = first_contact(nm, meets)
            if kf is None:
                pair_bits.append(f"{w} never meets anything")
                continue
            pk = P[:, i, :2]
            k1 = next((k for k in range(kf - 1, max(-1, kf - 25), -1) if np.linalg.norm(pk[kf] - pk[k]) >= 0.03), None)
            pre = _unit(pk[kf] - pk[k1]) if k1 is not None else travel_dir(nm)
            k2 = min(T - 1, kf + int(round(1.0 * fps)))
            if np.linalg.norm(pk[k2] - pk[kf]) < 0.03:
                pair_bits.append(f"{w} is stopped almost dead")
                continue
            post = _unit(pk[k2] - pk[kf])
            turn = math.degrees(math.acos(float(np.clip(np.dot(pre, post), -1, 1))))
            lat = post - float(np.dot(post, pre)) * pre
            if turn < 12:
                pair_bits.append(f"{w} carries on in the same direction")
            elif turn > 150:
                pair_bits.append(f"{w} bounces back the way it came")
            else:
                # MV-18
                pair_bits.append(f"{w} is turned about {_deg(turn)} degrees toward {V.side_word(lat, (float(pk[kf][0]), float(pk[kf][1]), float(P[kf, i, 2])), 'outcome turned toward')}")
        bits += pair_bits
    outcome = _an("What happens: " + "; ".join(bits) + ".") if bits else "What happens: nothing on the table is disturbed."
    oracle = base.replace(" Continue the video", f" {outcome} Continue the video")
    return {"sid": sid, "prompt_version": PROMPT_VERSION, "prompt_baseline": base, "prompt_oracle": oracle,
            "outcome_clause": outcome, "launched": launched, "resting": rest, "self_fall": self_fall, "self_move": self_move,
            "hinged_order": flaps + doors}


PROMPT_FIELDS = ("prompt_version", "prompt_baseline", "prompt_oracle", "outcome_clause", "released_objects", "resting_objects")


def _paths(row, root, spec_path, npz_path):
    root = pathlib.Path(root)
    sp = spec_path if isinstance(spec_path, dict) else (pathlib.Path(spec_path) if spec_path else root / row["files"]["scene_spec"])
    nz = pathlib.Path(npz_path) if npz_path else root / row["files"]["rollout_npz"]
    return sp, nz


def make_view(row, world_to_camera, intrinsics=None, *, root=DATASET_ROOT, spec_path=None, motion_axis_deg=None,
              elevation_deg=None, lens_mm=None) -> View:
    """motion_axis_deg defaults to camera.motion_axis_deg of the original spec (the scene's main motion axis, the same for all views)."""
    if motion_axis_deg is None:
        sp, _ = _paths(row, root, spec_path, "-")
        motion_axis_deg = float((json.loads(sp.read_text()).get("camera") or {}).get("motion_axis_deg", 0.0))
    return View(world_to_camera, intrinsics, motion_axis_deg=motion_axis_deg, elevation_deg=elevation_deg, lens_mm=lens_mm)


def prompt_fields_for_view(row: dict, world_to_camera, intrinsics=None, *, root=DATASET_ROOT, spec_path=None, npz_path=None,
                           motion_axis_deg=None, elevation_deg=None, lens_mm=None, return_view: bool = False):
    """Given a metadata row (+ its spec / rollout) and a new camera, return the metadata fields that change for this view.

        world_to_camera: OpenCV 4x4 (x right, y down, z forward), i.e. camera.extrinsics_world_to_camera of render.json;
        intrinsics: the camera.intrinsics dict of render.json (K, lens_mm) or a 3x3 K. elevation_deg / lens_mm: exact plan
        values (optional; otherwise derived from the extrinsics / intrinsics).
    """
    sp, nz = _paths(row, root, spec_path, npz_path)
    V = make_view(row, world_to_camera, intrinsics, root=root, spec_path=sp, motion_axis_deg=motion_axis_deg,
                  elevation_deg=elevation_deg, lens_mm=lens_mm)
    out = one_view(row["sid"], sp, nz, V)
    vl = copy.deepcopy(row.get("visual_layer") or {})
    vl["elevation_deg"] = V.el
    if V.lens is not None:
        vl["lens_mm"] = V.lens
    cam = {"intrinsics": V.intrinsics, "extrinsics_world_to_camera": V.E.tolist()}
    fields = {"prompt_version": out["prompt_version"], "prompt_baseline": out["prompt_baseline"], "prompt_oracle": out["prompt_oracle"],
              "outcome_clause": out["outcome_clause"], "released_objects": out["launched"], "resting_objects": out["resting"],
              "visual_layer": vl, "camera": cam, "view": V.info()}
    return (fields, V) if return_view else fields


def row_for_view(row: dict, world_to_camera, intrinsics=None, *, camera_block: dict | None = None, new_sid: str | None = None, **kw) -> dict:
    """Copy of the whole row with prompts / visual_layer / camera replaced for the new view (camera_block = the whole camera
        block of render.json is inserted as is). Pass it to the short-prompt rich_prompt(row, cuts) with the frozen cut points.
    """
    f = prompt_fields_for_view(row, world_to_camera, intrinsics, **kw)
    r = copy.deepcopy(row)
    for k in PROMPT_FIELDS + ("visual_layer",):
        r[k] = f[k]
    r["camera"] = copy.deepcopy(camera_block) if camera_block is not None else f["camera"]
    r["view"] = f["view"]
    if new_sid:
        r["sid"] = new_sid
    return r


def fields_from_render_json(row: dict, render_json, **kw) -> dict:
    """Directly from the render.json written by the renderer (same format as render_meta/<sid>.json)."""
    rj = json.loads(pathlib.Path(render_json).read_text()) if not isinstance(render_json, dict) else render_json
    cam = rj["camera"]
    return prompt_fields_for_view(row, cam["extrinsics_world_to_camera"], cam["intrinsics"], **kw)


def look_at_camera(az_deg: float, el_deg: float, center, dist: float, lens_mm: float, resolution=(1280, 720)):
    """Same as put() of the scene builder: camera at center + dist (cos el cos az, cos el sin az, sin el), looking at center,
        up = world +z. Returns (world_to_camera 4x4, intrinsics dict).
    """
    az, el = math.radians(az_deg), math.radians(el_deg)
    c = np.asarray(center, float)
    C = c + dist * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    zc = _unit(c - C)
    xc = _unit(np.cross(zc, [0.0, 0.0, 1.0]))
    yc = np.cross(zc, xc)
    R = np.stack([xc, yc, zc])
    E = np.eye(4)
    E[:3, :3] = R
    E[:3, 3] = -R @ C
    W, H = resolution
    f = lens_mm / SENSOR_W_MM * W
    intr = {"K": [[f, 0.0, W / 2], [0.0, f, H / 2], [0.0, 0.0, 1.0]], "f_px": round(f, 4), "lens_mm": float(lens_mm),
            "sensor_mm": [36.0, 24.0], "sensor_fit": "HORIZONTAL", "resolution_px": [W, H], "pixel_aspect": 1.0,
            "convention": "OpenCV pinhole: x right, y down, z forward; no distortion"}
    return E, intr


def project(world_to_camera, K, p):
    """World point -> (u, v, camera z)."""
    E = np.asarray(world_to_camera, float)
    pc = E[:3, :3] @ np.asarray(p, float) + E[:3, 3]
    uv = np.asarray(K, float) @ pc
    return float(uv[0] / uv[2]), float(uv[1] / uv[2]), float(pc[2])


def check_claims(claims, world_to_camera, K) -> list:
    """Verify every claim by projection: lr / lr0 compare the image coordinate u, nf / nf0 the camera z. Returns copies with
        ok and margin (pixels or metres); lr0 / nf0 hold by definition, ok_center says whether they also hold relative to the
        image midline.
    """
    K = np.asarray(K, float)
    out = []
    for c in claims:
        ua, va, za = project(world_to_camera, K, c["a"])
        ub, vb, zb = project(world_to_camera, K, c["b"])
        r = dict(c)
        if c["kind"] in ("lr", "lr0"):
            r["margin"] = ua - ub
            r["ok"] = (ua < ub) if c["word"] == "left" else (ua >= ub)
            if c["kind"] == "lr0":
                r["ok_center"] = (ua < c.get("image_mid_u", K[0, 2])) if c["word"] == "left" else (ua >= c.get("image_mid_u", K[0, 2]))
        else:
            r["margin"] = za - zb
            r["ok"] = (za < zb) if c["word"] == "near" else (za >= zb)
        r["uv_a"], r["z_a"] = (round(ua, 1), round(va, 1)), round(za, 4)
        out.append(r)
    return out
