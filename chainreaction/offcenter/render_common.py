"""Helpers shared by the off-center planning, rendering and assembly code.

legacy_requirements(spec): side-view assets (HDRIs, textures, meshes) that a scene spec actually references.
assign(items, weights): longest-processing-time assignment of plan items to shards by clip frames.
make_spec(spec, item, candidate): the off-center render spec of one plan item for one camera candidate.
"""
import copy
import json
from pathlib import Path

DEFAULT_WEIGHTS = "0:1"


def legacy_requirements(spec):
    """List only the asset files that the original spec actually references (no complete legacy asset library required)."""
    required={'hdri':set(),'textures':set(),'cmp_meshes':set()}
    h=spec.get('background',{}).get('hdri')
    if h:required['hdri'].add(h+'.hdr')
    def visit(value):
        if isinstance(value,dict):
            if value.get('pbr_set'):
                for suffix in ('diff','rough','nor_gl'):required['textures'].add(f"{value['pbr_set']}_{suffix}_2k.jpg")
            if value.get('mesh_file'):required['cmp_meshes'].add(Path(value['mesh_file']).name)
            for v in value.values():visit(v)
        elif isinstance(value,list):
            for v in value:visit(v)
    visit(spec)
    return {k:sorted(v) for k,v in required.items()}


def assign(items,weights):
    load={k:0. for k in weights}; out={k:[] for k in weights}
    for it in sorted(items,key=lambda x:(-int(x['frames']),x['sid'])):
        k=min(weights,key=lambda k:(load[k]/weights[k],k)); out[k].append(it); load[k]+=int(it['frames'])
    return out


def make_spec(sp,it,c):
    sp=copy.deepcopy(sp); sp['scene_id']=it['sid']; sp['framing_envelope']=copy.deepcopy(it['framing_envelope'])
    camera=sp.setdefault('camera',{})
    camera.update({k:c[k] for k in ('azimuth_deg','elevation_deg','lens_mm','target_fill','shift_x','shift_y')})
    camera['azimuth_mode']='fixed'; camera.pop('azimuth_offset_deg',None)
    camera['note']=f"off-center: mechanism design envelope + frozen random draws; original configuration {it['orig']}, candidate {c.get('candidate_id')}"
    bg=sp.setdefault('background',{}); bg['wall_follow_camera_az_deg']=c['azimuth_deg']
    sp['v2']=copy.deepcopy(it['v2'])
    if sp['v2']['background']['mode']=='wall':
        sp['v2']['background']['hdri_rotation_deg']=round((float(it['v2']['background']['hdri_rotation_deg'])-float(c['azimuth_deg'])-90.)%360.,6)
    if 'props_n' in c:
        sp['v2']['props']['n']=int(c['props_n']);sp['v2']['props']['asset_ids']=sp['v2']['props']['asset_ids'][:int(c['props_n'])]
    return sp
