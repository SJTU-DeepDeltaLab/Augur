"""Asset-level brightness calibration of the 80 room HDRIs (independent of mechanisms; no trajectories, outcomes or test
data are read). A fixed standard table scene is lit only by the HDRI (room mode; wall mode keeps the three original
lamps); one strength per HDRI is solved jointly over four fixed azimuths with AgX and exposure -2, targeting the
median first-frame brightness of the original data (82.2).
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bpy
import numpy as np
import OpenImageIO as oiio
import scene_builder as P
import render_support as V

ROOT=Path(__file__).resolve().parents[3]


def configure(scene,samples):
    scene.render.engine='CYCLES';scene.cycles.samples=samples
    scene.cycles.use_adaptive_sampling=False;scene.cycles.use_denoising=True
    scene.cycles.denoiser='OPENIMAGEDENOISE';scene.cycles.denoising_use_gpu=True
    prefs=bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type='OPTIX';prefs.get_devices()
    for d in prefs.devices:d.use=d.type=='OPTIX'
    if not any(d.type=='OPTIX' for d in prefs.devices):raise RuntimeError('calibration requires a GPU')
    scene.cycles.device='GPU';scene.render.use_persistent_data=True
    scene.render.resolution_x=320;scene.render.resolution_y=180
    scene.render.resolution_percentage=100
    scene.view_settings.view_transform='AgX';scene.view_settings.exposure=-2
    scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGB'


def brightness(path):
    reader=oiio.ImageInput.open(str(path))
    image=reader.read_image(format=oiio.UINT8);reader.close()
    return float(np.asarray(image)[...,:3].mean())


def main():
    argv=sys.argv[sys.argv.index('--')+1:]
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',required=True);ap.add_argument('--frames-root',required=True)
    ap.add_argument('--samples',type=int,default=128);ap.add_argument('--max-iterations',type=int,default=4)
    ap.add_argument('--resume-from',action='append',default=[],help='read finished measurements; unfinished ones are written to a new frames root')
    ap.add_argument('--only',default='');a=ap.parse_args(argv)
    target=82.2;out=Path(a.out).resolve();frames_root=Path(a.frames_root).resolve();frames_root.mkdir(parents=True,exist_ok=False)
    if out.exists():raise FileExistsError(out)
    os.environ['CHAINREACTION_CALIBRATING']='1'
    assets,manifest=V._load_manifest();hdris=list(manifest['hdri'].values())
    if a.only:hdris=[h for h in hdris if h['id'] in set(a.only.split(','))]
    source=Path('data/sideview/specs/L101_marble_topple_run_5k_d00.json')
    base=json.loads(source.read_text());base['scene_id']='hdrical_standard'
    base['camera'].update(azimuth_mode='fixed',azimuth_deg=270.,elevation_deg=26.,lens_mm=50.,target_fill=.72)
    base['camera'].pop('azimuth_offset_deg',None);base['background']['wall_follow_camera_az_deg']=270.
    base['render']['exposure']=-2.
    for ob in base['objects']:ob['material']={'base_color':[.35,.35,.35,1],'roughness':.5,'metallic':0.}
    results={h['id']:{} for h in hdris};start=time.monotonic();reused=0
    for previous in a.resume_from:
        for h in hdris:
            for mode in ('room','wall'):
                record=Path(previous)/mode/h['id']/'measurement.json'
                if not record.is_file():continue
                item=json.loads(record.read_text())
                if item['source_md5']!=hashlib.md5((assets/h['file']).read_bytes()).hexdigest():raise ValueError('HDRI source file changed since the earlier run')
                if item['angles_deg']!=[0,90,180,270]:raise ValueError('different set of azimuths than the earlier run')
                results[h['id']][mode]=item;reused+=1
    (frames_root/'run_config.json').write_text(json.dumps({'target':target,'samples':a.samples,'max_iterations':a.max_iterations,'resumed_records':reused,'resume_from':a.resume_from},indent=2))
    print('[HDRI calibration] resumed_records',reused,flush=True)
    for mode in ('room','wall'):
        if all(mode in results[h['id']] for h in hdris):continue
        standard=copy.deepcopy(base)
        P.build_and_render(standard,frames_root,P.DEFAULT_GATES,False)
        standard['v2']={'background':{'mode':mode,'hdri':hdris[0]['id'],'hdri_rotation_deg':0.,'floor':'ph_brown_floor_tiles' if mode=='room' else None,
                       'table':'ph_teak_veneer','wall':'ph_white_plaster_02' if mode=='wall' else None}}
        V._background(standard,assets,manifest)
        scene=bpy.context.scene;configure(scene,a.samples)
        nt=scene.world.node_tree
        env=next(n for n in nt.nodes if n.type=='TEX_ENVIRONMENT')
        rot=next(n for n in nt.nodes if n.type=='MAPPING')
        bg=next(n for n in nt.nodes if n.type=='BACKGROUND')
        for index,h in enumerate(hdris):
            if mode in results[h['id']]:continue
            folder=frames_root/mode/h['id'];folder.mkdir(parents=True)
            env.image=bpy.data.images.load(str(assets/h['file']),check_existing=True)
            strength=1.0;history=[];final=None
            for iteration in range(a.max_iterations):
                bg.inputs['Strength'].default_value=strength
                means=[]
                for angle in (0,90,180,270):
                    rot.inputs['Rotation'].default_value[2]=math.radians(angle)
                    png=folder/f'iter{iteration}_rot{angle:03d}.png';scene.render.filepath=str(png)
                    bpy.ops.render.render(write_still=True)
                    means.append(brightness(png))
                mean=float(np.mean(means));history.append({'strength':strength,'angles_deg':[0,90,180,270],'means':means,'mean':mean})
                if abs(mean-target)<2 or iteration==a.max_iterations-1:
                    final=history[-1];break
                strength=float(np.clip(strength*(target/max(1e-3,mean))**2.2,.003,50.))
            results[h['id']][mode]={**final,'source_file':h['file'],'source_md5':hashlib.md5((assets/h['file']).read_bytes()).hexdigest(),
                    'standard_mean_within_55_115':55<=final['mean']<=115,'all_angles_within_55_115':all(55<=x<=115 for x in final['means']),
                    'history':history,'reference_images':str(folder)}
            with (folder/'measurement.json').open('x') as f:json.dump(results[h['id']][mode],f,indent=2)
            print(f'[HDRI calibration] {mode} {index+1}/{len(hdris)} {h["id"]}: strength={final["strength"]:.5f} mean={final["mean"]:.2f} angles={[round(x,1) for x in final["means"]]}',flush=True)
    report={'schema':'chainreaction.offcenter.hdri-calibration.v1','target_mean_rgb_255':target,'source_target':'original dataset first-frame median 82.2; original p10/p90=60.4/105.0',
            'exposure':-2.,'view_transform':'AgX','calibration_resolution':[320,180],'cycles_samples':a.samples,'denoising_gpu':True,
            'standard_spec_source':str(source),'standard_geometry':'fixed original L101 t0; neutral object albedo; median table/floor/wall PBR textures',
            'read_rollouts':False,'read_outcomes':False,'room_lighting':'HDRI only','wall_lighting':'original lamps + HDRI',
            'hdris':results,'elapsed_s':time.monotonic()-start,'resumed_records':reused,'resume_roots':a.resume_from}
    with out.open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print('[HDRI calibration] DONE',out,'elapsed_s',report['elapsed_s'],flush=True)

if __name__=='__main__':main()
