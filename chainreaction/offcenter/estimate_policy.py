"""Feasibility comparison of the eight-direction shift with the 18.9 px minimum object size (estimate only, no render
jobs). Reads only initial specs, keep-out zones, frozen candidates and the seed; audits of the correlation between
shift and motion direction happen after the selection and cannot feed back into it.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
REPO=Path(__file__).resolve().parents[2];sys.path.insert(0,str(REPO))
from chainreaction.offcenter import keepout_layout as LAYOUT
from chainreaction.offcenter.size_geometry import object_corners, project_boxes, camera_RT, quantiles
from chainreaction.offcenter.camera_math import project_envelope
from chainreaction.offcenter.plan import rng_of

SIZE_THRESHOLD_PX=18.9
DIRECTIONS=[('right',1,0),('up_right',1,-1),('up',0,-1),('up_left',-1,-1),('left',-1,0),('down_left',-1,1),('down',0,1),('down_right',1,1)]
RANGES=[(.55,.75),(.60,.78),(.60,.82),(.60,.88),(.65,.90),(.70,.92)]
POLICIES=[{'id':f'f{int(lo*100):02d}_{int(hi*100):02d}_{amp}','fill_range':[lo,hi],'amplitude_policy':amp} for lo,hi in RANGES for amp in ('a10','random10_16')]
_DATA=None

def initialize(data,props):
    global _DATA
    _DATA=Path(data);LAYOUT.init(data,props)

def fills(start,maximum):
    out=[round(start,6)]
    while out[-1]+.04<maximum-1e-8:out.append(round(out[-1]+.04,6))
    if abs(out[-1]-maximum)>1e-8:out.append(maximum)
    return out

def offset_candidate(env,c,amplitude,direction):
    _,dx,dy=DIRECTIONS[direction];du,dv=amplitude*dx,amplitude*dy
    out=dict(c,shift_x=-du,shift_y=dv*360/640)
    b=project_envelope(env,c)['bbox'];box=[b[0]+du,1-b[3]+dv,b[2]+du,1-b[1]+dv]
    if min(box[:2])<.025-1e-8 or max(box[2:])>.975+1e-8:return None
    out['envelope_bbox2d']=box;out['envelope_bbox2d_convention']='normalized_top_left'
    return out

def correlation_record(it,c,du,dv):
    R,C=camera_RT(it['framing_envelope'],c);center=(np.asarray(it['framing_envelope']['min'])+np.asarray(it['framing_envelope']['max']))/2
    axis=math.radians(it['motion_axis_deg']);points=np.stack([center,center+.05*np.array([math.cos(axis),math.sin(axis),0])]);pc=(points-C)@R.T
    f=c['lens_mm']/36*640;uv=f*pc[:,:2]/pc[:,2:3];motion=uv[1]-uv[0];offset=np.array([du*640,dv*360])
    if np.linalg.norm(offset)<1e-12:return {'cos':None,'cos2':None,'offset_unit':[0.,0.],'motion_unit':(motion/np.linalg.norm(motion)).tolist()}
    motion/=np.linalg.norm(motion);offset/=np.linalg.norm(offset);co=float(np.dot(motion,offset))
    return {'cos':co,'cos2':2*co*co-1,'offset_unit':offset.tolist(),'motion_unit':motion.tolist()}

def one(it):
    sp=json.loads((_DATA/'specs'/(it['orig']+'.json')).read_text());ids,corners=object_corners(sp);env=it['framing_envelope'];cache={};results={}
    wb=sp['workbench'];cfg=it['v2']['props'];fr=LAYOUT.free_radius(it['mid'],tuple(wb.get('center_xy_m',[0,0])),tuple(wb['size_xy_m']),cfg['margin_m'],cfg['keepout'])
    impossible_prop=False
    for asset in cfg['asset_ids'][:cfg['n']]:
        sz=np.array(LAYOUT._PROPS[asset]['size_xyz_m']);ratio=math.hypot(sz[0],sz[1])/(2*max(sz))
        if min(.135,.82*fr/max(ratio,1e-8))<.03:impossible_prop=True
    for policy in POLICIES:
        lo,hi=policy['fill_range'];base=lo+(it['target_fill']-.45)/.30*(hi-lo);cap=policy.get('fill_cap',hi);counts=Counter();chosen=None;any_size=False;any_offset=False
        first_order=rng_of(20261105,it['orig'],'MSG08-offset',it['cands'][0]['candidate_id']).permutation(8).tolist()
        if impossible_prop:
            results[policy['id']]={'ok':False,'reason':'fixed_props_and_keepout_incompatible','object_count':len(ids),'initial_direction':DIRECTIONS[first_order[0]][0]};continue
        for candidate_pos,old in enumerate(it['cands']):
            ci=old['candidate_id'];order=rng_of(20261105,it['orig'],'MSG08-offset',ci).permutation(8).tolist()
            amin=policy.get('amplitude_min',.10)
            a0=amin if policy['amplitude_policy']=='a10' else float(rng_of(20261105,it['orig'],'MSG08-amplitude',ci).uniform(amin,.16))
            amplitudes=[a0]+([amin] if a0>amin+1e-10 else [])+[.08,.04,0.]
            for fi,fill in enumerate(fills(base,cap)):
                key=(ci,fill)
                if key not in cache:
                    camera={k:old[k] for k in ('azimuth_deg','delta_deg','elevation_deg','lens_mm','candidate_id')};camera['target_fill']=fill
                    _,sizes=project_boxes(corners,env,camera);cache[key]=(camera,sizes)
                camera,sizes=cache[key]
                if min(sizes)<SIZE_THRESHOLD_PX-1e-9:counts['size_levels_rejected']+=1;continue
                any_size=True
                for ai,amp in enumerate(amplitudes):
                    for di,direction in enumerate(order if amp else order[:1]):
                        c=offset_candidate(env,camera,amp,direction)
                        if c is None:counts['envelope_offset_rejected']+=1;continue
                        if policy.get('require_both_centers'):
                            b=c['envelope_bbox2d'];ob=max(abs((b[0]+b[2])/2-.5),abs((b[1]+b[3])/2-.5))
                            if amp<.10 or ob<.1005:counts['both_centers_rejected']+=1;continue
                        any_offset=True
                        okay,reason,_=LAYOUT.placement(it,sp,c)
                        if not okay:counts['prop_'+reason]+=1;continue
                        _,dx,dy=DIRECTIONS[direction];du,dv=amp*dx,amp*dy;b=c['envelope_bbox2d'];bbox_offset=[(b[0]+b[2])/2-.5,(b[1]+b[3])/2-.5]
                        chosen={'ok':True,'object_count':len(ids),'sizes':sizes.tolist(),'minimum_px':float(min(sizes)),
                                'candidate_pos':candidate_pos,'candidate_id':ci,'fill_step':fi,'fill':fill,'amplitude_step':ai,'direction_step':di,
                                'direction':DIRECTIONS[direction][0] if amp else 'center','offset_uv':[du,dv],'offset_max':amp,'offset_bbox_uv':bbox_offset,'offset_bbox_max':max(map(abs,bbox_offset)),
                                'camera':c,'initial_direction':DIRECTIONS[first_order[0]][0],'rejections':dict(counts)}
                        break
                    if chosen:break
                if chosen:break
            if chosen:break
        if chosen:
            chosen['correlation']=correlation_record(it,chosen['camera'],*chosen['offset_uv']);results[policy['id']]=chosen
        else:
            reason='size_impossible_with_pool_and_fill_cap' if not any_size else ('size_offset_incompatible' if not any_offset else 'prop_layout_all_candidates_failed')
            results[policy['id']]={'ok':False,'reason':reason,'object_count':len(ids),'rejections':dict(counts),'initial_direction':DIRECTIONS[first_order[0]][0]}
    return {'sid':it['sid'],'mid':it['mid'],'split':it['split'],'objects':ids,'policies':results}

def summary(rows,policy):
    pr=[r['policies'][policy['id']] for r in rows];ok=[r for r in pr if r['ok']];bad=[r for r in pr if not r['ok']];sizes=[v for r in ok for v in r['sizes']]
    cos=np.array([r['correlation']['cos'] for r in ok if r['correlation']['cos'] is not None]);cos2=np.array([r['correlation']['cos2'] for r in ok if r['correlation']['cos2'] is not None]);offs=np.array([max(abs(r['camera']['shift_x']),abs(r['camera']['shift_y']*640/360)) for r in ok]);bbox=np.array([r['offset_bbox_max'] for r in ok]);mask=(offs>=.1);both=mask&(bbox>=.1)
    vec=np.array([r['correlation']['offset_unit']+r['correlation']['motion_unit'] for r in ok]);corr=np.corrcoef(vec.T)[:2,2:].tolist()
    result={**policy,'requested_configs':len(rows),'accepted_configs':len(ok),'accepted_objects':len(sizes),'failed_configs':len(bad),'failed_fraction':len(bad)/len(rows),
            'failure_reasons':dict(Counter(r['reason'] for r in bad)),'size_quantiles_px':quantiles(sizes),'min_object_px':min(sizes),
            'all_objects_ge18_9':bool(min(sizes)>=18.9-1e-9),'configs_ge19_272856':sum(r['minimum_px']>=19.272856139116683 for r in ok),
            'obvious_offset_3d_fraction_accepted':float(mask.mean()),'obvious_offset_3d_fraction_requested':float(mask.sum()/len(rows)),
            'obvious_both_centers_fraction_accepted':float(both.mean()),'offset_3d_quantiles':{f'p{q}':float(np.percentile(offs,q)) for q in (0,10,25,50,75,90,100)},
            'offset_bbox_quantiles':{f'p{q}':float(np.percentile(bbox,q)) for q in (0,10,25,50,75,90,100)},
            'final_direction_counts':dict(Counter(r['direction'] for r in ok)),'initial_direction_counts':dict(Counter(r['initial_direction'] for r in pr)),
            'fallback':{'camera_position':dict(Counter(r['candidate_pos'] for r in ok)),'fill_step':dict(Counter(r['fill_step'] for r in ok)),'amplitude_step':dict(Counter(r['amplitude_step'] for r in ok)),'direction_step':dict(Counter(r['direction_step'] for r in ok)),
                        'any_fallback_configs':sum(any(r[k]>0 for k in ('candidate_pos','fill_step','amplitude_step','direction_step')) for r in ok)},
            'offset_motion_design_correlation':{'nonzero_offsets':len(cos),'mean_cos':float(cos.mean()),'mean_cos2':float(cos2.mean()),'mean_abs_cos':float(abs(cos).mean()),'parallel_fraction_abs_cos_ge_cos30':float((abs(cos)>=np.cos(np.pi/6)).mean()),'perpendicular_fraction_abs_cos_le_cos60':float((abs(cos)<=.5).mean()),'pearson_offset_unit_xy_vs_motion_unit_xy':corr,
                'convention':'pixel-space unit vectors; mechanism motion_axis_deg projected at frozen design-envelope center; signed cos and axial cos(2theta) both reported; no future trajectory'},
            'core_targets_met_on_kept_geometry':bool(mask.mean()>=.9 and min(sizes)>=18.9-1e-9),'soft_median_met':bool(np.median(sizes)>=28.7)}
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',default='data/plans/offcenter_plan_balanced.json');p.add_argument('--data',required=True);p.add_argument('--assets',default='data/offcenter_assets/manifest.json');p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=8);p.add_argument('--limit',type=int,default=0);a=p.parse_args()
    src=Path(a.source);plan=json.loads(src.read_text());items=plan['items']
    if a.limit:items=items[:a.limit]
    manifest=json.loads(Path(a.assets).read_text());props={p['id']:p for p in manifest['props']};out=Path(a.out);out.mkdir(parents=True,exist_ok=False);rows=[];start=time.time()
    with (out/'per_row_candidates.jsonl').open('x') as f,ProcessPoolExecutor(a.workers,initializer=initialize,initargs=(a.data,props)) as pool:
        for i,row in enumerate(pool.map(one,items,chunksize=8)):
            rows.append(row);f.write(json.dumps(row,separators=(',',':'))+'\n')
            if (i+1)%500==0:print(f'{i+1}/{len(items)} {time.time()-start:.1f}s',flush=True)
    summary_rows=[summary(rows,p) for p in POLICIES]
    record={'source_plan':str(src),'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'candidate_results_sha256':hashlib.sha256((out/'per_row_candidates.jsonl').read_bytes()).hexdigest(),
            'configs':len(items),'dynamic_objects':sum(len(r['objects']) for r in rows),'minimum_threshold_px':SIZE_THRESHOLD_PX,'policies':summary_rows,'seconds':round(time.time()-start,2),
            'scope':'projection plus frozen static prop placement only; no trajectory reads and no renders; allfail is not a substitute for full trajectory visibility',
            'selection_frozen_before_direction_audit':True,'rendering_requires_user_confirmation':True}
    with (out/'summary.json').open('x') as f:json.dump(record,f,ensure_ascii=False,indent=2)
    for r in summary_rows:print(r['id'],'keep',r['accepted_configs'],'fail',r['failed_configs'],'p10/50',round(r['size_quantiles_px']['p10'],2),round(r['size_quantiles_px']['p50'],2),'offset>=.10',round(r['obvious_offset_3d_fraction_accepted']*100,2),'cos/cos2',round(r['offset_motion_design_correlation']['mean_cos'],3),round(r['offset_motion_design_correlation']['mean_cos2'],3))
    return 0

if __name__=='__main__':raise SystemExit(main())
