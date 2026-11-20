"""Pure-geometry estimate of sizes and prop placement for the whole off-center plan (initial specs, frozen cameras,
mechanism keep-out zones, seed only). Reproduces Blender's random placement and world-AABB projection; it does not load
trajectories and does not replace the motion occlusion / collision checks.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
REPO=Path(__file__).resolve().parents[2];sys.path.insert(0,str(REPO))
from chainreaction.offcenter.size_geometry import object_corners, project_boxes, camera_RT, quantiles
_DATA=None;_PROPS=None
_CORNERS=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)],float)

def init(data,props):
    global _DATA,_PROPS
    _DATA=Path(data);_PROPS=props

@lru_cache(maxsize=512)
def load_keep(path):return json.loads((REPO/path).read_text())

@lru_cache(maxsize=1024)
def free_radius(mid,center,size,margin,path):
    cx,cy=center;hx,hy=np.asarray(size)/2
    x,y=np.meshgrid(np.linspace(cx-hx,cx+hx,97),np.linspace(cy-hy,cy+hy,65));dist=np.minimum(hx-abs(x-cx),hy-abs(y-cy))-.004
    for x0,y0,x1,y1 in load_keep(path)['rectangles_xy']:
        dx=np.maximum(np.maximum(x0-x,x-x1),0);dy=np.maximum(np.maximum(y0-y,y-y1),0)
        dist=np.minimum(dist,np.hypot(dx,dy)-margin)
    return max(0.,float(dist.max()))

def placement(it,sp,c):
    cfg=it['v2']['props'];keep=load_keep(cfg['keepout']);wb=sp['workbench'];center=tuple(wb.get('center_xy_m',[0,0]));size=tuple(wb['size_xy_m'])
    margin=cfg['margin_m'];fr=free_radius(it['mid'],center,size,margin,cfg['keepout']);cx,cy=center;hx,hy=np.asarray(size)/2;z=wb['top_z_m'];placed=[]
    R,C=camera_RT(it['framing_envelope'],c);f=c['lens_mm']/36*640;px=320-c['shift_x']*640;py=180+c['shift_y']*640
    rng=random.Random(int(it['v2']['seed']));n=int(c.get('props_n',cfg['n']))
    for idx,asset in enumerate(cfg['asset_ids'][:n]):
        original=np.asarray(_PROPS[asset]['size_xyz_m'],float);ratio=math.hypot(original[0],original[1])/(2*max(original));limit=min(.135,.82*fr/max(ratio,1e-8))
        if limit<.03:return False,'free_area_too_narrow',idx
        scale=rng.uniform(.03,limit)/max(original);yaw=rng.uniform(-math.pi,math.pi);actual=original*scale;radius=math.hypot(actual[0],actual[1])/2
        bound=np.array([abs(math.cos(yaw))*actual[0]+abs(math.sin(yaw))*actual[1],abs(math.sin(yaw))*actual[0]+abs(math.cos(yaw))*actual[1],actual[2]])/2
        offset=_CORNERS*bound;found=False
        for trial in range(1600):
            x=rng.uniform(cx-hx+radius+.004,cx+hx-radius-.004);y=rng.uniform(cy-hy+radius+.004,cy+hy-radius-.004)
            rr=radius+margin
            if any(a-rr<=x<=d+rr and b-rr<=y<=e+rr for a,b,d,e in keep['rectangles_xy']):continue
            if any(math.hypot(x-a,y-b)<radius+r+.015 for a,b,r in placed):continue
            pc=(offset+np.array([x,y,z+.0003+actual[2]/2])-C)@R.T
            u=(f*pc[:,0]/pc[:,2]+px)/640;v=(f*pc[:,1]/pc[:,2]+py)/360
            box=[u.min(),v.min(),u.max(),v.max(),pc[:,2].min()]
            if min(box[:2])<.01 or max(box[2:4])>.99 or box[4]<=0:continue
            if idx<cfg['n_outer_min'] and max(abs((box[0]+box[2])/2-.5),abs((box[1]+box[3])/2-.5))<=.2:continue
            placed.append((x,y,radius));found=True;break
        if not found:return False,'no_visible_outer_placement',idx
    return True,'',n

def one(it):
    sp=json.loads((_DATA/'specs'/(it['orig']+'.json')).read_text());ids,points=object_corners(sp)
    _,first=project_boxes(points,it['framing_envelope'],it['cands'][0]);chosen=None;reasons=Counter()
    for pos,c in enumerate(it['cands']):
        okay,reason,idx=placement(it,sp,c)
        if okay:chosen=(pos,c);break
        reasons[reason]+=1
    result={'sid':it['sid'],'mid':it['mid'],'objects':ids,'first_sizes':first.tolist(),'geometry_pass':chosen is not None,'rejection_counts':dict(reasons)}
    if chosen:
        pos,c=chosen;boxes,sizes=project_boxes(points,it['framing_envelope'],c)
        result.update(pos=pos,attempt_id=c.get('attempt_id'),fallback_stage=c.get('fallback_stage',0),candidate_id=c['candidate_id'],selected_sizes=sizes.tolist(),selected_boxes=boxes.tolist())
    return result

def real_sizes(data,sids):
    result=[];n=0;miss=[]
    for sid in sids:
        path=Path(data)/'render_meta'/(sid+'.json')
        if not path.exists():miss.append(sid);continue
        rj=json.loads(path.read_text());po=rj['tracks_2d']['per_object'];n+=1
        for boxes in po.values():
            b=boxes[0];result.append(math.sqrt(max(0,(b[2]-b[0])*640*(b[3]-b[1])*360)))
    return {'rows':n,'objects':len(result),'quantiles_pixels':quantiles(result),'missing_sids':miss}

def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',default='data/plans/offcenter_plan_size_revision.json');p.add_argument('--data',required=True);p.add_argument('--assets',default='data/offcenter_assets/manifest.json');p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=8);p.add_argument('--old-mv-root',default='');a=p.parse_args()
    plan=json.loads(Path(a.plan).read_text());items=plan['items'];props={p['id']:p for p in json.loads(Path(a.assets).read_text())['props']}
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);start=time.time();results=[]
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(a.data,props)) as pool:
        with (out/'per_row.jsonl').open('x') as f:
            for i,result in enumerate(pool.map(one,items,chunksize=8)):
                results.append(result);f.write(json.dumps(result,separators=(',',':'))+'\n')
                if (i+1)%500==0:print(f'{i+1}/{len(items)} {time.time()-start:.1f}s',flush=True)
    first=[v for r in results for v in r['first_sizes']];selected=[v for r in results if r['geometry_pass'] for v in r['selected_sizes']];fails=[r for r in results if not r['geometry_pass']]
    original_rows=[json.loads(l) for l in (Path(a.data)/'metadata.jsonl').read_text().splitlines()]
    eligible=[r['sid'] for r in original_rows if int(r['video']['frames'])<168]
    chosen=sorted(eligible,key=lambda sid:(hashlib.sha256(('mv2-r2-own400:'+sid).encode()).hexdigest(),sid))[:400]
    old=real_sizes(a.data,chosen);old['selection']='first 400 SHA256(mv2-r2-own400:<sid>) among own original frames<168';old['sids']=chosen
    report={'rows':len(results),'objects':len(first),'metric':'sqrt((x1-x0)*640*(y1-y0)*360), first-frame local bound_box corners, no clipping',
            'planned_first_camera':quantiles(first),'geometry_first_pass_camera':quantiles(selected),'targets_pixels':{'p10':17.01,'p50':25.83},
            'target_pass':bool(np.percentile(first,10)>=17.01 and np.percentile(first,50)>=25.83),
            'geometry_allfail_rows':len(fails),'geometry_allfail_fraction':len(fails)/len(results),'allfail_by_mechanism':dict(Counter(r['mid'] for r in fails)),
            'geometry_fallback_stage_counts':dict(Counter(r.get('fallback_stage','allfail') for r in results)),
            'geometry_attempt_position_counts':dict(Counter(r.get('pos','allfail') for r in results)),
            'geometry_rejection_counts':dict(sum((Counter(r['rejection_counts']) for r in results),Counter())),
            'own_original_hash400':old,'user_original_reference':{'rows':400,'objects':983,'quantiles_pixels':{'p10':18.9,'p25':23.4,'p50':28.7,'p75':34.7,'p90':42.5}},
            'limitations':'Geometry allfail only estimates frozen prop placement. It excludes trajectory collision safety and motion-ray visibility; it is NOT the true full-candidate visibility allfail rate. Mesh import rounding can differ near thresholds. Actual first passing candidate must still be chosen by unchanged trajectory visibility gates.',
            'trajectory_reads':0,'seconds':round(time.time()-start,3)}
    if a.old_mv_root:
        rs=[json.loads(l) for l in (Path(a.old_mv_root)/'metadata.jsonl').read_text().splitlines()];report['available_old_mv_sample']=real_sizes(a.old_mv_root,[r['sid'] for r in rs]);report['available_old_mv_sample']['scope']='local existing mini only; not representative full multiview data'
    with (out/'summary.json').open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k not in ('own_original_hash400','geometry_attempt_position_counts')},ensure_ascii=False,indent=2));return 0

if __name__=='__main__':raise SystemExit(main())
