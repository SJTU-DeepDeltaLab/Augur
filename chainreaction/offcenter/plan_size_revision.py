"""Size revision of the off-center plan: fill in [0.55, 0.85], smaller shifts and three pre-frozen fallback levels; derived
only from the earlier frozen plan, mechanism envelopes and the seed (no trajectories or outcomes); writes a new file.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
REPO=Path(__file__).resolve().parents[2];sys.path.insert(0,str(REPO))
from chainreaction.offcenter.camera_math import project_envelope, shift_for_envelope
from chainreaction.offcenter.plan import rng_of

POLICY=[{'stage':0,'fill_floor':.55,'shift_fraction_scale':.65,'props_n':'original'},
        {'stage':1,'fill_floor':.75,'shift_fraction_scale':.30,'props_n':'original'},
        {'stage':2,'fill_fixed':.85,'shift_fraction_scale':.10,'props_n':2}]

def revise(it):
    it=copy.deepcopy(it);original=it['cands'];cands=[];base=round(float(it['target_fill'])+.10,6)
    for policy in POLICY:
        fill=policy.get('fill_fixed',max(base,policy.get('fill_floor',base)))
        for source in original:
            ci=source['candidate_id'];c={k:source[k] for k in ('azimuth_deg','delta_deg','elevation_deg','lens_mm','candidate_id')}
            c['target_fill']=fill
            raw=shift_for_envelope(it['framing_envelope'],c,rng_of(20261105,it['orig'],'shift',ci))
            b=raw['envelope_bbox2d'];s=policy['shift_fraction_scale']
            dx=((b[0]+b[2])/2-.5)*(1-s);dy=((b[1]+b[3])/2-.5)*(1-s)
            c['shift_x']=round(raw['shift_x']+dx,9);c['shift_y']=round(raw['shift_y']-dy*360/640,9)
            c['envelope_bbox2d']=[b[0]-dx,b[1]-dy,b[2]-dx,b[3]-dy]
            c['envelope_bbox2d_convention']='normalized_top_left'
            c['fallback_stage']=policy['stage'];c['attempt_id']=f"s{policy['stage']}_c{ci}"
            c['props_n']=it['v2']['props']['n'] if policy['props_n']=='original' else policy['props_n']
            cands.append(c)
    it['cands']=cands;it['order']=[c['candidate_id'] for c in cands];it['target_fill']=base
    it['camera_policy']='offcenter-size-revision-20261105';return it

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',default='data/plans/offcenter_plan_balanced.json')
    p.add_argument('--out',default='data/plans/offcenter_plan_size_revision.json');p.add_argument('--workers',type=int,default=8);a=p.parse_args()
    source=Path(a.source);plan=json.loads(source.read_text());start=time.time();items=[]
    if int(plan['summary']['seed'])!=20261105:raise ValueError('this revision is frozen with seed=20261105; other seeds need an explicit new version')
    with ProcessPoolExecutor(a.workers) as pool:
        for i,it in enumerate(pool.map(revise,plan['items'],chunksize=16)):
            items.append(it)
            if (i+1)%1000==0:print(f'{i+1}/{len(plan["items"])} {time.time()-start:.1f}s',flush=True)
    summary={**plan['summary'],'version':'offcenter-size-revision-20261105','target_fill_range':[.55,.85],'fallback_policy':POLICY,
             'fallback_order':'complete mechanism candidate order within each stage; first passing attempt wins; no trajectory-conditioned parameter updates',
             'requires_hdri_calibration':True,'size_targets_pixels':{'p10':17.01,'p50':25.83},
             'source_plan':str(source),'source_plan_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'revision_seconds':round(time.time()-start,3)}
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as f:json.dump({**plan,'summary':summary,'items':items},f,ensure_ascii=False,separators=(',',':'))
    print(json.dumps(summary,ensure_ascii=False,indent=2));return 0

if __name__=='__main__':raise SystemExit(main())
