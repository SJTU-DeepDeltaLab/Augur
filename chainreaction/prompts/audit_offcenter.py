"""Prompt audit of the whole off-center plan (preferred camera + frozen looks): hard checks for numbers / outcome words /
position hints and the leak test. Trajectories are read only for this offline audit and never fed back into the plan;
after rendering, the assembly repeats the same checks with the actual candidates and measured intrinsics.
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
from chainreaction.prompts import offcenter as P
from chainreaction.prompts.short_prompt_offcenter import rich_prompt, cuts_from_rows, components, leak_test
from chainreaction.offcenter.render_common import make_spec
from chainreaction.offcenter.camera_math import project_envelope

_DATA=None;_ROWS=None;_HDRI=None

def initialize(data,rows,hdri):
    global _DATA,_ROWS,_HDRI
    _DATA=Path(data);_ROWS=rows;_HDRI=hdri

def one(it):
    try:
        old=_ROWS[it['orig']];sp=json.loads((_DATA/old['files']['scene_spec']).read_text());c=it.get('projection_first',{}).get('camera') or it['cands'][0]
        sp=make_spec(sp,it,c);env=it['framing_envelope'];center=(np.array(env['min'])+np.array(env['max']))/2
        pose=project_envelope(env,c);E,intr=P.look_at_camera(c['azimuth_deg'],c['elevation_deg'],center,pose['distance'],c['lens_mm'],(640,360))
        intr['K'][0][2]-=c['shift_x']*640;intr['K'][1][2]+=c['shift_y']*640
        f,view=P.prompt_fields_for_view(old,E,intr,root=_DATA,spec_path=sp,npz_path=_DATA/old['files']['rollout_npz'],motion_axis_deg=it['motion_axis_deg'],return_view=True)
        row=copy.deepcopy(old);row.update(f);row['sid']=it['sid'];row['v2']=copy.deepcopy(it['v2']);row['v2']['background']['category']=_HDRI[it['v2']['background']['hdri']]['category']
        text=rich_prompt(row,cuts_from_rows([]));comp=components(row,cuts_from_rows([]))
        claims=P.check_claims(view.claims,E,intr['K']);bad=[x for x in claims if (not x['ok'] or x.get('ok_center') is False) and abs(x['margin'])>1e-5]
        comp.update(bg_mode=it['v2']['background']['mode'],hdri=it['v2']['background']['hdri'],prop_assets='|'.join(it['v2']['props']['asset_ids']),reskin='|'.join(sorted(v['look'] for v in it['v2']['reskin'].values())),fill_bin=str(int((it['target_fill']-.45)/.05)))
        return {'sid':it['sid'],'mechanism':it['mid'],'outcome':old['outcome'],'split':it['split'],'prompt':text,'components':comp,'claims':len(claims),'bad_claims':bad,'reskin_names':[v['name'] for v in it['v2']['reskin'].values()]}
    except Exception as exc:return {'sid':it['sid'],'error':f'{type(exc).__name__}: {exc}'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',default='data/plans/offcenter_plan_balanced.json');p.add_argument('--data',required=True);p.add_argument('--assets',default='data/offcenter_assets/manifest.json');p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=8);p.add_argument('--limit',type=int,default=0);a=p.parse_args()
    plan_digest=hashlib.sha256(Path(a.plan).read_bytes()).hexdigest();plan=json.loads(Path(a.plan).read_text());items=[it for it in plan['items'] if not it.get('pre_rejected')];items=[dict(it,cands=it['cands'][:1]) for it in items]
    if a.limit:items=items[:a.limit]
    rows={r['sid']:r for r in (json.loads(l) for l in (Path(a.data)/'metadata.jsonl').read_text().splitlines())};hdri={h['id']:h for h in json.loads(Path(a.assets).read_text())['hdri']}
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);start=time.time();results=[]
    with ProcessPoolExecutor(a.workers,initializer=initialize,initargs=(a.data,rows,hdri)) as pool:
        for i,r in enumerate(pool.map(one,items,chunksize=16)):
            results.append(r)
            if (i+1)%1000==0:print(f'{i+1}/{len(items)} {time.time()-start:.1f}s',flush=True)
    failures=[r for r in results if 'error' in r];okay=[r for r in results if 'error' not in r]
    with (out/'prompts.jsonl').open('x') as f:
        for r in okay:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    summary={'planned':len(items),'generated':len(okay),'errors':failures,'claims':sum(r['claims'] for r in okay),'bad_claims':sum(len(r['bad_claims']) for r in okay),'max_words':max((len(r['prompt'].split()) for r in okay),default=0),'new_names_all_mentioned':all(all(n in r['prompt'] or n.capitalize() in r['prompt'] for n in r['reskin_names']) for r in okay),'seconds':time.time()-start,'plan_sha256_frozen_before_outcome_audit':plan_digest,'camera_scope':'frozen initial geometry first passing candidate (or legacy first camera); actual rendered fallback rechecked at assembly'}
    if any(r['split']=='val' for r in okay) and any(r['split']=='train' for r in okay):
        summary['leak_test']=leak_test(okay,[r['components'] for r in okay],{r['sid']:r['split'] for r in okay},['elev5','lens5','wall','env','setup','props','appearance','bg_mode','hdri','prop_assets','reskin','fill_bin'])
    with (out/'summary.json').open('x') as f:json.dump(summary,f,ensure_ascii=False,indent=2)
    print(json.dumps(summary,ensure_ascii=False,indent=2));return int(bool(failures or summary['bad_claims'] or not summary['new_names_all_mentioned']))

if __name__=='__main__':raise SystemExit(main())
