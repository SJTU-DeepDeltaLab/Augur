"""CPU-only contract checks of the frozen off-center plan (plan, specs and keep-out zones only; no trajectories)."""
from __future__ import annotations
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
REPO=Path(__file__).resolve().parents[2];sys.path.insert(0,str(REPO))
from chainreaction.offcenter.render_common import assign

def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',default='data/plans/offcenter_plan_balanced.json');p.add_argument('--out',required=True);a=p.parse_args()
    plan=json.loads(Path(a.plan).read_text());old=json.loads((REPO/'data/plans/plan_multiview.json').read_text());pool=json.loads((REPO/'chainreaction/frozen/multiview/cam_pool.json').read_text())['pool']
    original={it['orig']:it for it in old['items']};items=plan['items'];ids=[it['sid'] for it in items]
    assert len(ids)==len(set(ids))==11390
    assert {it['orig'] for it in items if it['split']=='train'}=={sid for sid,it in original.items() if it['split']=='train'}
    assert Counter(it['split'] for it in items)=={'train':11090,'val':300}
    shifts=[];bbox_centers=[];n_candidates=0
    for it in items:
        assert it['sid']==it['orig']+'__x1' and it['split']==original[it['orig']]['split']
        assert .45<=it['target_fill']<=.75 and 2<=it['v2']['props']['n']<=4 and it['v2']['props']['n_outer_min']==2
        assert len(it['cands'])==len(pool[it['mid']]['cands']) and [c['candidate_id'] for c in it['cands']]==it['order']
        ko=json.loads((REPO/it['v2']['props']['keepout']).read_text())
        assert ko['reference_sids']==pool[it['mid']]['refs'] and ko['envelope']==it['framing_envelope']
        for c in it['cands']:
            assert c['envelope_bbox2d_convention']=='normalized_top_left'
            x0,y0,x1,y1=c['envelope_bbox2d'];assert .024999<=min(x0,y0) and max(x1,y1)<=.975001
            assert c['target_fill']==it['target_fill'];n_candidates+=1
        c=it['cands'][0];shifts.append([c['shift_x'],c['shift_y']]);b=c['envelope_bbox2d'];bbox_centers.append([(b[0]+b[2])/2,(b[1]+b[3])/2])
    split=assign(items,dict(a=4,e=4,i=4,j=4,g=2,h=2,b=1))
    shifts=np.asarray(shifts);centers=np.asarray(bbox_centers)
    report={'rows':len(items),'candidate_checks':n_candidates,'frames':sum(it['frames'] for it in items),'by_split':dict(Counter(it['split'] for it in items)),
            'background':dict(Counter(it['v2']['background']['mode'] for it in items)),'reskin_rows':sum(bool(it['v2']['reskin']) for it in items),
            'design_bbox_centers_mean':centers.mean(axis=0).tolist(),'design_bbox_centers_min':centers.min(axis=0).tolist(),'design_bbox_centers_max':centers.max(axis=0).tolist(),
            'positive_shift_fraction':(shifts>0).mean(axis=0).tolist(),'shards':{k:{'rows':len(v),'frames':sum(it['frames'] for it in v)} for k,v in split.items()},
            'all_contract_checks_passed':True,'trajectory_access':'none'}
    out=Path(a.out)
    with out.open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps(report,ensure_ascii=False,indent=2));return 0

if __name__=='__main__':raise SystemExit(main())
