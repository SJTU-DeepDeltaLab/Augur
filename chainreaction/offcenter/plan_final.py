"""Freeze the final off-center framing policy (policy B) with its complete lazy fallback into the production plan; the
input plan is not modified and no trajectories are read.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,sys
from collections import Counter
from pathlib import Path
REPO=Path(__file__).resolve().parents[2];sys.path.insert(0,str(REPO))
from chainreaction.offcenter.plan import rng_of
from chainreaction.offcenter.estimate_policy import fills
POLICY_ID='f55_75_cap88_random10_16_dual'
POLICY={'id':POLICY_ID,'initial_fill_range':[.55,.75],'fill_cap':.88,'minimum_object_px':18.9,'minimum_offset':.10,'bbox_offset_safety_minimum':.1005,'initial_amplitude_range':[.1005,.16],'amplitude_fallback':[.1005,.08,.04,0.], 'require_both_centers':True,'fallback_order':'direction-amplitude-fill-camera','randomness':'all sequences explicit in each camera.frozen_fallback; no runtime RNG'}

def revise(it,result,data):
    base=.55+(it['target_fill']-.45)/.30*.20;levels=fills(base,.88);it['framing_policy']=POLICY;it['target_fill']=levels[0]
    it['initial_spec_sha256']=hashlib.sha256((data/'specs'/(it['orig']+'.json')).read_bytes()).hexdigest()
    for c in it['cands']:
        ci=c['candidate_id'];order=rng_of(20261105,it['orig'],'MSG08-offset',ci).permutation(8).tolist();amp=float(rng_of(20261105,it['orig'],'MSG08-amplitude',ci).uniform(.1005,.16))
        c['target_fill']=levels[0];c['frozen_fallback']={'fill_levels':levels,'amplitudes':[amp,.1005,.08,.04,0.],'direction_order':order}
    it['projection_first']=result
    if not result['ok']:it['pre_rejected']={'stage':'mechanism_static_geometry','reason':result['reason'],'do_not_render':True}
    return it

def publish(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:
        chunks=[]
        for token in json.JSONEncoder(ensure_ascii=False,separators=(',',':')).iterencode(obj):
            chunks.append(token)
            if len(chunks)>=8192:f.write(''.join(chunks));chunks=[]
        if chunks:f.write(''.join(chunks))
    return {'path':str(path),'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'md5':hashlib.md5(path.read_bytes()).hexdigest()}

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',default='data/plans/offcenter_plan_balanced.json');p.add_argument('--audit',default='data/offcenter_planning/per_row_candidates.jsonl');p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--sample-plan',required=True);p.add_argument('--reserve-plan',required=True);p.add_argument('--freeze-record',required=True);a=p.parse_args()
    source=Path(a.source);plan=json.loads(source.read_text());results={r['sid']:r['policies'][POLICY_ID] for r in map(json.loads,Path(a.audit).read_text().splitlines())};data=Path(a.data)
    items=[revise(it,results[it['sid']],data) for it in plan['items']];disabled=[{k:it[k] for k in ('sid','orig','mid','split','frames','pre_rejected')} for it in items if it.get('pre_rejected')]
    s={**plan['summary'],'version':'offcenter-final-B-20261105','canonical_plan':str(a.out),'confirmed_policy':POLICY_ID,'target_fill_range':[.55,.88], 'framing_policy':POLICY,'fallback_order':'direction-amplitude-fill-camera','requires_hdri_calibration':True,'minimum_object_px':18.9,'minimum_offset_both_centers':.10,
       'active_items':len(items)-len(disabled),'pre_rejected_items':len(disabled),'active_by_split':dict(Counter(it['split'] for it in items if not it.get('pre_rejected'))),'active_frames_total':sum(it['frames'] for it in items if not it.get('pre_rejected')),'source_plan_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'projection_audit_sha256':hashlib.sha256(Path(a.audit).read_bytes()).hexdigest()}
    final={**plan,'summary':s,'items':items,'pre_rejected':disabled};files=[]
    ids={it['sid'] for it in json.loads((REPO/'chainreaction/frozen/offcenter/plan_final_sample14.json').read_text())['items']};sample=[it for it in items if it['sid'] in ids];assert len(sample)==14 and not any(it.get('pre_rejected') for it in sample)
    files.append(publish(a.sample_plan,{**final,'summary':{**s,'items':14,'active_items':14,'pre_rejected_items':0,'by_split':dict(Counter(it['split'] for it in sample)),'frames_total':sum(it['frames'] for it in sample)},'items':sample,'pre_rejected':[]}))
    reserve=json.loads((REPO/'chainreaction/frozen/offcenter/val_reserve_proposal.json').read_text());ri=revise(reserve['reserve_item'],reserve['audit']['policies'][POLICY_ID],data)
    files.append(publish(a.reserve_plan,{**final,'summary':{**s,'items':1,'active_items':1,'pre_rejected_items':0,'by_split':{'val':1},'frames_total':ri['frames'],'supplementary_val_only':True,'replaces':reserve['replaces'],'selection':reserve['reserve_order']},'items':[ri],'pre_rejected':[]}))
    files.insert(0,publish(a.out,final))
    record={'policy':POLICY,'canonical_plan':str(a.out),'files':files,'pre_rejected':disabled,'original_val_sids':reserve['original_val_sids'],'reserve_sid':ri['sid'],'reserve_replaces':reserve['replaces'],'scope':'14 local and 3 cloud smoke authorized; no full cloud batch dispatched or assets uploaded by this code'}
    publish(a.freeze_record,record);print(json.dumps({'files':files,'pre_rejected':len(disabled),'reserve_sid':ri['sid']},indent=2))
if __name__=='__main__':main()
