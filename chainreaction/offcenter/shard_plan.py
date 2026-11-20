"""Freeze a 3-item smoke subset of one shard (no trajectories or outcomes are read)."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
REPO=Path(__file__).resolve().parents[2];sys.path.insert(0,str(REPO))
from chainreaction.offcenter.render_common import assign, DEFAULT_WEIGHTS

def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',default='data/plans/offcenter_plan_final.json');p.add_argument('--shard',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    plan=json.loads(Path(a.plan).read_text());weights={k:float(v) for k,v in (s.split(':') for s in DEFAULT_WEIGHTS.split(','))}
    mine=[it for it in assign(plan['items'],weights)[a.shard] if not it.get('pre_rejected')];mine=sorted(mine,key=lambda it:(it['frames'],hashlib.sha256(it['sid'].encode()).hexdigest()))
    chosen=[]
    for mode,need_skin in (('room',True),('wall',False),('room',False)):
        eligible=[it for it in mine if it['v2']['background']['mode']==mode and (not need_skin or it['v2']['reskin']) and it['mid'] not in {x['mid'] for x in chosen}]
        if not eligible:raise ValueError('the shard has fewer than three distinct mechanisms with room/wall samples')
        chosen.append(eligible[0])
    summary={**plan['summary'],'items':len(chosen),'by_split':{k:sum(it['split']==k for it in chosen) for k in ('train','val')},'frames_total':sum(it['frames'] for it in chosen),
             'active_items':len(chosen),'pre_rejected_items':0,'active_frames_total':sum(it['frames'] for it in chosen),'smoke_from_shard':a.shard,'selection':'shortest clips, distinct mechanisms, room+reskin / wall / room; static plan only'}
    with Path(a.out).open('x') as f:json.dump({'summary':summary,'items':chosen},f,ensure_ascii=False,separators=(',',':'))
    print(json.dumps({'shard':a.shard,'items':[{'sid':it['sid'],'frames':it['frames'],'background':it['v2']['background']['mode'],'reskin':bool(it['v2']['reskin'])} for it in chosen]},ensure_ascii=False,indent=2));return 0

if __name__=='__main__':raise SystemExit(main())
