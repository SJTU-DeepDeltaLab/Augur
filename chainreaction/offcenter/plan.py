"""Off-center view plan: one __x1 view for every training configuration of the multiview plan and for 300 validation
configurations. Adds per-mechanism keep-out zones for props, frozen asset choices (rooms, props, reskins), the random
off-center framing and the lens shift. Only static specs are read per configuration; trajectories only for the camera
pool's reference clips.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from chainreaction.offcenter.camera_math import shift_for_envelope

DEFAULT_DATA='data/sideview'

def rng_of(*keys):
    return np.random.default_rng(zlib.crc32(('mv2-1105:'+':'.join(map(str,keys))).encode()))

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_new(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    content=json.dumps(obj,ensure_ascii=False,separators=(',',':'))+'\n'
    if path.exists():
        if path.read_text()==content: return
        raise FileExistsError(f'refusing to overwrite existing file: {path}')
    with path.open('x',encoding='utf8') as f: f.write(content)

def mech_order(pm):
    n=len(pm['cands']); a=list(pm['pass'])
    b=[i for i in range(n) if i not in a and pm['mean_excess'][i]<=.2 and pm['mean_abs'][i]<=.6]
    c=sorted((i for i in range(n) if i not in a and i not in b),key=lambda i:(pm['mean_excess'][i],i))
    return a+b+c

def choose_val(rows,n):
    """Rotating sample by mechanism and sid hash only (no parameters, difficulty or outcome)."""
    groups=defaultdict(list)
    for row in rows: groups[row['mid']].append(row)
    for mid in groups: groups[mid].sort(key=lambda r:(zlib.crc32(('val:'+r['orig']).encode()),r['orig']))
    mids=sorted(groups,key=lambda m:(zlib.crc32(('val-mech:'+m).encode()),m))
    out=[]
    for i in range(max(map(len,groups.values()))):
        for m in mids:
            if i<len(groups[m]) and len(out)<n: out.append(groups[m][i])
    if len(out)!=n: raise ValueError(f'only {len(out)} validation items, {n} required')
    return out

def build_keepout(mid,pm,data,envelope,margin):
    """Union of the conservative swept boxes of every object over the reference clips, plus the design envelope."""
    rectangles=[[envelope['min'][0],envelope['min'][1],envelope['max'][0],envelope['max'][1]]]
    sources=[]
    for sid in pm['refs']:
        path=data/'rollouts'/f'{sid}.npz'
        with np.load(path,allow_pickle=False) as z:
            key='full_positions' if 'full_positions' in z.files else 'positions'
            pos=np.asarray(z[key],float)
            if 'half_local' in z.files:
                radii=np.linalg.norm(np.asarray(z['half_local'],float),axis=1)
            else:
                radii=np.asarray(z['char_size'],float)*np.sqrt(3)/2
            if not np.isfinite(pos).all(): raise ValueError(f'{sid}: non-finite values in the trajectory')
            for j,rad in enumerate(radii):
                lo=pos[:,j,:2].min(axis=0)-rad; hi=pos[:,j,:2].max(axis=0)+rad
                rectangles.append([*lo,*hi])
            sources.append({'sid':sid,'position_key':key,'frames':len(pos),'sha256':digest(path)})
    unique=sorted(set(tuple(round(float(x),7) for x in r) for r in rectangles))
    kept=[]
    for i,r in enumerate(unique):
        if any(i!=j and q[0]<=r[0] and q[1]<=r[1] and q[2]>=r[2] and q[3]>=r[3] for j,q in enumerate(unique)): continue
        kept.append(list(r))
    return {'schema':'chainreaction.offcenter.keepout.v1','mechanism_id':mid,'reference_sids':pm['refs'],
            'reference_outcomes':pm.get('ref_outcomes',[]),'margin_m':margin,'rectangles_xy':kept,
            'envelope':envelope,'sources':sources,'method':'union of mechanism design envelope and per-reference per-body conservative full-trajectory swept AABBs; margin applied at placement'}

def choose_assets(sid,sp,manifest,keepout,margin,seed,force_reskin=None):
    g=rng_of(seed,sid,'appearance')
    def pick(seq):
        if not seq: raise ValueError('empty asset category')
        return seq[int(g.integers(len(seq)))]
    hd=pick(manifest['hdri']); room=bool(g.random()<2/3)
    textures=manifest['textures']; bykind={k:[t for t in textures if t['kind']==k] for k in ('floor','table','wall')}
    bg={'mode':'room' if room else 'wall','hdri':hd['id'],'hdri_rotation_deg':round(float(g.uniform(0,360)),4),
        'floor':pick(bykind['floor'])['id'] if room else None,'table':pick(bykind['table'])['id'],
        'wall':None if room else pick(bykind['wall'])['id']}
    n=int(g.integers(2,5)); props=[]; used=set()
    for _ in range(n):
        candidates=[p for p in manifest['props'] if p['id'] not in used]
        p=pick(candidates); props.append(p['id']); used.add(p['id'])
    reskin={}; random_reskin=bool(g.random()<.5); do_reskin=random_reskin if force_reskin is None else force_reskin
    if do_reskin:
        for ob in sp['objects']:
            material=ob.get('contact_role')
            if material not in ('wood','nylon') or ob.get('body_kind')!='dynamic': continue
            looks=[l for l in manifest['looks'] if l['material']==material and l['applies_to']==ob['shape']]
            if looks:
                look=pick(looks); reskin[ob['logical_id']]={'look':look['id'],'name':look['name']}
    v2seed=int(rng_of(seed,sid,'v2').integers(0,2**31-1))
    return {'seed':v2seed,'background':bg,'props':{'n':n,'n_outer_min':2,'asset_ids':props,'keepout':keepout,'margin_m':margin},'reskin':reskin}

def reskin_selection(items,specs,manifest,seed):
    """Among configurations whose look can change statically, half of the items are chosen by an independent hash; steel and
        glass are not eligible.
    """
    choices={(l['material'],l['applies_to']) for l in manifest['looks']}
    eligible=[it['orig'] for it in items if any(o.get('body_kind')=='dynamic' and (o.get('contact_role'),o.get('shape')) in choices for o in specs[it['orig']]['objects'])]
    eligible.sort(key=lambda s:(zlib.crc32(f'mv2-reskin:{seed}:{s}'.encode()),s))
    return set(eligible[:min(len(eligible),round(len(items)*.5))])

def make_plan(args):
    data=Path(args.data); base=json.loads(Path(args.plan).read_text()); extra=json.loads(Path(args.extra).read_text()) if args.extra else {'items':[]}
    pool=json.loads(Path(args.pool).read_text())['pool']
    unique={it['orig']:{k:it[k] for k in ('orig','mid','frames','split','motion_axis_deg')} for it in base['items']}
    tr=sorted((it for it in unique.values() if it['split']=='train'),key=lambda x:x['orig'])
    if len(tr)!=11090 and not args.allow_subset: raise ValueError(f'train should be 11090, got {len(tr)}')
    va=choose_val([it for it in unique.values() if it['split']=='val'],args.val_count)
    selected=sorted(tr+va,key=lambda x:x['orig'])
    if args.only:
        mids=set(args.only.split(',')); selected=[it for it in selected if it['mid'] in mids]
    manifest=json.loads(Path(args.assets).read_text()) if args.assets else None
    if manifest:
        for k in ('hdri','textures','props','looks'):
            if not isinstance(manifest.get(k),list): raise ValueError(f'manifest lacks {k}')
    used=defaultdict(set); usage_sources=Counter()
    actual={}
    for p in args.used_receipts:
        for line in Path(p).read_text().splitlines():
            r=json.loads(line)
            if r.get('ok') and 'cand' in r: actual[r['sid']]=int(r['cand'])
    for p in args.existing_meta:
        for line in Path(p).read_text().splitlines():
            row=json.loads(line);mv=row.get('mv') or {}
            if mv.get('cand') is not None:actual[row['sid']]=int(mv['cand'])
    for it in base['items']+extra['items']:
        if it['sid'] in actual: c=actual[it['sid']]; usage_sources['actual_receipt']+=1
        else: c=int(it['order'][0]); usage_sources['planned_first_proxy']+=1
        used[it['orig']].add(c)
    specs={it['orig']:json.loads((data/'specs'/f"{it['orig']}.json").read_text()) for it in selected}
    bymid=defaultdict(list)
    for it in selected: bymid[it['mid']].append(it['orig'])
    keepouts={}; envelopes={}; outpath=Path(args.out).resolve(); kroot=Path(args.keepout_dir).resolve()
    for mid,sids in sorted(bymid.items()):
        refs=pool[mid]['refs']; refspecs=[json.loads((data/'specs'/f'{sid}.json').read_text()) for sid in refs]
        envs=[s['framing_envelope'] for s in refspecs+[specs[s] for s in sids]]
        env={'min':np.min([e['min'] for e in envs],axis=0).tolist(),'max':np.max([e['max'] for e in envs],axis=0).tolist()}
        envelopes[mid]=env
        kp=kroot/f'{mid}.json'
        write_new(kp,build_keepout(mid,pool[mid],data,env,args.margin))
        try: keepouts[mid]=str(kp.relative_to(REPO))
        except ValueError: keepouts[mid]=str(kp)
    reskin_ids=reskin_selection(selected,specs,manifest,args.seed) if manifest else set()
    items=[]
    for it0 in selected:
        it=dict(it0); sid=it['orig']; it['sid']=sid+'__x1'; mid=it['mid']
        it['framing_envelope']=envelopes[mid]
        baseorder=mech_order(pool[mid]); it['mechanism_order']=baseorder; it['order']=[c for c in baseorder if c not in used[sid]]+[c for c in baseorder if c in used[sid]]
        it['previous_candidates']=sorted(used[sid]); it['seed']=int(rng_of(args.seed,sid).integers(0,2**31-1))
        fill=round(float(rng_of(args.seed,sid,'fill').uniform(.45,.75)),6)
        it['target_fill']=fill; it['cands']=[]
        for ci in it['order']:
            c={**pool[mid]['cands'][ci],'target_fill':fill,'candidate_id':ci}
            c.update(shift_for_envelope(envelopes[mid],c,rng_of(args.seed,sid,'shift',ci)))
            it['cands'].append(c)
        it['v2']=choose_assets(sid,specs[sid],manifest,keepouts[mid],args.margin,args.seed,sid in reskin_ids) if manifest else None
        items.append(it)
    summary={'version':'offcenter-2026-11-05','items':len(items),'by_split':dict(Counter(it['split'] for it in items)),
             'mechanisms':len(bymid),'frames_total':sum(it['frames'] for it in items),'seed':args.seed,
             'candidate_usage_sources':dict(usage_sources),'assets_resolved':manifest is not None,
             'backgrounds':dict(Counter(it['v2']['background']['mode'] for it in items if it['v2'])),
             'reskin_rows':sum(bool(it['v2'] and it['v2']['reskin']) for it in items),
             'provenance':{str(p):digest(p) for p in [args.plan,args.extra,args.pool,args.assets] if p},
             'no_per_item_rollouts_read':True,'reference_rollouts_read':sum(len(pool[m]['refs']) for m in bymid),
             'val_selection':'mechanism round robin, sid hash; independent of outcomes','test_new_rows':0}
    plan={'summary':summary,'items':items,'keepout_files':keepouts}
    write_new(outpath,plan)
    return plan

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default=DEFAULT_DATA); p.add_argument('--plan',default='data/plans/plan_multiview.json')
    p.add_argument('--extra',default='data/plans/plan_multiview_extra.json'); p.add_argument('--pool',default='chainreaction/frozen/multiview/cam_pool.json')
    p.add_argument('--assets',default='data/offcenter_assets/manifest.json',help='empty string: frozen geometry preview only (cannot be rendered)')
    p.add_argument('--keepout-dir',default='data/offcenter_keepout'); p.add_argument('--out',default='data/plans/offcenter_plan_balanced.json')
    p.add_argument('--geometry-plan',default='',help='re-use the frozen geometry pre-plan and only add the asset choices')
    p.add_argument('--seed',type=int,default=20261105); p.add_argument('--val-count',type=int,default=300)
    p.add_argument('--margin',type=float,default=.015); p.add_argument('--used-receipts',action='append',default=[])
    p.add_argument('--existing-meta',action='append',default=[],help='existing multiview metadata; mv.cand adds the candidates already used')
    p.add_argument('--only',default=''); p.add_argument('--allow-subset',action='store_true')
    a=p.parse_args()
    if a.margin<0: p.error('--margin must be non-negative')
    if a.geometry_plan and (a.only or a.used_receipts or a.existing_meta or a.val_count!=300):
        p.error('--geometry-plan cannot change the subset / number of validation items / source of existing candidates; regenerate the geometry plan')
    if a.geometry_plan:
        result=json.loads(Path(a.geometry_plan).read_text())
        if result['summary']['seed']!=a.seed: p.error('seed of the geometry pre-plan does not match')
        manifest=json.loads(Path(a.assets).read_text());data=Path(a.data)
        specs={it['orig']:json.loads((data/'specs'/(it['orig']+'.json')).read_text()) for it in result['items']}
        reskin_ids=reskin_selection(result['items'],specs,manifest,a.seed)
        for it in result['items']:
            for c in it['cands']:
                if 'envelope_bbox2d_convention' not in c:
                    b=c['envelope_bbox2d']; c['envelope_bbox2d']=[b[0],1-b[3],b[2],1-b[1]]
                    c['envelope_bbox2d_convention']='normalized_top_left'
            sp=json.loads((data/'specs'/(it['orig']+'.json')).read_text())
            it['v2']=choose_assets(it['orig'],sp,manifest,result['keepout_files'][it['mid']],a.margin,a.seed,it['orig'] in reskin_ids)
        result['summary'].update(assets_resolved=True,backgrounds=dict(Counter(it['v2']['background']['mode'] for it in result['items'])),reskin_rows=sum(bool(it['v2']['reskin']) for it in result['items']))
        result['summary']['provenance'][a.assets]=digest(a.assets)
        result['summary']['provenance'][a.geometry_plan]=digest(a.geometry_plan)
        write_new(a.out,result)
    else:
        result=make_plan(a)
    print(json.dumps(result['summary'],ensure_ascii=False,indent=2))
    return 0

if __name__=='__main__': raise SystemExit(main())
