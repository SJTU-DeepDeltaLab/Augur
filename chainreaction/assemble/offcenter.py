"""Assembly of the off-center views: side-view source root (--orig) + render outputs + the off-center plan, optionally on
top of an existing multiview root (--base).

--delta-out writes only the new rows (the full data root is the multiview root merged with this delta by
`python -m chainreaction.assemble merge`); --out writes the rows of --base byte-for-byte plus the new rows. Existing
outputs are never overwritten. Every view is checked (640x360, frame counts from ffprobe, 2-4 props with >= 2 near the
border, depth and prop mask, every prop visible in the first frame, left/right and near/far of the prompt consistent
with the projection).

    python -m chainreaction.assemble offcenter --orig data/sideview --plan data/plans/offcenter_plan_final.json \\
        --render-roots <render outputs> --assets data/offcenter_assets/manifest.json --delta-out <offcenter delta root> \\
        --link hard --allow-missing
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
import numpy as np

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from chainreaction.prompts import offcenter as P
from chainreaction.prompts.short_prompt_offcenter import cuts_from_rows, rich_prompt, components, leak_test

SUFFIX={'mp4':'.mp4','first_frame':'__f0.png','render_meta':'__render.json','scene_spec':'__spec.json',
        'depth0':'__depth0.npy','depth0_ray':'__depth0_ray.npy','props0':'__props0.npy'}

def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_rows(root):
    return {r['sid']:r for r in (json.loads(l) for l in (Path(root)/'metadata.jsonl').read_text().splitlines())}

def load_plan_bundle(paths):
    items=[];sources=[];seen=set()
    for path in map(Path,paths):
        raw=path.read_bytes();part=json.loads(raw)
        for row in part['items']:
            if row['sid'] in seen:raise ValueError('duplicate sids in the plan: '+row['sid'])
            seen.add(row['sid']);items.append(row)
        sources.append({'path':str(path),'sha256':hashlib.sha256(raw).hexdigest(),'items':len(part['items'])})
    return {'items':items,'sources':sources}

def find_render(roots,it):
    for root in roots:
        root=Path(root)
        for parent in (root/'videos'/it['mid'],root/it['mid'],root/it['sid'],root):
            files={k:parent/(it['sid']+suffix) for k,suffix in SUFFIX.items()}
            if all(p.is_file() for p in files.values()):return files
    return None

def std_files(sid):
    return {'mp4':f'videos/{sid}.mp4','first_frame':f'first_frames/{sid}.png','render_meta':f'render_meta/{sid}.json',
            'scene_spec':f'specs/{sid}.json','rollout_npz':f'rollouts/{sid}.npz','depth0':f'depth/{sid}__depth0.npy',
            'depth0_ray':f'depth/{sid}__depth0_ray.npy','props0':f'depth/{sid}__props0.npy'}

def probe_mp4(path):
    result=subprocess.run(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height','-of','json',str(path)],capture_output=True,text=True,check=True)
    r=json.loads(result.stdout)['streams'][0]
    return int(r['nb_read_frames']),int(r['width']),int(r['height'])

def build_row(it,original,source,files,manifest,probe=True):
    sp=json.loads(files['scene_spec'].read_text());rj=json.loads(files['render_meta'].read_text())
    if sp['scene_id']!=it['sid'] or rj['scene_id']!=it['sid']:raise ValueError('scene_id does not match')
    cam=rj['camera'];intr=cam['intrinsics'];wh=list(intr['resolution_px'])
    if wh!=[640,360] or list(rj['resolution'])!=wh:raise ValueError('resolution must be 640x360')
    if int(rj['frames'])!=int(it['frames']):raise ValueError('frame count does not match')
    if probe and probe_mp4(files['mp4'])!=(int(it['frames']),*wh):raise ValueError('measured video frame count / resolution does not match')
    v2=copy.deepcopy(rj['v2']);v2['seed']=sp['v2']['seed'];v2['reskin']=copy.deepcopy(sp['v2']['reskin'])
    props=v2['props']
    if not 2<=len(props)<=4 or sum(bool(p['outer']) for p in props)<2:raise ValueError('invalid number of props / outer props')
    for prop in props:
        if prop['asset_id'] not in {p['id'] for p in manifest['props']}:raise ValueError('unknown prop id')
    depth=np.load(files['depth0'],allow_pickle=False);mask=np.load(files['props0'],allow_pickle=False)
    if depth.shape!=(wh[1],wh[0]) or mask.shape!=depth.shape or not np.isfinite(depth).all() or (depth<0).any() or np.any((depth<=0)&(mask>0)):raise ValueError('wrong depth or mask size / values (background 0 allowed, props need positive depth)')
    if mask.dtype.kind not in 'ui' or int(mask.min())<0 or int(mask.max())>len(props):raise ValueError('wrong prop mask labels')
    if any(not np.any(mask==i) for i in range(1,len(props)+1)):raise ValueError('a prop is completely invisible in the first frame')
    hd={h['id']:h for h in manifest['hdri']}
    bg={**copy.deepcopy(sp['v2']['background']),**copy.deepcopy(v2.get('background') or {})};bg['category']=hd[bg['hdri']]['category'];v2['background']=bg
    rollout=Path(source)/original['files']['rollout_npz']
    f,view=P.prompt_fields_for_view(original,cam['extrinsics_world_to_camera'],intr,root=source,
                                  spec_path=files['scene_spec'],npz_path=rollout,motion_axis_deg=it['motion_axis_deg'],
                                  elevation_deg=sp['camera']['elevation_deg'],lens_mm=sp['camera']['lens_mm'],return_view=True)
    claims=P.check_claims(view.claims,cam['extrinsics_world_to_camera'],intr['K'])
    bad=[c for c in claims if not c['ok'] or c.get('ok_center') is False]
    bad=[c for c in bad if abs(c['margin'])>1e-5]
    if bad:raise ValueError('left/right or near/far projection check failed: '+str([(c['word'],c['tag']) for c in bad[:3]]))
    row=copy.deepcopy(original);row.update(f);row['sid']=it['sid'];row['camera']=cam;row['v2']=v2
    row['video']=dict(original['video'],frames=it['frames'],resolution=wh)
    row.pop('obs',None);row.pop('source',None);row['files']=std_files(it['sid'])
    row['mv']={'orig':it['orig'],'k':1,'version':'v2','camera_param':sp['camera'],'split':it['split']}
    row['visual_layer'].update(hdri=bg['hdri'],hdri_rotation_deg=bg['hdri_rotation_deg'],table={'pbr_set':bg['table']},wall={'pbr_set':bg['wall']})
    for ob in row.get('objects',[]):
        oid=ob.get('logical_id',ob.get('id',ob.get('name')))
        if oid in v2['reskin']:ob['v2_appearance_name']=v2['reskin'][oid]['name'];ob['v2_look']=v2['reskin'][oid]['look']
    row['v2']['depth']=dict(v2.get('depth') or {},file=row['files']['depth0'],raw_pass_file=row['files']['depth0'],ray_file=row['files']['depth0_ray'],props_mask_file=row['files']['props0'],units='m',semantics='camera_forward_z',ray_semantics='derived_euclidean_camera_distance')
    prompt=rich_prompt(row,cuts_from_rows([]))
    return row,{'claims':len(claims),'bad_claims':len(bad),'prompt_words':len(prompt.split()),'prop_pixels':int((mask>0).sum()),'props_mask_missing_ids':[i for i in range(1,len(props)+1) if not np.any(mask==i)]}

def place_new(src,dst,mode):
    src,dst=Path(src).resolve(),Path(dst);dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists() or dst.is_symlink():raise FileExistsError(f'refusing to overwrite {dst}')
    if mode=='symlink':dst.symlink_to(src)
    elif mode=='hard':
        try:os.link(src,dst)
        except OSError:
            with src.open('rb') as a,dst.open('xb') as b:shutil.copyfileobj(a,b)
    else:
        with src.open('rb') as a,dst.open('xb') as b:shutil.copyfileobj(a,b)

def json_new(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:json.dump(value,f,ensure_ascii=False,indent=1)

def write_root(root,newrows,pairs,split,mentions,mode,base=None):
    root=Path(root);root.mkdir(parents=True,exist_ok=False)
    if base:
        for row in load_rows(base).values():
            for rel in row['files'].values():
                src=Path(base)/rel
                if not src.is_file():raise FileNotFoundError(f'old root lacks file {src}')
                place_new(src,root/rel,mode)
        for src in sorted((Path(base)/'splits').glob('*')):
            if src.is_file() and src.name!='split_v3_id.json':place_new(src,root/'splits'/src.name,mode)
    for row in newrows:
        for key,src in pairs[row['sid']].items():place_new(src,root/row['files'][key],mode)
    raw=(Path(base)/'metadata.jsonl').read_bytes() if base else b''
    if raw and not raw.endswith(b'\n'):raise ValueError('old metadata does not end with a newline; refusing to modify old bytes')
    with (root/'metadata.jsonl').open('xb') as f:
        f.write(raw)
        for row in newrows:f.write((json.dumps(row,ensure_ascii=False)+'\n').encode())
    json_new(root/'splits'/'split_v3_id.json',split)
    oldmention=(Path(base)/'mention_order.jsonl').read_bytes() if base and (Path(base)/'mention_order.jsonl').is_file() else b''
    with (root/'mention_order.jsonl').open('xb') as f:
        f.write(oldmention)
        for row in newrows:f.write((json.dumps(mentions[row['sid']],ensure_ascii=False)+'\n').encode())
    if not (root/'splits'/'val_side.txt').exists():
        with (root/'splits'/'val_side.txt').open('x') as f:f.write(''.join(s+'\n' for s in split['sids'].get('val',[])))
    for splitname in ('train','val'):
        with (root/'splits'/f'{splitname}_v2.txt').open('x') as f:
            f.write(''.join(row['sid']+'\n' for row in newrows if row['mv']['split']==splitname))
    if base and (root/'metadata.jsonl').read_bytes()[:len(raw)]!=raw:raise AssertionError('old metadata bytes changed')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',help='existing multiview data root; without it only the delta is written')
    p.add_argument('--orig',required=True);p.add_argument('--plan',required=True);p.add_argument('--render-roots',nargs='+',required=True)
    p.add_argument('--extra-plans',nargs='*',default=[],help='separately frozen top-up plans (the production plan is not modified)')
    p.add_argument('--assets',default='data/offcenter_assets/manifest.json');p.add_argument('--out');p.add_argument('--delta-out',required=True)
    p.add_argument('--link',choices=('symlink','hard','copy'),default='symlink');p.add_argument('--allow-missing',action='store_true');p.add_argument('--no-probe',action='store_true')
    p.add_argument('--mention-order',default='chainreaction/frozen/sideview/mention_order.jsonl');a=p.parse_args()
    if bool(a.base)!=bool(a.out):p.error('--base and --out must be given together')
    original=load_rows(a.orig);plan=load_plan_bundle([a.plan,*a.extra_plans]);manifest=json.loads(Path(a.assets).read_text())
    source_split=json.loads((Path(a.orig)/'splits'/'split_v3_id.json').read_text())
    split_of={sid:k for k,sids in source_split['sids'].items() for sid in sids}
    if any(split_of.get(it['orig'])!=it['split'] for it in plan['items']):raise ValueError('off-center plan split differs from the configuration\'s train/val/test split')
    rows=[];pairs={};checks=[];missing=[];pre_rejected=[];mentions={};origin_mentions={}
    if Path(a.mention_order).is_file():
        for line in Path(a.mention_order).read_text().splitlines():
            m=json.loads(line);origin_mentions[m['sid']]=m
    for it in plan['items']:
        if it['split'] not in ('train','val') or it['sid']!=it['orig']+'__x1':raise ValueError('invalid off-center plan sid or split')
        if it.get('pre_rejected',{}).get('do_not_render'):
            pre_rejected.append({'sid':it['sid'],**it['pre_rejected']});continue
        files=find_render(a.render_roots,it)
        if files is None:missing.append({'sid':it['sid'],'reason':'incomplete render outputs (seven files expected)'});continue
        try:row,check=build_row(it,original[it['orig']],a.orig,files,manifest,not a.no_probe)
        except Exception as exc:missing.append({'sid':it['sid'],'reason':f'{type(exc).__name__}: {exc}'});continue
        rows.append(row);checks.append(dict(sid=it['sid'],**check));pairs[it['sid']]={**files,'rollout_npz':Path(a.orig)/original[it['orig']]['files']['rollout_npz']}
        mention=copy.deepcopy(origin_mentions.get(it['orig'],{'order':row['released_objects']+row['resting_objects']}));mention['sid']=it['sid'];mentions[it['sid']]=mention
    if missing and not a.allow_missing:raise ValueError(f'{len(missing)} items missing / failed checks, first {missing[:3]}; use --allow-missing for an explicitly partial assembly')
    rows.sort(key=lambda r:r['sid']);byid={it['sid']:it for it in plan['items']}
    delta={'version':'split_v3_id_offcenter_delta','mode':'offcenter_delta','n_rows':len(rows),'sids':{k:[r['sid'] for r in rows if byid[r['sid']]['split']==k] for k in ('train','val','test')},'tags':{}}
    delta['counts']={k:len(v) for k,v in delta['sids'].items()}
    report={'planned':len(plan['items']),'plan_sources':plan['sources'],'assembled':len(rows),'by_split':delta['counts'],'missing':missing,'pre_rejected':pre_rejected,'checks':checks,'legacy_metadata_prefix_identical':None,'test_split_identical':None}
    write_root(a.delta_out,rows,pairs,delta,mentions,a.link)
    if a.base:
        base=Path(a.base);oldsplit=json.loads((base/'splits'/'split_v3_id.json').read_text());combined=copy.deepcopy(oldsplit)
        existing=load_rows(base)
        if set(existing)&{r['sid'] for r in rows}:raise ValueError('new sid already in the old root')
        for split in ('train','val'):combined['sids'][split]=oldsplit['sids'][split]+delta['sids'][split]
        combined['counts']={k:len(v) for k,v in combined['sids'].items()};combined['n_rows']=sum(combined['counts'].values());combined['version']=oldsplit.get('version','split')+'_mv2'
        tag_of={sid:[tag for tag,sids in oldsplit.get('tags',{}).items() if sid in sids] for sid in {r['mv']['orig'] for r in rows}}
        for row in rows:
            for tag in tag_of[row['mv']['orig']]:combined['tags'][tag].append(row['sid'])
        combined['tag_counts']={k:{tag:len(set(sids)&set(combined['sids'][k])) for tag,sids in combined.get('tags',{}).items()} for k in combined['sids']}
        assert combined['sids']['test']==oldsplit['sids']['test']
        write_root(a.out,rows,pairs,combined,mentions,a.link,base)
        report['legacy_metadata_prefix_identical']=True;report['test_split_identical']=True
        report['base_metadata_sha256']=sha256(base/'metadata.jsonl');report['combined_metadata_sha256']=sha256(Path(a.out)/'metadata.jsonl')
    report['delta_metadata_sha256']=sha256(Path(a.delta_out)/'metadata.jsonl')
    json_new(Path(a.delta_out)/'assemble_report.json',report)
    if a.out:json_new(Path(a.out)/'assemble_report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('checks','missing')},ensure_ascii=False,indent=2));return 0

if __name__=='__main__':raise SystemExit(main())
