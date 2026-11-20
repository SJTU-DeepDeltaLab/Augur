"""Render driver of the off-center views (the driver that produced the delivered off-center clips).

For each plan item (one __x1 view of a training or validation scene): candidates are tried in the frozen camera order;
each candidate gets the Blender visibility check (same limits as the multiview views: 0.2 / 0.6) plus a static-prop
occlusion check, is rendered at 640x360 with Cycles 128 spp, encoded with Blender's FFmpeg, and must pass the frozen
colour gate (first-frame PNG vs decoded video, chainreaction/frozen/offcenter/color_policy.json). First-frame depth,
ray depth and the static-prop mask are exported with every accepted view. An optional batch visibility accelerator
(--visibility-cache on) only decides the order in which candidates are confirmed; acceptance always comes from the
full single-candidate Blender check.

    python -m chainreaction.render offcenter --plan data/plans/offcenter_plan_final.json --shard 0 --weights 0:1 \\
        --data data/sideview --existing-meta <multiview root>/metadata.jsonl --blender <blender> \\
        --legacy-assets assets --assets data/offcenter_assets \\
        --color-policy-file chainreaction/frozen/offcenter/color_policy.json \\
        --per-gpu 4 --max-tries 200 --visibility-cache on --first-candidate-direct on --color-preflight on
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import uuid
from collections import Counter
from pathlib import Path

REPO=Path(os.environ.get('CHAINREACTION_ROOT',Path(__file__).resolve().parents[2])).resolve();sys.path.insert(0,str(REPO))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from chainreaction.offcenter.color_policy import load_policy
DEFAULT_WEIGHTS='0:1'
ARTIFACT_SUFFIXES=('.mp4','__render.json','__f0.png','__spec.json','__depth0.npy','__depth0_ray.npy','__props0.npy')

class AttemptBudget:
    """The limit counts only candidates that are actually confirmed; one extra pure-computation candidate distinguishes the
        limit from natural exhaustion.
    """
    def __init__(self, source, limit):
        if not isinstance(limit,int) or isinstance(limit,bool) or limit<0:
            raise ValueError('max-tries must be a non-negative integer')
        self.source=iter(source);self.limit=limit;self.used=0;self.limit_reached=False;self.exhausted=False
    def __iter__(self):return self
    def __next__(self):
        if self.exhausted or self.limit_reached:raise StopIteration
        if self.limit and self.used>=self.limit:
            try:next(self.source)
            except StopIteration:self.exhausted=True
            else:self.limit_reached=True
            raise StopIteration
        try:value=next(self.source)
        except StopIteration:
            self.exhausted=True;raise
        self.used+=1;return value

def attempts_distribution(values):
    values=sorted(values)
    def quantile(p):
        if not values:return None
        x=(len(values)-1)*p;i=int(x);j=min(i+1,len(values)-1)
        return values[i]+(values[j]-values[i])*(x-i)
    return {'n':len(values),'sum':sum(values),'min':min(values) if values else None,
            'mean':sum(values)/len(values) if values else None,'p50':quantile(.5),'p90':quantile(.9),
            'p95':quantile(.95),'max':max(values) if values else None,
            'histogram':dict(sorted(Counter(values).items()))}

def cleanup_point_cache(owned_runroot, clip_work):
    """Remove the per-point data of this job's own run directory only; summaries, decisions and logs are kept."""
    owner=Path(owned_runroot).resolve();clip=Path(clip_work)
    if clip.is_symlink() or clip.resolve().parent!=owner:
        raise ValueError('per-point cleanup directory is not inside this run\'s own run root')
    root=clip/'_visibility_batch'/'cache'/'groups'
    result={'scope':'this_job_point_arrays_and_index_only','removed_files':0,'removed_bytes':0,'point_cache_bytes_before':0,'remaining_point_bytes':0}
    if not root.exists():return result
    if root.is_symlink() or not root.resolve().is_relative_to(clip.resolve()):raise ValueError('per-point cleanup refuses symbolic links')
    files=[]
    for path in root.rglob('*'):
        if path.is_symlink():raise ValueError('per-point cleanup found a symbolic link; refusing to leave the directory')
        if path.is_file():
            if not path.name.endswith(('__visibility_cache.npz','__visibility_cache.json')):raise ValueError('unknown file in the per-point directory; refusing to delete')
            files.append(path);result['point_cache_bytes_before']+=path.stat().st_size
    for path in files:
        n=path.stat().st_size;path.unlink();result['removed_files']+=1;result['removed_bytes']+=n
    for path in sorted((p for p in root.rglob('*') if p.is_dir()),key=lambda p:len(p.parts),reverse=True):path.rmdir()
    root.rmdir()
    result['retained_summary_directory']=str(clip/'_visibility_batch')
    with (clip/'_visibility_batch'/'point_cache_cleanup.json').open('x') as stream:json.dump(result,stream,ensure_ascii=False,indent=2)
    return result

def log(msg): print(f'[v2 {time.strftime("%H:%M:%S")}] {msg}',flush=True)

def file_md5(path):
    h=hashlib.md5()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<22),b''): h.update(block)
    return h.hexdigest()

def check_archive(path,size,md5):
    return path.is_file() and path.stat().st_size==int(size) and file_md5(path)==md5

def extract_new(archive,dest):
    """Extract into a new directory only; reject absolute paths, '..', links, devices and oversized content."""
    dest=Path(dest); dest.mkdir(parents=True,exist_ok=False)
    with tarfile.open(archive,'r:*') as tf:
        members=tf.getmembers(); total=0
        for m in members:
            parts=Path(m.name).parts
            if Path(m.name).is_absolute() or '..' in parts or not(m.isfile() or m.isdir()):
                raise ValueError(f'unsafe archive member: {m.name}')
            total+=m.size
        if total>16*1024**3: raise ValueError('archive expands to more than 16 GiB')
        for m in members:
            path=dest/m.name
            if m.isdir(): path.mkdir(parents=True,exist_ok=True); continue
            path.parent.mkdir(parents=True,exist_ok=True)
            with tf.extractfile(m) as source,path.open('xb') as output: shutil.copyfileobj(source,output)
            path.chmod(m.mode & 0o777)
    return dest

def ensure_source(data,items):
    """The original configurations (specs + rollouts of the side-view scenes) must be present in the data root."""
    def complete_source(root):
        return all((root/'specs'/(sid+'.json')).is_file() and (root/'rollouts'/(sid+'.npz')).is_file() for sid in {it['orig'] for it in items})
    data=Path(data)
    if complete_source(data):return data
    raise FileNotFoundError('original specs / rollouts missing in the data root')

def legacy_requirements(spec):
    """List only the asset files that the original spec actually references (no complete legacy asset library required)."""
    required={'hdri':set(),'textures':set(),'cmp_meshes':set()}
    h=spec.get('background',{}).get('hdri')
    if h:required['hdri'].add(h+'.hdr')
    def visit(value):
        if isinstance(value,dict):
            if value.get('pbr_set'):
                for suffix in ('diff','rough','nor_gl'):required['textures'].add(f"{value['pbr_set']}_{suffix}_2k.jpg")
            if value.get('mesh_file'):required['cmp_meshes'].add(Path(value['mesh_file']).name)
            for v in value.values():visit(v)
        elif isinstance(value,list):
            for v in value:visit(v)
    visit(spec)
    return {k:sorted(v) for k,v in required.items()}

def assign(items,weights):
    load={k:0. for k in weights}; out={k:[] for k in weights}
    for it in sorted(items,key=lambda x:(-int(x['frames']),x['sid'])):
        k=min(weights,key=lambda k:(load[k]/weights[k],k)); out[k].append(it); load[k]+=int(it['frames'])
    return out

def make_spec(sp,it,c):
    sp=copy.deepcopy(sp); sp['scene_id']=it['sid']; sp['framing_envelope']=copy.deepcopy(it['framing_envelope'])
    camera=sp.setdefault('camera',{})
    camera.update({k:c[k] for k in ('azimuth_deg','elevation_deg','lens_mm','target_fill','shift_x','shift_y')})
    camera['azimuth_mode']='fixed'; camera.pop('azimuth_offset_deg',None)
    camera['note']=f"off-center: mechanism design envelope + frozen random draws; original configuration {it['orig']}, candidate {c.get('candidate_id')}"
    bg=sp.setdefault('background',{}); bg['wall_follow_camera_az_deg']=c['azimuth_deg']
    sp['v2']=copy.deepcopy(it['v2'])
    if sp['v2']['background']['mode']=='wall':
        sp['v2']['background']['hdri_rotation_deg']=round((float(it['v2']['background']['hdri_rotation_deg'])-float(c['azimuth_deg'])-90.)%360.,6)
    if 'props_n' in c:
        sp['v2']['props']['n']=int(c['props_n']);sp['v2']['props']['asset_ids']=sp['v2']['props']['asset_ids'][:int(c['props_n'])]
    return sp

def copy_new(src,dst):
    dst=Path(dst); dst.parent.mkdir(parents=True,exist_ok=True)
    with Path(src).open('rb') as a,dst.open('xb') as b: shutil.copyfileobj(a,b)

def complete(root,it):
    return all((Path(root)/it['mid']/(it['sid']+s)).is_file() for s in ARTIFACT_SUFFIXES)

def main():
    main_start=time.time()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',required=True); p.add_argument('--shard',required=True); p.add_argument('--weights',default=DEFAULT_WEIGHTS)
    p.add_argument('--color-policy-file',required=True,help='frozen colour threshold file (computed from at least 30 existing new-view clips)')
    p.add_argument('--color-policy-sha256',help='expected SHA256 of the policy file (all shards must use the same one)')
    p.add_argument('--existing-meta',action='append',default=[],help='existing multiview metadata: candidates already used by a scene\'s earlier views (mv.cand) are moved to the back; trajectories are not read')
    p.add_argument('--data',required=True); p.add_argument('--out',default='outputs/offcenter')
    p.add_argument('--work',default='outputs/_work/offcenter'); p.add_argument('--blender',default=os.environ.get('CHAINREACTION_BLENDER','blender'))
    p.add_argument('--legacy-assets',default=os.environ.get('CHAINREACTION_ASSETS',''),help='legacy asset directory (side-view render assets: textures/, hdri/, cmp_meshes/)')
    p.add_argument('--calibration',default=os.environ.get('CHAINREACTION_HDRI_CALIBRATION','chainreaction/frozen/offcenter/hdri_calibration_video.json'))
    p.add_argument('--manifest',default=os.environ.get('CHAINREACTION_OFFCENTER_MANIFEST','')); p.add_argument('--assets',default='data/offcenter_assets')
    p.add_argument('--gpus',default='')
    p.add_argument('--per-gpu',type=int,choices=(1,2,3,4),default=2); p.add_argument('--blender-threads',type=int,default=1); p.add_argument('--samples',type=int,default=128); p.add_argument('--scale',type=float,default=.5)
    p.add_argument('--min-object-px',type=float,default=18.9,help='hard minimum of sqrt(pixel width x pixel height) of every original dynamic object in the first frame (>= 18.9)')
    p.add_argument('--vis-max',type=float,default=.2); p.add_argument('--vis-abs',type=float,default=.6); p.add_argument('--vis-step',type=int,default=6)
    p.add_argument('--max-tries',type=int,default=0,help='maximum confirmed candidates per item, 0 = unlimited (the batch pre-computation does not count)'); p.add_argument('--timeout',type=int,default=1800); p.add_argument('--limit',type=int,default=0)
    p.add_argument('--visibility-cache',choices=('off','on'),default='off',help='one batch visibility pre-computation per item; candidates are still fully confirmed in the frozen order')
    p.add_argument('--first-candidate-direct',choices=('off','on'),default='on',help='the first candidate goes straight to the full check / render; the batch is built only after it fails')
    p.add_argument('--color-preflight',choices=('off','on'),default='on',help='first-frame colour pre-check for later candidates, only after one real colour failure of this item')
    p.add_argument('--resume-from',action='append',default=[],help='videos/ directories of earlier runs (repeatable); finished items are skipped')
    p.add_argument('--require-all',action='store_true',help='smoke runs: any exhausted candidate list or missing clip gives a non-zero exit; production fails only on real errors')
    p.add_argument('--dry-run',action='store_true',help='only check the plan and print the shards; no rendering')
    a=p.parse_args()
    if a.max_tries<0:p.error('--max-tries must be >= 0 (0 = unlimited)')
    if a.blender_threads<1:p.error('--blender-threads must be >= 1')
    color_policy=load_policy(a.color_policy_file,a.color_policy_sha256)
    color_delta_threshold=float(color_policy['threshold'])
    plan=json.loads(Path(a.plan).read_text()); items=plan['items']
    if a.samples!=128 or a.scale!=.5:p.error('production rendering uses Cycles 128 samples and scale 0.5; use the renderer\'s calibration entry for other settings')
    if a.vis_max!=.2 or a.vis_abs!=.6:p.error('the visibility limits are fixed at 0.2 / 0.6')
    if not math.isfinite(a.min_object_px) or a.min_object_px<18.9:p.error('the minimum first-frame object size must be finite and >= 18.9')
    if any(not 1<=int(it['frames'])<168 for it in items):p.error('the plan contains censored or invalid frame counts')
    if not plan['summary'].get('assets_resolved'): p.error('the plan has no frozen asset choices yet')
    if len({it['sid'] for it in items})!=len(items): p.error('duplicate sids in the plan')
    if any(it['split'] not in ('train','val') or it['sid']!=it['orig']+'__x1' for it in items): p.error('off-center plans contain only train/val items with sid <scene>__x1')
    fill_range=plan['summary'].get('target_fill_range',[.45,.75])
    if any(not fill_range[0]<=float(c['target_fill'])<=fill_range[1] for it in items for c in it['cands']): p.error(f'target_fill outside the plan range {fill_range}')
    weights={k:float(v) for k,v in (x.split(':') for x in a.weights.split(','))}
    if any(v<=0 for v in weights.values()) or a.shard not in weights: p.error('invalid shard or weights')
    if a.existing_meta:
        used={}
        for path in a.existing_meta:
            for line in Path(path).read_text().splitlines():
                row=json.loads(line);mv=row.get('mv') or {}
                if mv.get('cand') is not None:used.setdefault(mv.get('orig',row['sid'].split('__v')[0]),set()).add(int(mv['cand']))
        pool=None
        for it in items:
            if it['orig'] not in used:continue
            order=it.get('mechanism_order')
            if order is None:
                if pool is None:pool=json.loads((REPO/'chainreaction/frozen/multiview/cam_pool.json').read_text())['pool']
                pm=pool[it['mid']];aa=list(pm['pass']);bb=[i for i in range(len(pm['cands'])) if i not in aa and pm['mean_excess'][i]<=.2 and pm['mean_abs'][i]<=.6]
                cc=sorted((i for i in range(len(pm['cands'])) if i not in aa and i not in bb),key=lambda i:(pm['mean_excess'][i],i));order=aa+bb+cc
            it['planned_camera_order']=[c['candidate_id'] for c in it['cands']];it['actual_previous_candidates']=sorted(used[it['orig']])
            order=[i for i in order if i not in used[it['orig']]]+[i for i in order if i in used[it['orig']]]
            if plan['summary'].get('fallback_order')=='direction-amplitude-fill-camera':
                rank={ci:k for k,ci in enumerate(order)}
                it['cands']=sorted(it['cands'],key=lambda c:rank[c['candidate_id']])
            else:
                stages=sorted({c.get('fallback_stage',0) for c in it['cands']});cmap={(c.get('fallback_stage',0),c['candidate_id']):c for c in it['cands']}
                it['cands']=[cmap[stage,i] for stage in stages for i in order]
            it['order']=[c['candidate_id'] for c in it['cands']]
        log(f'candidates already used, from metadata: {len(used)} configurations; framing and appearance random draws unchanged')
    assigned=assign(items,weights); mine=assigned[a.shard]
    if a.limit: mine=mine[:a.limit]
    if a.dry_run:
        print(json.dumps({k:{'rows':len(v),'frames':sum(it['frames'] for it in v)} for k,v in assigned.items()},indent=2)); return 0
    calibration=Path(a.calibration).resolve()
    if plan['summary'].get('requires_hdri_calibration') and not calibration.is_file():p.error('this plan requires the frozen HDRI calibration JSON (--calibration)')
    assets=Path(a.assets).resolve()
    manifest_path=Path(a.manifest).resolve() if a.manifest else assets/'manifest.json'
    if not manifest_path.exists(): p.error('the asset root has no manifest.json; give one with --manifest')
    if not Path(a.blender).is_file(): p.error('give a Blender 4.2.1 executable with --blender')
    data=Path(a.data).resolve(); out=Path(a.out).resolve(); dest=out/'videos'; dest.mkdir(parents=True,exist_ok=True)
    previous=[dest]+[Path(x) for x in a.resume_from]
    disabled=[it for it in mine if it.get('pre_rejected',{}).get('do_not_render')]
    active=[it for it in mine if not it.get('pre_rejected',{}).get('do_not_render')]
    todo=[it for it in active if not any(complete(root,it) for root in previous)]
    resumed_count=len(active)-len(todo)
    data=ensure_source(data,todo)
    for it in todo:
        for sub,ext in (('specs','.json'),('rollouts','.npz')):
            if not (data/sub/(it['orig']+ext)).is_file(): p.error(f'missing source file {it["orig"]}{ext}')
    gpus=a.gpus.split(',') if a.gpus else [str(i) for i,l in enumerate(subprocess.check_output(['nvidia-smi','-L'],text=True).splitlines()) if l.startswith('GPU ')]
    if not gpus or a.per_gpu<1: p.error('no GPU or invalid per-gpu')
    runroot=Path(a.work).resolve()/(a.shard+'_'+uuid.uuid4().hex); runroot.mkdir(parents=True,exist_ok=False)
    env={k:v for k,v in os.environ.items() if k not in ('PYTHONHOME','PYTHONPATH')}; env['CHAINREACTION_OFFCENTER_ASSETS']=str(assets); env['CHAINREACTION_OFFCENTER_MANIFEST']=str(manifest_path)
    env.update(OMP_NUM_THREADS=str(a.blender_threads),OPENBLAS_NUM_THREADS=str(a.blender_threads),MKL_NUM_THREADS=str(a.blender_threads))
    if calibration.is_file():env['CHAINREACTION_HDRI_CALIBRATION']=str(calibration)
    if a.legacy_assets:
        legacy=Path(a.legacy_assets).resolve()
        if not (legacy/'textures').is_dir():p.error('--legacy-assets has no textures/')
        env['CHAINREACTION_ASSETS']=str(legacy)
        required={k:set() for k in ('hdri','textures','cmp_meshes')}
        for it in todo:
            for kind,names in legacy_requirements(json.loads((data/'specs'/(it['orig']+'.json')).read_text())).items():required[kind].update(names)
        meshroot=Path(os.environ.get('CHAINREACTION_MESH_DIR') or legacy/'cmp_meshes')
        missing=[str(Path(kind)/name) for kind,names in required.items() for name in sorted(names) if not ((meshroot if kind=='cmp_meshes' else legacy/kind)/name).is_file()]
        if missing:p.error('legacy assets referenced by the original specs are missing (lighting / materials / meshes would change): '+str(missing[:30]))
    if any(it.get('framing_policy') for it in todo):
        from chainreaction.offcenter.framing_policy import LAYOUT
        LAYOUT.init(str(data),{p['id']:p for p in json.loads(manifest_path.read_text())['props']})
    q=queue.Queue()
    for it in todo:q.put(it)
    lock=threading.Lock(); counts={'ok':0,'fail':0,'visfail_all':len(disabled),'pre_rejected':len(disabled),'attempt_limit_skipped':0,'candidate_errors':0,'frames':0}; attempt_counts=[]; startup_counts=[]; batch_summaries=[]; color_totals=Counter(); cleanup_totals=Counter(); start=time.time();start_monotonic=time.monotonic()
    receipts=(out/f'receipts_{a.shard}.jsonl').open('a',buffering=1)
    for it in disabled:
        receipts.write(json.dumps({**{k:it[k] for k in ('sid','orig','mid','split','frames')},'ok':False,'pre_rejected':it['pre_rejected'],'visfail_all':True,'tries':[],'attempt_count':0,'max_tries':a.max_tries,'attempt_limit_reached':False},ensure_ascii=False)+'\n')
    def blend(it,spf,folder,gpu,vis,floor,progress,preflight=False):
        benv=dict(env); benv['CUDA_VISIBLE_DEVICES']=gpu
        renderer=Path(__file__).resolve().with_name('render_firstframe.py') if preflight else REPO/'chainreaction/offcenter/blender/render_rollout.py'
        cmd=[a.blender,'--background','--threads',str(a.blender_threads),'--python-exit-code','1','--python',str(renderer),'--','--spec',str(spf),'--rollout',str(data/'rollouts'/(it['orig']+'.npz')),
             '--out',str(folder),'--engine','CYCLES','--samples',str(a.samples),'--scale',str(a.scale),'--persistent','1','--max_frames',str(it['frames']),
             '--vis_check','1','--vis_max_occ',str(a.vis_max),'--vis_abs_occ',str(a.vis_abs),'--vis_step',str(a.vis_step),'--vis_floor',str(floor),'--min_object_px',str(a.min_object_px)]
        if vis:cmd+=['--vis_only','1']
        if preflight:cmd+=['--render-first-frame-only','1']
        with (folder/('_vis.log' if vis else '_blender.log')).open('x') as logf:
            process=subprocess.Popen(cmd,stdout=logf,stderr=subprocess.STDOUT,env=benv,cwd=REPO)
            progress['blender_calls_by_phase']['check' if vis else 'render']+=1
            try:process.wait(timeout=min(a.timeout,900) if vis else a.timeout)
            except subprocess.TimeoutExpired:process.kill();process.wait()
        return process.returncode
    def one(it,gpu,progress):
        sid=it['sid'];od=runroot/sid;od.mkdir();tries=progress['tries'];geometry=Counter();check_s=render_s=0.;attempt_count=0
        specpath=data/'specs'/(it['orig']+'.json');raw=specpath.read_bytes();original=json.loads(raw)
        if it.get('initial_spec_sha256') and hashlib.sha256(raw).hexdigest()!=it['initial_spec_sha256']:raise ValueError('initial spec does not match the SHA of the frozen plan')
        if it.get('framing_policy'):
            from chainreaction.offcenter.framing_policy import candidates
            iterator=candidates(it,original,geometry)
        else:iterator=iter(it['cands'])
        source_iterator=iterator
        def prepare_remaining(source):
            from chainreaction.offcenter.batch_visibility import prepare_visibility
            filtered,batch=prepare_visibility(source,original=original,item=it,make_spec=make_spec,
                blender=a.blender,runtime=REPO,data=data,work_dir=od,env=env,gpu=gpu,
                vis_step=a.vis_step,timeout=a.timeout,samples=a.samples,scale=a.scale,blender_threads=a.blender_threads)
            progress['batch_visibility']=batch
            progress['blender_calls_by_phase']['batch']=batch['blender_calls']
            if batch.get('predictions_file'):
                exported=out/'batch_predictions'/(sid+'.jsonl')
                copy_new(batch['predictions_file'],exported)
                batch['published_predictions_file']=str(exported)
            return filtered
        def delayed_sequence():
            if a.first_candidate_direct=='on':
                first=next(source_iterator,None)
                if first is None:return
                progress['first_candidate_direct_attempt_id']=first.get('attempt_id')
                yield first
                if a.max_tries and progress['attempt_count']>=a.max_tries:
                    yield from source_iterator;return
            yield from prepare_remaining(source_iterator)
        if a.visibility_cache=='on':iterator=delayed_sequence()
        attempts=AttemptBudget(iterator,a.max_tries)
        for pos,c in enumerate(attempts):
            attempt_count+=1;ci=c['candidate_id'];stage=c.get('fallback_stage',0);attempt=c.get('attempt_id',f'c{ci}');cd=od/attempt;cd.mkdir();spf=cd/(sid+'__spec.json')
            progress['attempt_count']=attempt_count
            spf.write_text(json.dumps(make_spec(original,it,c),ensure_ascii=False))
            info={'cand':ci,'fallback_stage':stage,'attempt_id':attempt,**{k:c[k] for k in ('candidate_position','fill_step','amplitude_step','direction_step','offset_direction','target_fill','shift_x','shift_y') if k in c}}
            do_preflight=a.color_preflight=='on' and progress['color_stats']['full_failures']>0
            check_dir=cd/'preflight'/sid if do_preflight else cd
            check_dir.mkdir(parents=True,exist_ok=True)
            if do_preflight:progress['color_stats']['preflight_requested']+=1
            if progress['color_stats']['full_failures']>0:progress['color_stats']['color_retries']+=1
            t=time.time();rc=blend(it,spf,check_dir,gpu,True,od/'_floor.json',progress,preflight=do_preflight);check_s+=time.time()-t
            okfile=check_dir/(sid+'__vis.json');failfile=check_dir/(sid+'__visfail.json')
            if not (rc==0 and okfile.exists()):
                if failfile.exists():
                    report=json.loads(failfile.read_text());tries.append({**info,'ok':False,'phase':'check','stage':report.get('stage','visibility'),'reason':report.get('reason','visibility thresholds exceeded'),'occ':report.get('excess_max'),'occ_abs':report.get('occ_max'),'v2_reject':report.get('v2_reject')})
                else:tries.append({**info,'phase':'check','stage':'process_or_receipt','err':f'check produced no valid receipt rc={rc}','tail':(check_dir/'_vis.log').read_text(errors='replace')[-700:]})
                continue
            checked=json.loads(okfile.read_text())
            if do_preflight:
                progress['color_stats']['preflight_checked']+=1
                t_pre=time.time();preframes=sorted((check_dir/(sid+'__frames')).glob('*.png'));preout=check_dir/'_mp4'
                if len(preframes)!=1:raise ValueError('the first-frame pre-check must produce exactly one PNG (full-trajectory visibility is checked separately)')
                progress['encoding_jobs']+=1
                enc=subprocess.run([sys.executable,'-I',str(REPO/'chainreaction/offcenter/encode.py'),'--input',str(check_dir),'--out',str(preout),'--encoder',a.blender,'--fps','24','--frames','1','--workers','1'],capture_output=True,text=True,env=env)
                if enc.returncode or not (preout/(sid+'.mp4')).exists():raise RuntimeError('first-frame Blender encoding failed: '+enc.stdout[-300:]+enc.stderr[-300:])
                from chainreaction.offcenter.color_audit import audit_frame0
                pre=audit_frame0(preframes[0],preout/(sid+'.mp4'))
                pre.update(delta_threshold=color_delta_threshold,abs_mean_delta_within_threshold=abs(pre['video0_minus_png_mean_rgb'])<=color_delta_threshold,color_policy_sha256=color_policy['policy_sha256'])
                pre['passed']=bool(pre['abs_mean_delta_within_threshold'] and pre['video_mean_in_55_115'])
                pre['frames_checked_for_visibility']=checked.get('frames_checked');pre['seconds']=time.time()-t_pre
                info['color_preflight']=pre;progress['encode_audit_seconds']+=pre['seconds']
                if not pre['passed']:
                    progress['color_stats']['preflight_failures']+=1
                    tries.append({**info,'ok':False,'phase':'preflight','stage':'color_preflight','reason':'first-frame pre-check failed, continuing in the frozen order; the full acceptance remains the only admission decision','occ':checked.get('excess_max'),'occ_abs':checked.get('occ_max')});continue
            rd=cd/sid;rd.mkdir();render_spf=rd/(sid+'__spec.json');copy_new(spf,render_spf)
            t=time.time();rc=blend(it,render_spf,rd,gpu,False,od/'_floor.json',progress);elapsed_render=time.time()-t;render_s+=elapsed_render
            render_fail=rd/(sid+'__visfail.json')
            if render_fail.exists():
                report=json.loads(render_fail.read_text());tries.append({**info,'ok':False,'phase':'render','stage':report.get('stage','visibility'),'reason':report.get('reason','full-frame render visibility failed'),'occ':report.get('excess_max'),'occ_abs':report.get('occ_max'),'v2_reject':report.get('v2_reject'),'render_s':elapsed_render});continue
            frames=sorted((rd/(sid+'__frames')).glob('*.png'));rpath=rd/(sid+'__render.json')
            if rc or len(frames)!=it['frames'] or not rpath.exists():
                tries.append({**info,'phase':'render','err':f'incomplete render rc={rc}, frames={len(frames)}/{it["frames"]}','tail':(rd/'_blender.log').read_text(errors='replace')[-700:]});continue
            report=json.loads(rpath.read_text());props=report.get('v2',{}).get('props',[])
            if len(props)<2 or sum(bool(v.get('outer')) for v in props)<2:raise ValueError('fewer than 2 outer props in the output')
            tries.append({**info,'ok':True,'stage':'visibility','occ':checked.get('excess_max'),'occ_abs':checked.get('occ_max'),'render_s':elapsed_render})
            t=time.time();eo=rd/'_mp4'
            progress['encoding_jobs']+=1
            enc=subprocess.run([sys.executable,'-I',str(REPO/'chainreaction/offcenter/encode.py'),'--input',str(rd),'--out',str(eo),'--encoder',a.blender,'--fps','24','--frames',str(it['frames']),'--workers','1'],capture_output=True,text=True,env=env)
            if enc.returncode or not (eo/(sid+'.mp4')).exists():raise RuntimeError('Blender encoding failed: '+enc.stdout[-300:]+enc.stderr[-300:])
            from chainreaction.offcenter.color_audit import audit_frame0
            color=audit_frame0(frames[0],eo/(sid+'.mp4'))
            progress['encode_audit_seconds']+=time.time()-t
            color.update(delta_threshold=color_delta_threshold,abs_mean_delta_within_threshold=abs(color['video0_minus_png_mean_rgb'])<=color_delta_threshold,color_policy_sha256=color_policy['policy_sha256'])
            if do_preflight:
                info['color_preflight']['formal_delta_difference']=color['video0_minus_png_mean_rgb']-info['color_preflight']['video0_minus_png_mean_rgb']
                info['color_preflight']['formal_brightness_difference']=color['video0_pc_mean_rgb']-info['color_preflight']['video0_pc_mean_rgb']
                info['color_preflight']['formal_verdict_agrees']=bool(color['abs_mean_delta_within_threshold'] and color['video_mean_in_55_115'])
            if not color['abs_mean_delta_within_threshold'] or not color['video_mean_in_55_115']:
                progress['color_stats']['full_failures']+=1
                tries[-1]={**info,'ok':False,'phase':'encode','stage':'color_validation','reason':f'original PC decode video0 must match PNG mean within {color_delta_threshold:.12g} and video mean be in [55,115]','color_audit':color,'render_s':elapsed_render}
                continue
            report['v2']['color_validation']=color
            report['v2']['batch_visibility']=progress.get('batch_visibility',{'enabled':False})
            report['v2']['camera_selection']={'frozen_plan':str(Path(a.plan).resolve()),'initial_projection':it.get('projection_first'),'selected':c,'planned_camera_order':it.get('planned_camera_order',it['order']),'resolved_camera_order':it['order'],'actual_previous_candidates':it.get('actual_previous_candidates',it.get('previous_candidates')),'tries':tries,'geometry_rejections':dict(geometry),'attempt_count':attempt_count,'max_tries':a.max_tries,'attempt_limit_reached':False}
            rpath.write_text(json.dumps(report,ensure_ascii=False,indent=2))
            fin=dest/it['mid'];fin.mkdir(parents=True,exist_ok=True);payload={'__f0.png':frames[0],'__spec.json':render_spf,'.mp4':eo/(sid+'.mp4')}
            for suffix in ('__render.json','__depth0.npy','__depth0_ray.npy','__props0.npy'):payload[suffix]=rd/(sid+suffix)
            for suffix in ARTIFACT_SUFFIXES:
                if not payload[suffix].is_file():raise ValueError(f'missing output {suffix}')
                if (fin/(sid+suffix)).exists():raise FileExistsError(f'output exists but is incomplete, refusing to overwrite {sid+suffix}')
            for suffix in [x for x in ARTIFACT_SUFFIXES if x!='.mp4']+['.mp4']:copy_new(payload[suffix],fin/(sid+suffix))
            return {'ok':True,'cand':ci,'fallback_stage':stage,'attempt_id':attempt,'props_n':c.get('props_n',it['v2']['props']['n']),'pos':pos,'camera_param':c,'tries':tries,'geometry_rejections':dict(geometry),'check_s':round(check_s,3),'render_s':round(render_s,3),'encode_s':round(time.time()-t,3),'mp4_bytes':(fin/(sid+'.mp4')).stat().st_size,'work':str(rd),'attempt_count':attempt_count,'max_tries':a.max_tries,'attempt_limit_reached':False}
        filtered=bool(progress.get('batch_visibility',{}).get('prefilter_rejected'))
        return {'ok':False,'visfail_all':all('err' not in x for x in tries),'exhausted_all_candidates':attempts.exhausted and not filtered,'exhausted_confirmation_candidates':attempts.exhausted,'exhaustion_scope':'batch_confirmable_candidates' if filtered else 'all_frozen_candidates','attempt_limit_reached':attempts.limit_reached,'attempt_count':attempt_count,'max_tries':a.max_tries,'tries':tries,'geometry_rejections':dict(geometry),'check_s':check_s,'render_s':render_s,'reason':'attempt budget reached; untested confirmation candidates remain' if attempts.limit_reached else 'batch-confirmable frozen sequence exhausted' if filtered else 'frozen candidate sequence exhausted'}
    def worker(gpu):
        while True:
            try:it=q.get_nowait()
            except queue.Empty:return
            one_started=time.monotonic()
            progress={'tries':[],'attempt_count':0,'blender_calls_by_phase':Counter(batch=0,check=0,render=0),'encoding_jobs':0,'encode_audit_seconds':0.,'color_stats':Counter(full_failures=0,preflight_failures=0,color_retries=0,preflight_requested=0,preflight_checked=0)}
            try:r=one(it,gpu,progress)
            except Exception as exc:r={'ok':False,'err':f'{type(exc).__name__}: {exc}'[:800],**progress,'max_tries':a.max_tries,'attempt_limit_reached':False}
            finally:
                try:cleanup=cleanup_point_cache(runroot,runroot/it['sid'])
                except Exception as exc:cleanup={'error':type(exc).__name__+': '+str(exc),'removed_files':0,'removed_bytes':0}
            r['point_cache_cleanup']=cleanup
            if cleanup.get('error'):
                r['ok']=False;r['err']='per-point cleanup unfinished: '+cleanup['error'];r['visfail_all']=False
            r['color_stats']=dict(progress['color_stats'])
            r['color_stats']['color_exhausted']=bool(not r['ok'] and r.get('exhausted_confirmation_candidates') and not r.get('err') and (r['color_stats']['full_failures'] or r['color_stats']['preflight_failures']))
            r['color_stats']['exhaustion_last_stage']=r['tries'][-1].get('stage') if not r['ok'] and r.get('tries') else None
            r['color_stats']['exhaustion_definition']='candidate exhaustion after color failure; last stage retained to distinguish mixed rejects'
            r['first_candidate_direct']=a.first_candidate_direct=='on'
            r['first_candidate_direct_attempt_id']=progress.get('first_candidate_direct_attempt_id')
            r['batch_skipped_first_success']=bool(a.visibility_cache=='on' and a.first_candidate_direct=='on' and r['ok'] and r['attempt_count']==1 and not progress.get('batch_visibility'))
            r['started_elapsed_s']=round(one_started-start_monotonic,4);r['finished_elapsed_s']=round(time.monotonic()-start_monotonic,4)
            r['blender_calls_by_phase']=dict(progress['blender_calls_by_phase'])
            r['blender_calls']=sum(r['blender_calls_by_phase'].values())
            r['encoding_jobs']=progress['encoding_jobs']
            r['encode_audit_seconds']=round(progress['encode_audit_seconds'],4)
            r['wall_seconds']=round(time.monotonic()-one_started,4)
            r['blender_calls_scope']='direct batch/check/render processes; Blender encoding jobs recorded separately'
            r['max_tries_unit']='render_confirmation_attempts_per_clip'
            r['batch_visibility']=progress.get('batch_visibility',{'enabled':False})
            r['prefilter_rejected']=r['batch_visibility'].get('prefilter_rejected',0)
            r['batch_confirmation_disagreements']=[t['attempt_id'] for t in r.get('tries',[]) if (t.get('stage')=='original_visibility' or t.get('v2_reject')=='original_visibility') and t.get('attempt_id') in set(r['batch_visibility'].get('predicted_pass_attempt_ids',[]))]
            r.update({k:it[k] for k in ('sid','orig','mid','frames','split')});r['gpu']=gpu
            with lock:
                receipts.write(json.dumps(r,ensure_ascii=False)+'\n');receipts.flush();os.fsync(receipts.fileno())
                key='ok' if r['ok'] else ('visfail_all' if r.get('visfail_all') else 'fail');counts[key]+=1
                attempt_counts.append(r['attempt_count'])
                startup_counts.append(r['blender_calls'])
                batch_summaries.append({'sid':it['sid'],**r['batch_visibility'],'confirmation_disagreements':r['batch_confirmation_disagreements']})
                for name in ('full_failures','preflight_failures','color_retries','preflight_requested','preflight_checked','color_exhausted'):
                    color_totals[name]+=int(r['color_stats'][name])
                color_totals['batch_skipped_first_success']+=int(r['batch_skipped_first_success'])
                cleanup_totals['removed_files']+=cleanup.get('removed_files',0);cleanup_totals['removed_bytes']+=cleanup.get('removed_bytes',0)
                cleanup_totals['max_clip_point_cache_bytes']=max(cleanup_totals['max_clip_point_cache_bytes'],cleanup.get('point_cache_bytes_before',0))
                cleanup_totals['errors']+=int(bool(cleanup.get('error')))
                counts['attempt_limit_skipped']+=int(r.get('attempt_limit_reached',False) and r.get('visfail_all',False))
                counts['candidate_errors']+=sum('err' in attempt for attempt in r.get('tries',[]))
                if r['ok']:counts['frames']+=it['frames']
                log(f"{it['sid']} {key}; done {sum(counts[k] for k in ('ok','fail','visfail_all'))}/{len(todo)+len(disabled)}; {counts['frames']/max(1,time.time()-start):.3f} frames/s")
    threads=[threading.Thread(target=worker,args=(g,)) for g in gpus for _ in range(a.per_gpu)]
    for t in threads:t.start()
    for t in threads:t.join()
    receipts.close()
    elapsed=time.time()-start
    summary={**counts,'max_tries':a.max_tries,'attempts_distribution':attempts_distribution(attempt_counts),'candidate_exhausted':counts['visfail_all']-counts['pre_rejected']-counts['attempt_limit_skipped'],'color_delta_threshold':color_delta_threshold,'color_policy_sha256':color_policy['policy_sha256'],'color_policy_file':str(Path(a.color_policy_file).resolve()),'requested':len(mine),'rendered':counts['ok']+resumed_count,'rejected':counts['visfail_all'],'failed':counts['fail'],'shard':a.shard,'gpus':gpus,'per_gpu':a.per_gpu,'elapsed_s':round(elapsed,4),
             'max_tries_unit':'render_confirmation_attempts_per_clip','visibility_cache_enabled':a.visibility_cache=='on','batch_visibility':batch_summaries,'blender_calls_distribution':attempts_distribution(startup_counts),
             'first_candidate_direct':a.first_candidate_direct=='on','color_preflight':a.color_preflight=='on','blender_threads':a.blender_threads,'encoder_threads':'OMP/BLAS environment; frozen encoder has no explicit Blender --threads forwarding',
             'color_stats':dict(color_totals),'point_cache_cleanup':dict(cleanup_totals),
             'total_elapsed_s':round(time.time()-main_start,4),'frames_per_second':counts['frames']/max(elapsed,1e-9),
             'frames_per_second_per_gpu':counts['frames']/max(elapsed*len(gpus),1e-9),'scheduled':len(mine),'resumed_complete':resumed_count,
             'plan':str(Path(a.plan).resolve()),'work':str(runroot),'timing_scope':'visibility + render + encode + publication; asset/source preparation excluded from elapsed_s, included in total_elapsed_s'}
    summary_path=out/f'summary_{a.shard}_{runroot.name.rsplit("_",1)[-1]}.json'
    with summary_path.open('x') as f:json.dump(summary,f,ensure_ascii=False,indent=2)
    log(f"requested={summary['requested']}; rendered={summary['rendered']}; candidates exhausted (rejected)={summary['rejected']}; real failures={summary['failed']}; candidate process errors={summary['candidate_errors']}")
    log(json.dumps(summary,ensure_ascii=False));return int(bool(counts['fail'] or counts['candidate_errors'] or (a.require_all and counts['visfail_all'])))

if __name__=='__main__':raise SystemExit(main())
