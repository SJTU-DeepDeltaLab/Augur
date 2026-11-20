#!/usr/bin/env python3
"""Download and normalise the off-center assets: 80 indoor 2K HDRIs and 36 PBR texture sets from Poly Haven (CC0), 160
everyday props from Google Scanned Objects (CC BY 4.0, per-object model.config / metadata.pbtxt kept for attribution),
procedurally drawn plastic patterns. Only public asset endpoints are used. Powered by Poly Haven.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import tarfile
import time
import urllib.parse
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[2] / 'data/offcenter_assets'
UA = 'ChainReaction/1.0 (academic asset collection; Powered by Poly Haven)'
PH = 'https://api.polyhaven.com/'
FUEL = 'https://fuel.gazebosim.org/1.0/GoogleResearch/models/'
SEED = 20261105


def write_new(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = data if isinstance(data, bytes) else data.encode('utf-8')
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f'existing file differs, refusing to overwrite: {path}')
        return
    with path.open('xb') as f:
        f.write(payload)


def json_new(path, data):
    write_new(path, json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + '\n')


def fetch(url, tries=4):
    for n in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': UA}), timeout=90) as r:
                return r.read()
        except Exception:
            if n == tries - 1:
                raise
            time.sleep(1 + n)


def api_json(url, cache):
    if cache.exists():
        return json.loads(cache.read_text())
    data = json.loads(fetch(url))
    json_new(cache, data)
    return data


def md5_file(path):
    h = hashlib.md5()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def download(rec, path):
    if path.exists():
        if path.stat().st_size != rec['size'] or md5_file(path) != rec['md5']:
            raise ValueError(f'existing download failed verification: {path}')
        return
    data = fetch(rec['url'])
    if len(data) != rec['size'] or hashlib.md5(data).hexdigest() != rec['md5']:
        raise ValueError(f'download size / md5 mismatch: {path.name}')
    write_new(path, data)


def ph_files(aid):
    return api_json(PH + 'files/' + aid, ROOT / 'catalogs/files' / (aid + '.json'))


def normalize_name(s):
    return re.sub('[^a-z0-9]+', '_', s.lower()).strip('_')


def audit_exclusions():
    out = ROOT / 'audit/rigidbench_exclusions.json'
    if out.exists():
        return json.loads(out.read_text())
    base = 'https://raw.githubusercontent.com/swarnim-j/RigidBench/main/'
    tree = api_json('https://api.github.com/repos/swarnim-j/RigidBench/git/trees/main?recursive=1', ROOT / 'audit/rigidbench_source_tree.json')
    paths = [r['path'] for r in tree['tree'] if r['path'].startswith('src/rigidbench/scenes/configs/') and any('/' + p + '/' in r['path'] for p in ['objects', 'scenes', 'materials']) and r['path'].endswith('.yaml')]
    def one(p):
        data = fetch(base + p).decode()
        source = re.search(r'\bsource:\s*([^\s]+)', data)
        ids = re.findall(r'\bid:\s*([^\s]+)', data)
        name = re.search(r'^name:\s*(.+)', data, re.M)
        return {'config': p, 'name': name.group(1) if name else Path(p).stem, 'ids': ids, 'source': source.group(1) if source else None}
    with ThreadPoolExecutor(max_workers=5) as ex:
        rows = list(ex.map(one, paths))
    local = Path('data/rigidbench')
    local_names = set()
    for p in (local / 'samples').glob('*/metadata.json'):
        d = json.loads(p.read_text())
        local_names.add(d['scene_id'])
        for a in d.get('actors', {}).values():
            local_names.add(a['object_id'])
    names = local_names | {Path(p).stem for p in paths} | {normalize_name(r['name']) for r in rows}
    d = {'policy': 'all BlenderKit sources disabled and assets named like RigidBench assets excluded; exclusion only by source / name, assets are not chosen by category.', 'source_readme': base + 'README.md', 'source_tree_sha': tree['sha'], 'blocked_providers': ['BlenderKit'], 'blocked_names': sorted(names), 'records': rows}
    json_new(out, d)
    return d


def blocked(aid, exclusions):
    return normalize_name(aid) in {normalize_name(x) for x in exclusions['blocked_names']}


def hdri_category(meta):
    s = meta.get('category', '').lower()
    if 'living' in s or 'lounges' in s: return 'living_room'
    if 'kitchen' in s: return 'kitchen'
    if 'dining' in s or any(t in s for t in ['restaurant', 'cafe', 'canteen', 'bar']): return 'dining_room'
    if 'office' in s: return 'office'
    if 'workshop' in s or 'garage' in s: return 'workshop'
    if 'studio' in s: return 'studio'
    if 'bedroom' in s: return 'bedroom'
    if 'bathroom' in s: return 'bathroom'
    if 'shop' in s or 'store' in s: return 'shop'
    return 'interior'


def select_hdris(n, exclusions):
    cat = api_json(PH + 'assets?t=hdris', ROOT / 'catalogs/ph_hdris.json')
    ids = [k for k,v in cat.items() if not blocked(k, exclusions) and (v.get('category','').startswith('Interiors/') or v.get('category','').startswith('Studio/Photo Studios/Natural-Light') or v.get('category','').startswith('Studio/Photo Studios/Themed'))]
    rank = {'living_room':0,'kitchen':0,'office':0,'dining_room':1,'workshop':1,'studio':2,'bedroom':2,'bathroom':3,'shop':3,'interior':4}
    ids.sort(key=lambda k:(rank[hdri_category(cat[k])],hashlib.sha256((str(SEED)+k).encode()).hexdigest()))
    preferred = ['anniversary_lounge','kiara_interior','blender_institute','small_workshop','comfy_cafe','art_studio']
    ids = [x for x in preferred if x in ids] + [x for x in ids if x not in preferred]
    return [(k, cat[k]) for k in ids[:n]]


def get_hdri(item):
    aid, meta = item
    rec = ph_files(aid)['hdri']['2k']['hdr']
    p = ROOT / 'hdri' / (aid + '_2k.hdr')
    download(rec, p)
    return {'id': 'ph_' + aid, 'file': str(p.relative_to(ROOT)), 'category': hdri_category(meta), 'source_category': meta.get('category'), 'license':'CC0-1.0', 'license_url':'https://polyhaven.com/license', 'source':'https://polyhaven.com/a/' + aid, 'authors':meta.get('authors',{}), 'size_bytes':rec['size'], 'md5':rec['md5']}


TEXTURES = {
    'floor':['wood_floor','dirty_carpet','floor_tiles_06','old_wood_floor','wood_floor_worn','brown_floor_tiles','blue_floor_tiles_01','marble_tiles','terracotta_floor_tiles','terrazzo_tiles','grey_tiles','interior_tiles'],
    'table':['american_walnut_veneer','marble_01','white_planks_clean','ash_veneer','bamboo_veneer','black_oak_veneer','cherry_veneer','oak_veneer_01','teak_veneer','white_maple_veneer','black_painted_planks','blue_painted_planks'],
    'wall':['painted_plaster_wall','blue_plaster_wall','grey_plaster','white_plaster_02','yellow_plaster','clay_plaster','plastered_wall','plastered_wall_02','plastered_wall_03','white_rough_plaster','patterned_plaster_wall','rough_plaster_03'],
}


def get_texture(item):
    kind, aid = item
    meta = json.loads((ROOT / 'catalogs/ph_textures.json').read_text())[aid]
    files = ph_files(aid)
    result, checks = {}, {}
    aliases = {'diff':['diff','Diffuse'], 'rough':['rough','Rough'], 'nor_gl':['nor_gl']}
    for key, choices in aliases.items():
        hit = next((x for x in choices if x in files), None)
        if not hit:
            raise ValueError(f'texture channel missing {aid}:{key}')
        variants = files[hit].get('1k') or files[hit].get('2k')
        rec = variants.get('jpg') or variants.get('png')
        if not rec: raise ValueError(f'missing 1K/2K jpg/png: {aid}:{key}')
        filename = Path(urllib.parse.urlsplit(rec['url']).path).name
        p = ROOT / 'textures' / aid / filename
        download(rec, p)
        result[key] = str(p.relative_to(ROOT))
        checks[key] = {'md5':rec['md5'],'size_bytes':rec['size']}
    return {'id':'ph_' + aid,'kind':kind,'files':result,'license':'CC0-1.0','license_url':'https://polyhaven.com/license','source':'https://polyhaven.com/a/'+aid,'authors':meta.get('authors',{}),'checksums':checks}


def prop_category(row):
    n = row['name'].lower()
    rules = [
        ('tableware', ['mug','ramekin','bowl','cup','pitcher','plate','utensil','fork','spoon','knife']),
        ('stationery',['tape','crayon','pencil','scissor','staple','eraser','binder','paper','notebook','marker']),
        ('electronics',['mouse','camera','headphone','remote','charger','usb','cable','battery','speaker','calculator','clock','flashlight','adapter']),
        ('personal_care',['soap','shampoo','conditioner','tooth','deodor','lotion','hair','cosmetic','shave','razor','comb','brush']),
        ('tools',['hammer','wrench','screw','plier','level','tool','hardware','measuring','padlock','clamp']),
        ('plant_containers',['planter','plant_bowl','flower_pot','vase']),
        ('food_packages',['food','cereal','cracker','chocolate','cookie','tea','coffee','pasta','sauce','soup','rice','cocoa','snack','pepper','salt','mustard','sugar','flour','baking','pudding','spice','gelatin']),
        ('media',['dvd','cd_','disc','case','book','movie','video']),
        ('household',['candle','sponge','clean','detergent','cloth','towel','filter','box','storage','basket','container','bin','handle','door']),
        ('pet_supplies',['dog','cat','pet','paw','bone','fish','aquarium']),
        ('toy_figures',['figure','figurine','animal','schleich','dinosaur','shark','horse','lion','bear','monster','dragon','rabbit','elephant']),
        ('construction_toys',['lego','block','construction','truck','car','train','plane','helicopter']),
        ('games',['game','puzzle','card','chess','connect','domino']),
    ]
    for c, terms in rules:
        if any(t in n for t in terms): return c
    cats=row.get('categories',[])
    if 'Shoe' in cats: return 'footwear'
    if 'Toys' in cats or 'Action Figures' in cats or 'Legos' in cats: return 'toys'
    if 'Bottles and Cans and Cups' in cats: return 'containers'
    if 'Bag' in cats or 'Hat' in cats: return 'accessories'
    return 'household'


def gso_candidates(exclusions):
    rows=[]
    for page in range(1,12):
        rows += api_json(FUEL+'?page='+str(page)+'&per_page=100',ROOT/'catalogs'/f'gso_page_{page}.json')
    groups=defaultdict(list)
    for row in rows:
        if row.get('license_id') != 2 or '4.0' not in row.get('license_name',''):
            continue
        if blocked(row['name'],exclusions): continue
        if row.get('categories') in [['Shoe'],['Car Seat'],['Keyboard']]: continue
        groups[prop_category(row)].append(row)
    for values in groups.values():
        values.sort(key=lambda r:hashlib.sha256((str(SEED)+r['name']).encode()).hexdigest())
    out=[]
    while any(groups.values()):
        for key in sorted(groups):
            if groups[key]: out.append(groups[key].pop())
    preferred=['Utana_5_Porcelain_Ramekin_Large','Razer_Taipan_White_Ambidextrous_Gaming_Mouse','Crayola_Crayons_24_count','HeavyDuty_Flashlight','SNAIL_MEASURING_TAPE','Cole_Hardware_Mug_Classic_Blue','Threshold_Bamboo_Ceramic_Soap_Dish','Shurtape_Tape_Purple_CP28']
    byname={r['name']:r for r in out}
    return [byname[n] for n in preferred if n in byname]+[r for r in out if r['name'] not in preferred]


def get_prop(row):
    from PIL import Image
    name=row['name']; aid='gso_'+name
    summary=ROOT/'props'/aid/'asset.json'
    if summary.exists(): return json.loads(summary.read_text())
    reject=ROOT/'audit/rejected_props'/(aid+'.json')
    if reject.exists(): return None
    raw=ROOT/'downloads/gso'/(name+'.zip')
    url=FUEL+urllib.parse.quote(name,safe='')+'/tip/'+urllib.parse.quote(name,safe='')+'.zip'
    if not raw.exists(): write_new(raw,fetch(url))
    with zipfile.ZipFile(raw) as z:
        for zi in z.infolist():
            if zi.file_size>100_000_000 or '..' in Path(zi.filename).parts or zi.filename.startswith('/'):
                raise ValueError('unsafe archive path or oversized file: '+name)
        config=z.read('model.config').decode()
        if 'Creative Commons Attribution 4.0' not in config: raise ValueError('licence missing: '+name)
        src=z.read('meshes/model.obj').decode()
        vertices=[tuple(map(float,l.split()[1:4])) for l in src.splitlines() if l.startswith('v ')]
        lo=[min(v[i] for v in vertices) for i in range(3)]
        hi=[max(v[i] for v in vertices) for i in range(3)]
        size=[hi[i]-lo[i] for i in range(3)]
        if not all(math.isfinite(x) for x in size) or not 0.03<=max(size)<=0.20 or min(size)<=0:
            json_new(reject,{'name':name,'reason':'native_longest_dimension_outside_3_to_20_cm','size_xyz_m':size})
            return None
        center=[(lo[0]+hi[0])/2,(lo[1]+hi[1])/2,lo[2]]
        dst=summary.parent
        lines=[]
        for line in src.splitlines():
            if line.startswith('v '):
                xyz=list(map(float,line.split()[1:4])); line='v '+' '.join(f'{xyz[i]-center[i]:.9f}' for i in range(3))
            lines.append(line)
        write_new(dst/'model.obj','\n'.join(lines)+'\n')
        mtl=z.read('meshes/model.mtl').decode()
        mtl=re.sub(r'(?m)^map_Kd\s+.*$', 'map_Kd texture.png', mtl)
        write_new(dst/'model.mtl',mtl)
        im=Image.open(io.BytesIO(z.read('materials/textures/texture.png'))).convert('RGB')
        original_size=list(im.size)
        if max(im.size)>2048: im.thumbnail((2048,2048),Image.Resampling.LANCZOS)
        b=io.BytesIO(); im.save(b,format='PNG'); write_new(dst/'texture.png',b.getvalue())
        write_new(dst/'model.config',config)
        write_new(dst/'metadata.pbtxt',z.read('metadata.pbtxt'))
        if 'thumbnails/0.jpg' in z.namelist(): write_new(dst/'preview.jpg',z.read('thumbnails/0.jpg'))
    out={'id':aid,'category':prop_category(row),'file':str((dst/'model.obj').relative_to(ROOT)), 'size_xyz_m':[round(x,9) for x in size], 'license':'CC-BY-4.0','license_url':'https://creativecommons.org/licenses/by/4.0/','source':'https://app.gazebosim.org/GoogleResearch/fuel/models/'+urllib.parse.quote(name,safe=''),'source_download':url,'author':'Google Research','copyright':'Copyright 2020 Google LLC.','source_name':name,'name':row.get('description',name).split('\n')[0],'axis_up':'Z','unit':'meter','origin':'bottom_center','source_translation_m':center,'texture_size':list(im.size),'original_texture_size':original_size,'native_scale_preserved':True,'source_zip_md5':md5_file(raw)}
    json_new(summary,out)
    return out


def make_looks(textures):
    from PIL import Image,ImageDraw
    out=[]; lookup={t['id']:t for t in textures}
    for aid,shape,name,source in [
        ('wood_toy_block','box','a wooden toy block','ph_american_walnut_veneer'),
        ('wood_storage_box','box','a small wooden box','ph_ash_veneer'),
        ('wood_construction_block','box','a wooden building block','ph_bamboo_veneer'),
        ('wood_turned_piece','cylinder','a wooden toy cylinder','ph_american_walnut_veneer')]:
        if source not in lookup: source='ph_american_walnut_veneer'
        out.append({'id':aid,'applies_to':shape,'material':'wood','name':name,'files':lookup[source]['files'],'license':'CC0-1.0','source':lookup[source]['source'],'roughness':0.42})
    definitions=[('plastic_toy_block','box','a plastic building block',(210,52,37),'panels'),('plastic_storage_box','box','a plastic storage box',(44,122,181),'panels'),('plastic_bottle','cylinder','a plastic bottle',(202,220,229),'label'),('plastic_jar','cylinder','a plastic container',(239,221,151),'label'),('plastic_toy_ball','sphere','a plastic toy ball',(55,139,205),'stripes'),('plastic_play_ball','sphere','a colorful plastic ball',(227,181,45),'dots')]
    for aid,shape,name,color,pattern in definitions:
        p=ROOT/'looks'/aid/'diff.png'; im=Image.new('RGB',(512,512),color); draw=ImageDraw.Draw(im)
        if pattern=='label':
            draw.rectangle((0,156,511,356),fill=(241,239,225)); draw.rectangle((0,171,511,198),fill=(61,121,106)); draw.rectangle((0,307,511,329),fill=(61,121,106))
        elif pattern=='stripes':
            for x in range(0,512,128): draw.rectangle((x,0,x+39,511),fill=(235,236,225))
        elif pattern=='dots':
            for x in range(64,512,128):
                for y in range(64,512,128): draw.ellipse((x-20,y-20,x+20,y+20),fill=(208,68,60))
        else:
            for x in range(0,512,128): draw.line((x,0,x,511),fill=tuple(max(0,c-20) for c in color),width=3)
            for y in range(0,512,128): draw.line((0,y,511,y),fill=tuple(max(0,c-20) for c in color),width=3)
        b=io.BytesIO(); im.save(b,format='PNG'); write_new(p,b.getvalue())
        out.append({'id':aid,'applies_to':shape,'material':'nylon','name':name,'files':{'diff':str(p.relative_to(ROOT))},'license':'CC0-1.0','source':'locally authored procedural material for this project; CC0 dedication','base_color':[c/255 for c in color]+[1.0],'roughness':0.3,'pattern':pattern})
    return out


def parallel_map(func,jobs,workers):
    results=[]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for val in ex.map(func,jobs):
            if val: results.append(val)
    return results


def build(preview,workers):
    start=time.time(); exclusions=audit_exclusions()
    hdris=parallel_map(get_hdri,select_hdris(6 if preview else 80,exclusions),workers)
    print('HDRI ready',len(hdris),flush=True)
    jobs=[(k,a) for k,ids in TEXTURES.items() for a in (ids[:1] if preview else ids) if not blocked(a,exclusions)]
    textures=parallel_map(get_texture,jobs,workers)
    print('textures ready',len(textures),flush=True)
    props=[]; target=8 if preview else 160; candidates=gso_candidates(exclusions)
    for i in range(0,len(candidates),20):
        props += parallel_map(get_prop,candidates[i:i+20],workers)
        print('props',len(props),'examined',min(i+20,len(candidates)),flush=True)
        if len(props)>=target: break
    if len(props)<target: raise RuntimeError(f'only {len(props)} items have the required original size, fewer than {target}')
    props=props[:target]
    manifest={'hdri':hdris,'textures':textures,'props':props,'looks':make_looks(textures),'schema_version':1,'seed':SEED,'path_base':'manifest_directory','credit':'Powered by Poly Haven; Google Scanned Objects, Copyright 2020 Google LLC, CC BY 4.0.','selection_policy':'Independent of physics trajectories and benchmark categories. Native metre dimensions preserved. GSO longest dimension in [0.03,0.20] metres.','preview':preview}
    path=ROOT/('manifest_preview.json' if preview else 'manifest.json')
    json_new(path,manifest)
    print('manifest ready',str(path),'seconds',round(time.time()-start,2),flush=True)
    return manifest


def package():
    m=json.loads((ROOT/'manifest.json').read_text())
    groups={'core':[ROOT/'manifest.json',*sorted((ROOT/'looks').rglob('*')),*sorted((ROOT/'audit').glob('*.json')),*sorted(ROOT.glob('LICENSE*'))], 'hdri':[ROOT/x['file'] for x in m['hdri']], 'textures':list({ROOT/p for x in m['textures'] for p in x['files'].values()})}
    for n in range(4): groups[f'props_{n:02d}']=[p for x in m['props'][n::4] for p in (ROOT/x['file']).parent.iterdir()]
    records=[]
    for group,paths in groups.items():
        dest=ROOT.parent/('assets_'+group+'.tar')
        if not dest.exists():
            with tarfile.open(dest,'x') as tar:
                for p in sorted(set(paths)):
                    if not p.is_file(): continue
                    info=tar.gettarinfo(str(p),arcname='assets/'+str(p.relative_to(ROOT))); info.uid=info.gid=0; info.uname=info.gname=''; info.mtime=0
                    with p.open('rb') as f: tar.addfile(info,f)
        record={'file':dest.name,'size_bytes':dest.stat().st_size,'md5':md5_file(dest)}
        records.append(record); print('packed',dest.name,record['size_bytes'],flush=True)
    json_new(ROOT.parent/'assets_archives.json',{'archives':records,'extract_to':'parent of assets directory','path_prefix':'assets/','total_size_bytes':sum(r['size_bytes'] for r in records),'manifest_md5':md5_file(ROOT/'manifest.json')})


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('mode',choices=['preview','full','package']); ap.add_argument('--workers',type=int,default=6); args=ap.parse_args()
    if not 1<=args.workers<=12: ap.error('--workers must be in 1..12')
    ROOT.mkdir(parents=True,exist_ok=True)
    if args.mode=='package': package()
    else: build(args.mode=='preview',args.workers)

if __name__=='__main__': main()
