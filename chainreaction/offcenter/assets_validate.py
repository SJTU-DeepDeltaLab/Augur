#!/usr/bin/env python3
"""Validation of the off-center assets: licences, sizes, coordinates, textures and archives."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import tarfile


def digest(p):
    h=hashlib.md5()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()


def main():
    from PIL import Image
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--assets',type=Path,default=Path(__file__).resolve().parents[2]/'data/offcenter_assets')
    ap.add_argument('--report',type=Path)
    ap.add_argument('--archives',action='store_true')
    args=ap.parse_args(); root=args.assets.resolve()
    m=json.loads((root/'manifest.json').read_text())
    counts={k:len(m[k]) for k in ['hdri','textures','props','looks']}
    assert counts['hdri']>=80 and counts['textures']>=30 and counts['props']>=150,counts
    assert len({x['id'] for k in counts for x in m[k]})==sum(counts.values())
    def safe(rel):
        p=(root/rel).resolve()
        assert p.is_relative_to(root) and p.is_file(),str(p)
        return p
    referenced=set()
    for key in counts:
        for x in m[key]:
            assert x['license'] in ['CC0-1.0','CC-BY-4.0'],x['id']
            assert x.get('source'),x['id']
            for rel in ([x['file']] if 'file' in x else [])+list(x.get('files',{}).values()):
                referenced.add(safe(rel))
    for x in m['hdri']:
        p=safe(x['file']); assert p.stat().st_size==x['size_bytes'] and digest(p)==x['md5']
        header=p.read_bytes()[:1000]
        dim=re.search(rb'-Y (\d+) \+X (\d+)',header); assert dim and int(dim[2])==2048,(x['id'],dim)
    for x in m['textures']:
        for channel,rel in x['files'].items():
            p=safe(rel); rec=x['checksums'][channel]
            assert p.stat().st_size==rec['size_bytes'] and digest(p)==rec['md5']
            assert max(Image.open(p).size)<=2048
    prop_vertices=0
    for x in m['props']:
        assert x['axis_up']=='Z' and x['unit']=='meter' and x['origin']=='bottom_center'
        assert x['native_scale_preserved'] is True
        p=safe(x['file']); vs=[]
        for line in p.read_text().splitlines():
            if line.startswith('v '): vs.append(tuple(map(float,line.split()[1:4])))
        prop_vertices+=len(vs)
        lo=[min(v[i] for v in vs) for i in range(3)]; hi=[max(v[i] for v in vs) for i in range(3)]
        sz=[hi[i]-lo[i] for i in range(3)]
        assert 0.03-1e-9<=max(sz)<=0.20+1e-9,(x['id'],sz)
        assert max(abs(sz[i]-x['size_xyz_m'][i]) for i in range(3))<2e-8
        assert abs(lo[2])<1e-8 and max(abs(lo[i]+hi[i]) for i in [0,1])<1e-8,(x['id'],lo,hi)
        assert max(Image.open(p.parent/'texture.png').size)<=2048
        assert 'map_Kd texture.png' in (p.parent/'model.mtl').read_text()
    archive_bytes=0
    if args.archives:
        idx=json.loads((root.parent/'assets_archives.json').read_text())
        members=set()
        for x in idx['archives']:
            p=root.parent/x['file']; archive_bytes+=p.stat().st_size
            assert p.stat().st_size==x['size_bytes'] and digest(p)==x['md5']
            with tarfile.open(p) as tar:
                for member in tar:
                    assert member.isfile() and member.name.startswith('assets/') and '..' not in Path(member.name).parts
                    assert member.name not in members,member.name
                    members.add(member.name)
        for p in referenced: assert 'assets/'+str(p.relative_to(root)) in members,str(p)
        assert archive_bytes<15_000_000_000
    actual_bytes=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    report={'passed':True,'counts':counts,'categories':dict(Counter(x['category'] for x in m['props'])),'hdri_categories':dict(Counter(x['category'] for x in m['hdri'])),'texture_kinds':dict(Counter(x['kind'] for x in m['textures'])),'model_vertices':prop_vertices,'asset_working_bytes':actual_bytes,'archive_bytes':archive_bytes,'working_plus_archive_bytes':actual_bytes+archive_bytes,'native_scale_preserved':True,'z_up_bottom_center':True,'max_texture_resolution':2048,'md5_verified':True}
    if args.report:
        with args.report.open('x') as f: json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
