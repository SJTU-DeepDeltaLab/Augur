"""Merge assembled data roots into one root (used to add the off-center delta to the multiview root).

merge_data(roots, out): concatenates the metadata.jsonl files byte-for-byte (first root first), links every file listed
in each row's `files`, combines splits/split_v3_id.json (train/val/test lists concatenated in root order), writes
splits/train_v2.txt and splits/val_v2.txt for the off-center rows, and concatenates mention_order.jsonl.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,os,shutil,sys
from collections import Counter
from pathlib import Path
REPO=Path(__file__).resolve().parents[2];sys.path.insert(0,str(REPO))


def load_rows(root):return [json.loads(s) for s in (Path(root)/'metadata.jsonl').read_text().splitlines()]


def merge_data(roots,out):
    """Merge assembled data roots (e.g. several delta roots, or an old root plus a complete delta); the metadata of the first
        root is kept as a byte-identical prefix.
    """
    from chainreaction.assemble import fs_utils as M
    roots=[Path(p) for p in roots];out=Path(out);allrows=[load_rows(p) for p in roots];sids=[r['sid'] for rows in allrows for r in rows]
    if len(sids)!=len(set(sids)):raise ValueError('duplicate sids across data roots')
    out.mkdir(parents=True,exist_ok=False);copied={}
    for root,rows in zip(roots,allrows):
        for row in rows:
            for rel in row['files'].values():
                rp=Path(rel)
                if rp.is_absolute() or '..' in rp.parts:raise ValueError('data path outside the root')
                src=(root/rp).resolve(strict=True)
                if rel in copied:
                    if src.stat().st_size!=copied[rel].stat().st_size:raise ValueError('conflicting relative data paths')
                    if not os.path.samefile(src,copied[rel]) and hashlib.sha256(src.read_bytes()).digest()!=hashlib.sha256(copied[rel].read_bytes()).digest():raise ValueError('conflicting contents for the same relative data path')
                else:M.link(src,out/rp);copied[rel]=src
    with (out/'metadata.jsonl').open('xb') as f:
        for root in roots:
            raw=(root/'metadata.jsonl').read_bytes();f.write(raw)
            if raw and not raw.endswith(b'\n'):f.write(b'\n')
    splits=[json.loads((p/'splits/split_v3_id.json').read_text()) for p in roots];combined=copy.deepcopy(splits[0]);combined['sids']={k:[sid for split in splits for sid in split['sids'].get(k,[])] for k in ['train','val','test']};combined['counts']={k:len(v) for k,v in combined['sids'].items()};combined['n_rows']=len(sids);tags={key for sp in splits for key in sp.get('tags',{})};combined['tags']={key:[sid for sp in splits for sid in sp.get('tags',{}).get(key,[])] for key in tags};(out/'splits').mkdir();(out/'splits/split_v3_id.json').write_text(json.dumps(combined,indent=2))
    for p in (roots[0]/'splits').glob('*.txt'):
        if p.name not in ['train_v2.txt','val_v2.txt']:M.link(p,out/'splits'/p.name)
    new={r['sid'] for rows in allrows for r in rows if r.get('v2')}
    for kind in ['train','val']:(out/'splits'/(kind+'_v2.txt')).write_text(''.join(s+'\n' for s in combined['sids'][kind] if s in new))
    with (out/'mention_order.jsonl').open('xb') as f:
        for root in roots:
            raw=(root/'mention_order.jsonl').read_bytes();f.write(raw)
            if raw and not raw.endswith(b'\n'):f.write(b'\n')
    record={'roots':[str(p.resolve()) for p in roots],'rows':len(sids),'new_rows':len(new),'counts':combined['counts'],'old_input_files_modified':False};M.write_json(out/'merge_data_receipt.json',record);return record


def main() -> int:
    ap = argparse.ArgumentParser(description="Merge assembled data roots (rows and files of the first root come first).")
    ap.add_argument("--roots", nargs="+", required=True, help="data roots, e.g. the multiview root then the off-center delta")
    ap.add_argument("--out", required=True, help="new data root (must not exist)")
    a = ap.parse_args()
    print(json.dumps(merge_data(a.roots, a.out), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
