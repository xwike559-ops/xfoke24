"""Archive dataset/ byte-for-byte, including directory entries. No source writes."""
import csv
import hashlib
import os
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

PROJECT=Path(__file__).resolve().parents[1]
SOURCE=PROJECT/'dataset'
HOME=PROJECT.parent/'FusionDataset'
ARCHIVE=HOME/'00_archive'/'dataset_before_v1.zip'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write_csv(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def check(ok,what):
    if not ok:
        raise RuntimeError(str(what))

def archive():
    items=sorted(SOURCE.rglob('*'))
    check(items and SOURCE.is_dir(),'Cannot find dataset')
    check(not any(p.is_symlink() or getattr(p.stat(),'st_file_attributes',0)&1024 for p in [SOURCE,*items]),'Unexpected link')
    files=[p for p in items if p.is_file()]
    names={p.relative_to(PROJECT).as_posix()+('/' if p.is_dir() else ''):p for p in [SOURCE,*items]}
    manifest=[{'path':p.relative_to(PROJECT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in files]
    check(not HOME.is_symlink(),'Invalid archive root')
    ARCHIVE.parent.mkdir(parents=True,exist_ok=True)
    if not ARCHIVE.exists():
        tmp=ARCHIVE.with_suffix('.partial')
        with ZipFile(tmp,'x',compression=ZIP_STORED) as z:
            for name,p in names.items():
                z.write(p,name)
    else:
        tmp=ARCHIVE
    with ZipFile(tmp) as z:
        check(z.testzip() is None and sorted(z.namelist())==sorted(names),'Archive inventory differs')
        for r in manifest:
            check(hashlib.sha256(z.read(r['path'])).hexdigest()==r['sha256'],r)
    if tmp!=ARCHIVE:
        tmp.rename(ARCHIVE)
    out=ARCHIVE.parent/'original_sha256.csv'
    if not out.exists():write_csv(out,manifest)
    with out.open(encoding='utf-8-sig') as f:
        check(list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in manifest],'Hash list differs')
    proof=ARCHIVE.with_suffix('.sha256')
    digest=sha(ARCHIVE)+'  '+ARCHIVE.name
    if not proof.exists():
        with proof.open('x',encoding='ascii') as f:f.write(digest+'\n')
    check(proof.read_text(encoding='ascii').strip()==digest,'Unexpected archive hash')
    print('Verified',len(files),'files,',len(names)-len(files),'directories,',sum(r['bytes'] for r in manifest),'bytes',digest)

if __name__=='__main__':
    archive()
