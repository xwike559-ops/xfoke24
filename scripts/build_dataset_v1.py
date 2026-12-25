"""Stage 9.1. Rebuild a scene-grouped development set without modifying dataset/."""
from archive_dataset_v1 import ARCHIVE, PROJECT, SOURCE, HOME, sha, check, archive, write_csv
from check_dataset_v1 import LOCK, MANIFESTS, SPLITS, records, source_digest, verify
import hashlib
import itertools
import json
import shutil
import re
import cv2
import numpy as np

SALT='MultiFusion-split-v1/20261225'
def read_bgr(p):
    x=cv2.imdecode(np.fromfile(p,dtype=np.uint8),cv2.IMREAD_COLOR)
    check(x is not None and x.ndim==3,p)
    return x

def norm(a):
    a=a.astype('float64').ravel()
    x=a-a.mean()
    check(np.linalg.norm(x)>0,'Constant image')
    return x/np.linalg.norm(x)

def inventory():
    rows=[]
    means=[]
    planes=[]
    pairs=[]
    hused=set()
    past=list((PROJECT/'experiments').rglob('manifest.json'))
    for p in past:
        hused.update(json.loads(p.read_text(encoding='utf-8-sig')).get('sha256',{}).values())
    for folder in ['History','train','val','test','val/tmp']:
        dirs=[d for d in (SOURCE/folder).iterdir() if d.is_dir() and re.fullmatch(r'pair[0-9]+',d.name)]
        for d in sorted(dirs,key=lambda p:int(p.name[4:])):
            files=sorted(p for p in d.iterdir() if p.is_file())
            for prefix in sorted({p.stem[:-1] for p in files}):
                ab=[next(p for p in files if p.stem==prefix+s) for s in 'AB']
                a,b=[read_bgr(p) for p in ab]
                check(a.shape==b.shape,d)
                h,w=a.shape[:2]
                g=[cv2.resize(cv2.imdecode(np.fromfile(p,dtype=np.uint8),0),(64,64),interpolation=cv2.INTER_AREA).astype(float) for p in ab]
                means.append(norm(g[0]+g[1]))
                planes.append([norm(x) for x in g])
                pairs.append(ab)
                r=dict(folder=folder,id=int(d.name[4:]),prefix=prefix,width=w,height=h)
                for label,p,img in zip('AB',ab,(a,b)):
                    r[label]=p.relative_to(PROJECT).as_posix()
                    r['sha_'+label]=sha(p)
                    r['pixels_'+label]=hashlib.sha256(img.tobytes()).hexdigest()
                    r['past_hash_'+label]=int(r['sha_'+label] in hused)
                check(r['pixels_A']!=r['pixels_B'],d)
                rows.append(r)
    check(len(rows)==369 and sum(r['folder']=='History' for r in rows)==180,'Original inventory changed')
    print('Inventory',len(rows),'pairs, previous manifests',len(past))
    return rows,np.stack(means),np.stack(planes),pairs,len(past)

def screen(rows,means,planes):
    views=means.reshape(-1,64,64)
    corr=means@means.T
    aug=np.maximum.reduce([means@np.ascontiguousarray(op(np.rot90(views,k,axes=(1,2)))).reshape(len(rows),-1).T for op in (lambda x:x,lambda x:x[:,:,::-1]) for k in range(4)])
    single=(planes.reshape(2*len(rows),-1)@planes.reshape(2*len(rows),-1).T).reshape(len(rows),2,len(rows),2).max(axis=(1,3))
    idx=[i for i,r in enumerate(rows) if r['folder']=='History']
    check([rows[i]['id'] for i in idx]==list(range(21,201)), 'Unexpected History numbering')
    check(len({r['pixels_'+s] for r in rows[:180] for s in 'AB'})==360, 'Duplicate History pixels')
    check(all(r['width']==r['height']==520 for r in rows[:180]),'History size changed')
    groups=[]
    for i,j in zip(idx[::2],idx[1::2]):
        a,b=rows[i],rows[j]
        check(a['id']%2==1 and b['id']==a['id']+1 and corr[i,j]>.98,('Check variants',a['id'],b['id']))
        check(sum(aug[i,idx]>.98)==2 and sum(aug[j,idx]>.98)==2,('Extra relatives',a['id']))
        key='H%03d'%a['id']
        cross=[k for k in range(len(rows)) if k not in idx]
        outside=float(aug[[i,j]][:,cross].max())
        seen=any(r['past_hash_A'] or r['past_hash_B'] for r in (a,b))
        # Conservative grouping. Keep all early pairs in train because of their historical use.
        if seen and not LOCK.exists():
            check(a['id']<=100, 'Review additional historical exposure before freezing')
        exposed=a['id']<=100 or outside>.98 or single[[i,j]][:,cross].max()>.98
        groups.append(dict(scene=key,pair1=a['id'],pair2=b['id'],rho=round(float(corr[i,j]),7),
            max_to_legacy=round(outside,7),train_only=int(exposed)))
        for k in [i,j]:
            rows[k].update(scene=key,closest_history='',rho_history='')
    pool=sorted((g['scene'] for g in groups if not g['train_only']),key=lambda s:hashlib.sha256((SALT+s).encode()).digest())
    check(len(pool)==50,('Review unexpected candidate pool',len(pool)))
    for g in groups:
        g['split']='candidate' if g['scene'] in pool[:20] else 'validation' if g['scene'] in pool[20:30] else 'train'
    partition={g['scene']:g['split'] for g in groups}
    for i,r in enumerate(rows):
        if i in idx:
            r['split']=partition[r['scene']]
            continue
        j=max(idx,key=lambda k:aug[i,k])
        r['closest_history']=rows[j]['scene']
        r['rho_history']=round(float(aug[i,j]),7)
        r['scene']=rows[j]['scene'] if aug[i,j]>.98 else 'unresolved'
        r['split']='legacy_only'
    match=[]
    for i,j in itertools.combinations(range(len(rows)),2):
        a,b=rows[i],rows[j]
        pix=bool({a['pixels_A'],a['pixels_B']}&{b['pixels_A'],b['pixels_B']})
        if pix or aug[i,j]>.98 or single[i,j]>.98:
            if i in idx and j in idx and a['scene']!=b['scene']:
                raise RuntimeError(('Review additional match',a['id'],b['id']))
            match.append(dict(left=a['A'],right=b['A'],common_image=int(pix),corr=round(corr[i,j],7),
                max_flip_rotate=round(aug[i,j],7),individual=round(single[i,j],7)))
    print('Grouped',len(groups),'min rho',min(g['rho'] for g in groups),'matches',len(match))
    return groups,match

def local_review(pairs,rows):
    # Look for crops and shared patches with ORB, using an A/B symmetric feature image.
    orb=cv2.ORB_create(nfeatures=500,fastThreshold=12)
    keys=[]
    descriptors=[]
    for a,b in pairs:
        g=cv2.cvtColor(cv2.addWeighted(read_bgr(a),.5,read_bgr(b),.5,0),cv2.COLOR_BGR2GRAY)
        kp,desc=orb.detectAndCompute(g,None)
        keys.append(np.asarray([x.pt for x in kp]))
        descriptors.append(desc)
    matcher=cv2.BFMatcher(cv2.NORM_HAMMING)
    flagged=[]
    n=0
    for i,j in itertools.combinations(range(len(rows)),2):
        if rows[i]['folder']!='History':continue
        if rows[j]['folder']!='History' and rows[i]['split']=='train':continue
        if rows[i]['scene']==rows[j]['scene']:continue
        n+=1
        if descriptors[i] is None or descriptors[j] is None or len(descriptors[j])<2:continue
        good=[x for x,y in matcher.knnMatch(descriptors[i],descriptors[j],k=2) if x.distance<.72*y.distance]
        if len(good)<12:continue
        # Require distinct destination features to reject many-to-one matches on edges.
        mutual=[m for m in good if m.queryIdx==matcher.match(descriptors[j][m.trainIdx:m.trainIdx+1],descriptors[i])[0].trainIdx]
        if len(mutual)<12:continue
        good=mutual
        a=np.float32([keys[i][m.queryIdx] for m in good])
        b=np.float32([keys[j][m.trainIdx] for m in good])
        _,mask=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=3.)
        if mask is not None and int(mask.sum())>=10:
            flagged.append((rows[i]['scene'],rows[j]['scene'],int(mask.sum())))
    print('Cross-scene ORB comparisons',n,'possible partial overlap',flagged)
    check(not flagged,('Manual review needed',flagged))
    return n


def write_json(path, data):
    with path.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write('\n')


def build():
    cv2.setNumThreads(3)
    archive()
    stage = HOME / '.build_v1'
    dest = ['02_audit', *[v.split('/')[0] for v in SPLITS.values()], MANIFESTS]
    if all((HOME / d).is_dir() for d in dest) and LOCK.exists():
        verify()
        return
    check(not stage.exists() and not any((HOME / d).exists() for d in dest),
          'Review partial build. No files overwritten.')
    rows, means, planes, pairs, runs = inventory()
    groups, matches = screen(rows, means, planes)
    comparisons = local_review(pairs, rows)
    stage.mkdir()
    audit = stage / '02_audit'
    write_csv(audit / 'inventory.csv', rows)
    write_csv(audit / 'related_pairs.csv', matches)
    folder = stage / MANIFESTS
    write_csv(folder / 'scenes.csv', groups)
    for split, path in SPLITS.items():
        data = []
        for r in rows:
            if r['split'] != split:
                continue
            i = r['id']
            d = stage / path / f'pair{i}'
            d.mkdir(parents=True)
            entry = dict(scene=r['scene'], pair=i, split=split, width=r['width'], height=r['height'])
            for side in 'AB':
                src = PROJECT / r[side]
                target = d / (side + '.jpg')
                shutil.copyfile(src, target)
                entry[side] = target.relative_to(stage).as_posix()
                entry['source_' + side] = r[side]
                entry['sha_' + side] = r['sha_' + side]
            data.append(entry)
        write_csv(folder / (split + '.csv'), data)
    original = records(ARCHIVE.parent / 'original_sha256.csv')
    lock = dict(version=1, test_status='candidate_only', salt=SALT,
                scenes={s: [g['scene'] for g in groups if g['split'] == s] for s in SPLITS},
                source_tree_sha256=source_digest(original),
                manifest_sha256={p.name: sha(p) for p in sorted(folder.glob('*.csv'))})
    if LOCK.exists():
        check(json.loads(LOCK.read_text(encoding='utf-8-sig')) == lock, 'Frozen v1 mismatch')
    protocol = dict(**lock, archive_sha256=sha(ARCHIVE), audit_sha256={p.name:sha(p) for p in audit.glob('*.csv')},
                    previous_manifests=runs, inventory_pairs=len(rows), similarity_flags=len(matches),
                    orb_comparisons=comparisons, orb_flags=0, opencv=cv2.__version__, numpy=np.__version__,
                    scope='Synthetic only. Original IDs, blur method and early exposure pending.',
                    directories=SPLITS, active=['train','validation'], train_only='pair21..pair100',
                    rule='Group consecutive odd/even after screening. SHA256(salt + scene) ascending on 50 remaining groups. First 20 held back, next 10 validation, remaining 20 training.')
    write_json(folder / 'protocol.json', protocol)
    verify(stage, lock)
    for name in dest:
        (stage / name).rename(HOME / name)
    stage.rmdir()  # Empty staging directory only. Originals were never moved.
    if not LOCK.exists():
        write_json(LOCK, lock)
    verify()
    print('Built', HOME, 'with frozen split', LOCK)


if __name__ == '__main__':
    build()
