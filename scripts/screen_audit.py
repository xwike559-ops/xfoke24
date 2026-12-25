"""Independent checks of the paired screen and diagnostics for nearly single-source outputs."""
from pathlib import Path
import argparse
import json
from PIL import Image
import cv2
import numpy as np
import pandas as pd
import sys
from screen_fcgca import DEFAULT,BASE,SEEDS,GROUPS,read,digest,verify
sys.path.insert(0,str(BASE/'.metric-work'))
from edge_quality import edge_scores

def check(ok,what):
    if not ok:
        raise ValueError(what)

def img(file):
    with Image.open(file) as x:
        return np.array(x)

def audit(root,selection):
    folder=root/'validation'/selection
    df=pd.read_csv(folder/'per_pair.csv')
    curves=pd.read_csv(folder/'training.csv')
    runs=pd.read_csv(folder/'runs.csv')
    expected={(s,f,'pair'+str(i)) for s in SEEDS for f in GROUPS for i in range(1,16)}
    check(len(df)==270 and expected==set(zip(df.seed,df.method,df.pair)),'Wrong pairs')
    check(len(curves)==144 and len(runs)==18,'Wrong training count')
    check((curves.skipped==0).all() and (runs.steps==344).all(),'Missed updates')
    check((runs.deeplab_verified==370).all(),'Wrong DeepLab weights')
    check(df.drop(columns=['SCD']).loc[:,['Qabf','Nabf','MI','VIF','swap_mae']].notna().all().all(),'Missing primary metric')
    for row in runs.itertuples():
        g=curves[(curves.seed==row.seed)&(curves.method==row.method)]
        target=8 if selection=='last' else int(g.loc[g.val_loss.idxmin(),'epoch'])
        check(row.epoch==target and list(g.epoch)==list(range(1,9)),'Wrong checkpoint epoch')
    checks=[]
    for r in df.itertuples():
        base=folder/f's{r.seed}'
        p=base/r.method/r.pair
        a,b=[img(base/'F0'/r.pair/f'source{k}.png') for k in ['A','B']]
        f=img(p/'fused.png')
        w=img(p/'mask.png')
        check(f.shape==a.shape==b.shape==(256,256,3) and w.shape==(256,256),'Wrong resolution')
        gray=[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY).astype('float64') for x in (a,b,f)]
        q,n=edge_scores(*gray)
        check(abs(q-r.Qabf)<1.e-9 and abs(n-r.Nabf)<1.e-10,'Metric mismatch')
        ca,cb=np.array_equal(a,f),np.array_equal(b,f)
        undefined=any(np.ptp(gray[2]-g)==0 for g in gray[:2])
        check(pd.isna(r.SCD)==undefined,'SCD missing without a reason')
        if r.method!='F0':
            u,v=[img(p/f'q{k}.png').astype(float)/255 for k in [1,2]]
            check(u.shape==v.shape==(32,32),'Gate dimensions')
            check(abs(u.mean()-r.q1)<.002 and abs(v.mean()-r.q2)<.002,'Saved gate mean')
            if r.method in ('F2','F4','F5'):
                check(r.sum_error<2.e-7,'Gates do not add up')
        checks.append(dict(selection=selection,seed=r.seed,method=r.method,pair=r.pair,
            Qabf=q,Nabf=n,copy_of='A' if ca else 'B' if cb else '-',undefined_SCD=undefined,
            mask_mean=w.mean()/255,mask_min=w.min()/255,mask_max=w.max()/255,
            mae_A=np.abs(a.astype(float)-f).mean()/255,mae_B=np.abs(b.astype(float)-f).mean()/255,
            swap_mae=r.swap_mae))
    by=pd.read_csv(folder/'effects_by_seed.csv')
    for row in by.itertuples():
        if '-' not in row.contrast:
            continue
        a,b=row.contrast.split('-')
        g=df[df.seed==row.seed]
        for key in ['Qabf','Nabf','VIF','MI']:
            d=g.loc[g.method==a,key].mean()-g.loc[g.method==b,key].mean()
            check(abs(getattr(row,key)-d)<1.e-8,'Paired delta error')
    return pd.DataFrame(checks)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=DEFAULT)
    root=parser.parse_args().root.resolve()
    out=root/'report'
    out.mkdir(exist_ok=True)
    for seed in SEEDS:
        runs={k:root/p for k,p in read(root/f's{seed}/runs.json').items()}
        check(set(runs)==set(GROUPS),'Incomplete run index')
        verify(runs,seed)
    check(len(set(read(root/'split.json')['canonical_files'].values()))==200,'Duplicate image files')
    df=pd.concat([audit(root,s) for s in ['last','best']],ignore_index=True)
    df.to_csv(out/'output_audit.csv',encoding='utf-8-sig',index=False)
    copies=df[df.copy_of!='-']
    print('Checked 540 edges and 18 training runs. Exact RGB copies:')
    print(copies[['selection','seed','method','pair','copy_of','swap_mae']].to_string(index=False))
    print(df.groupby(['selection','method']).undefined_SCD.sum().to_string())
    print('Done')


if __name__=='__main__':
    main()
