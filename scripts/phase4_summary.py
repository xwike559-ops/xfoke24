"""Phase 3 paired analysis and independent audit of all stored image scores."""
from pathlib import Path
import argparse
import sys
import json
import pandas as pd
import numpy as np
from PIL import Image
import cv2
from phase4_train import MODES,REUSE,PREVIOUS, BASE,SCREEN,ROOT,SEEDS,GROUPS,CONTRASTS,read,digest,verify
sys.path.insert(0,str(BASE/'.metric-work'))
from edge_quality import edge_scores

MEASURES=['Qabf','Nabf','VIF','MI','SSIM_src','MS_SSIM_src','EN','SF','AG','swap_mae',
          'mask_swap_mae','mask_tv','mask_ambiguity']
GATES=['prior_mean','prior_std','prior_p95','q1','q2','gate_sum','gap','sum_error','both_low','both_high','spatial_std',
       'gate_swap','base_rms','update_rms','relative_update']


def require(condition,msg):
    if not condition:
        raise ValueError(msg)


def csv(path,df):
    df.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.12g')


def source(path):
    x=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_COLOR)
    return cv2.cvtColor(cv2.resize(x,(256,256),interpolation=cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB)


def recompute(row,folder,pairs):
    folder=folder/row['pair']
    a,b=pairs[row['pair']]
    with Image.open(folder/'fused.png') as im:
        f=np.asarray(im)
    require(f.shape==a.shape==b.shape==(256,256,3),'Unexpected image shape')
    gray=[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY).astype('float64') for x in (a,b,f)]
    q,n=edge_scores(*gray)
    require(abs(q-row['Qabf'])<1e-10 and abs(n-row['Nabf'])<1e-10,'Image/metric mismatch')
    missing=any(np.ptp(gray[-1]-x)==0 for x in gray[:2])
    require(missing==(row['SCD'] is None),'Undefined SCD')
    with Image.open(folder/'mask.png') as im:
        mask=np.asarray(im,dtype=float)/255.
    require(mask.shape==(256,256),'Mask shape')
    err=abs(f.astype(float)-(mask[...,None]*a+(1-mask[...,None])*b)).max()
    require(err<=1.01,'Mask does not reconstruct RGB within rounding tolerance')
    if row['method'] in GROUPS:
        for gate in ('q1','q2'):
            with Image.open(folder/(gate+'.png')) as im:
                gate_map=np.asarray(im,dtype=float)/255
            require(gate_map.shape==(32,32) and abs(gate_map.mean()-row[gate])<.002,'Gate mismatch')
    if row['method']=='I0':
        require(not (folder/'prior.png').exists(),'I0 must have no prior')
    else:
        require(row['prior_max_error']<1e-5,'Prior construction mismatch')
        with Image.open(folder/'prior.png') as im:
            pmap=np.asarray(im,dtype=float)/255
        require(pmap.shape==(256,256) and abs(pmap.mean()-row['prior_mean'])<.002,'Saved prior mismatch')
    return dict(copy='A' if np.array_equal(a,f) else ('B' if np.array_equal(b,f) else '-'),
                missing_SCD=missing,mask_mean=mask.mean(),max_rgb_rounding_error=err)


def summarize(folder,frame,seeds):
    folder.mkdir(exist_ok=True,parents=True)
    cols=MEASURES+GATES
    csv(folder/'per_pair.csv',frame)
    regions=frame.groupby(['seed','scene','method'])[cols].mean().reset_index()
    require(len(regions)==len(seeds)*4*frame.scene.nunique(),'Missing group')
    csv(folder/'per_scene.csv',regions)
    by=regions.groupby(['seed','method'])[cols].mean().reset_index()
    csv(folder/'by_seed.csv',by)
    csv(folder/'summary.csv',by.groupby('method')[cols].mean().reset_index())
    csv(folder/'std_across_seeds.csv',by.groupby('method')[cols].std().reset_index())
    effects=[]
    for (seed,scene),part in regions.groupby(['seed','scene']):
        x=part.set_index('method').loc[list(GROUPS),MEASURES].to_numpy()
        require(np.isfinite(x).all(),'Incomplete metric row')
        for name,w in CONTRASTS.items():
            effects.append(dict(seed=seed,scene=scene,contrast=name,**dict(zip(MEASURES,np.array(w)@x))))
    ef=pd.DataFrame(effects)
    csv(folder/'paired_effects.csv',ef)
    bs=ef.groupby(['seed','contrast'],sort=False)[MEASURES].mean().reset_index()
    csv(folder/'effects_by_seed.csv',bs)
    scene=ef.groupby(['scene','contrast'],sort=False)[MEASURES].mean().reset_index()
    csv(folder/'scene_effects.csv',scene)
    n=frame.scene.nunique()
    draws=np.random.default_rng(45).integers(0,n,(10000,n))
    notes=[]
    for name,g in bs.groupby('contrast',sort=False):
        q=scene[scene.contrast==name].Qabf.to_numpy()
        note=dict(contrast=name,**g[MEASURES].mean().to_dict(),q_sd=g.Qabf.std(),
            positive_seeds=int((g.Qabf>0).sum()),scene_wins=int((q>0).sum()),scene_losses=int((q<0).sum()),
            median=float(np.median(q)))
        if n>=10:
            note['low'],note['high']=np.quantile(q[draws].mean(1),[.025,.975])
        notes.append(note)
    csv(folder/'effects.csv',pd.DataFrame(notes))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--first',type=int,choices=(1,2,3),default=3)
    a=p.parse_args()
    root=a.root.resolve()
    seeds=SEEDS[:a.first]
    out=root/('report' if a.first==3 else 'preview'+str(a.first))
    out.mkdir(exist_ok=True,parents=True)
    plan=read(root/'plan.json')
    require(plan['contrast_vectors']==CONTRASTS and plan['groups']==GROUPS,'Design changed')
    ev=read(root/'evaluation.json')
    require(ev['plan']==digest(root/'plan.json') and ev['code_sha']==digest(BASE/'scripts/phase4_eval.py'),'Changed evaluator')
    require(all(digest(BASE/p)==h for p,h in plan['extra_hash'].items()),'Extra source changed')
    require(all(digest(SCREEN/'data'/p)==h for p,h in read(root/'split.json')['canonical_files'].items()),'Primary source changed')
    sources={}
    for i in [*range(1,16),*range(21,29)]:
        base=SCREEN/'data/val' if i<=15 else BASE/'dataset/val/tmp'
        pair=f'pair{i}'
        sources[pair]=[source(base/pair/n) for n in ['A.jpg','B.jpg']]
    entries=[]
    checkpoints=[]
    training=[]
    for seed in seeds:
        runs={tag:root/path for tag,path in read(root/f's{seed}/runs.json').items()}
        require(set(runs)==set(GROUPS),'Wrong runs')
        verify(runs,seed)
        for tag,run in runs.items():
            curve=pd.read_csv(run/'logs/epochs.csv')
            require(list(curve.epoch)==list(range(1,9)) and not curve.skipped.sum() and curve.steps.iloc[-1]==344,'Epoch check')
            training.append(curve.assign(seed=seed,method=tag))
            for selection,file in [('last','swin_fusion_final.pth'),('best','best.pth')]:
                loc=root/selection/f's{seed}'/tag
                rec=read(loc/'record.json')
                st=rec['stats']
                epoch=8 if selection=='last' else int(curve.loc[curve.val_loss.idxmin(),'epoch'])
                require(st['epoch']==epoch and st['steps']==344 and st['deeplab_verified']==0 and st['mode']==MODES[tag] and st['window_calls']==16*len(rec['records']),'Wrong checkpoint')
                require(st['weight_sha256']==digest(run/'checkpoints'/file),'Weight hash mismatch')
                checkpoints.append(dict(selection=selection,**st))
                if tag in REUSE:
                    old=read(PREVIOUS/selection/f's{seed}'/REUSE[tag]/'record.json')
                    require(st['weight_sha256']==old['stats']['weight_sha256'],'Reference hash changed')
                    for new,orig in zip(rec['records'],old['records'],strict=True):
                        require(new['pair']==orig['pair'] and max(abs(new[k]-orig[k]) for k in MEASURES)<1e-6,'Reference score mismatch')
                for row in rec['records']:
                    require(row['seed']==seed and row['method']==tag,'Row identity')
                    checks=recompute(row,loc,sources)
                    entries.append(dict(selection=selection,**row,**checks))
    df=pd.DataFrame(entries)
    require(not df.duplicated(['seed','method','selection','pair']).any(),'Repeated entry')
    for (_,_,pair),subset in df[df.method!='I0'].groupby(['selection','seed','pair']):
        require(len(subset)==3 and subset.prior_mean.max()-subset.prior_mean.min()<1.e-7,'Prior mismatch')
        require(len({digest(root/r.selection/f's{r.seed}'/r.method/pair/'prior.png') for r in subset.itertuples()})==1,'Prior maps differ')
    csv(out/'runs.csv',pd.DataFrame(checkpoints))
    csv(out/'training.csv',pd.concat(training,ignore_index=True))
    csv(out/'audit.csv',df[['selection','seed','method','pair','scene','split','copy','missing_SCD','mask_mean','max_rgb_rounding_error']])
    for name,choice,split,count in [('last','last','main',15),('best','best','main',15),('extra','last','extra',8)]:
        data=df[(df.selection==choice)&(df.split==split)]
        require(len(data)==count*len(seeds)*4 and data.pair.nunique()==count,'Incomplete dataset')
        summarize(out/name,data,seeds)
        print(name,len(data),'exact RGB copies',len(data[data['copy']!='-']),'missing SCD',data.missing_SCD.sum())
    if a.first==3:
        from phase4_budget import budget
        budget(out)
        affected=set(df[(df['copy']!='-') & (df.selection=='last') & (df.split=='main')].scene)
        rows=[]
        for choice in ('last','best'):
            frame=pd.read_csv(out/choice/'paired_effects.csv')
            for name,part in frame.groupby('contrast'):
                scenes=part.groupby('scene').Qabf.mean()
                retained=scenes[~scenes.index.isin(affected)]
                seedmeans=part.groupby('seed').Qabf.mean()
                omit=(seedmeans.sum()-seedmeans)/2
                rows.append(dict(selection=choice,contrast=name,full=scenes.mean(),excluded=' '.join(sorted(affected)),remain=len(retained),
                        remaining_Q=retained.mean(),leave_one_seed_low=omit.min(),leave_one_seed_high=omit.max()))
        csv(out/'sensitivity.csv',pd.DataFrame(rows))
    print('Audited',len(entries),'images. Number of seeds',len(seeds),'folder',out)

if __name__=='__main__':
    main()
