"""Phase 8 paired analysis and independent audit of all stored image scores."""
from pathlib import Path
import argparse
import sys
import json
import pandas as pd
import numpy as np
from PIL import Image
import cv2
from phase8_train import MODES,WEIGHTS,checkpoint,PREVIOUS, BASE,SCREEN,ROOT,SEEDS,GROUPS,CONTRASTS,read,digest,verify
sys.path.insert(0,str(BASE/'.metric-work'))
from edge_quality import edge_scores

MEASURES=['Qabf','Nabf','VIF','MI','SSIM_src','MS_SSIM_src','EN','SF','AG','swap_mae',
          'mask_swap_mae','mask_tv','mask_ambiguity']
GATES=['prior_mean','prior_std','prior_p95','q1','q2','gate_sum','gap','sum_error','both_low','both_high','spatial_std',
       'gate_swap','base_rms','update_rms','relative_update','boundary_mean']
GATES += [f'dec{level}_'+k for level in [3,2,1] for k in ['g','bg','b','bg_std','b_std','ratio','spatial_ratio']]
ORIGINAL=MEASURES.copy()
MEASURES+=['q_highB','q_rest','mid_fraction','flip_rate','flat_tv','tiny_fraction','hard_changes','swap_Q','swap_Q_delta','mean_w']


def require(condition,msg):
    if not condition:
        raise ValueError(msg)


def csv(path,df):
    df.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.12g')


def source(path):
    x=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_COLOR)
    return cv2.cvtColor(cv2.resize(x,(256,256),interpolation=cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB)


def local_quality(gray,upper):
    """Same edge transfer terms, stratified by the source-only upper decile of B."""
    from scipy.special import expit
    from edge_quality import _gradient
    gf,af=_gradient(gray[-1])
    quality=weight=0.
    for image in gray[:2]:
        g,angle=_gradient(image)
        strength=np.minimum(g,gf)/np.maximum(np.maximum(g,gf),1e-12)
        orientation=np.abs((angle-af)%np.pi-np.pi/2)*(2/np.pi)
        q=.9994*expit(15*(strength-.5))*.9879*expit(22*(orientation-.8))
        quality+=q*g
        weight+=g
    inside=np.zeros_like(upper)
    inside[1:-1,1:-1]=True
    def measure(mask):return quality[mask].sum()/weight[mask].sum()
    return dict(q_highB=measure(upper),q_rest=measure(inside&~upper)),quality.sum()/weight.sum()


def source_mask(a,b):
    import torch
    from src.models.hybrid_fusion_net import SemanticPriorM,HybridFusionNet
    def grad(x):
        return HybridFusionNet._image_grad_mag(SemanticPriorM._to_gray(torch.from_numpy(x.copy()).permute(2,0,1).float().unsqueeze(0)/255))
    cue=HybridFusionNet._normalize_map((grad(a)-grad(b)).abs()).squeeze().numpy()
    inner=cue[1:-1,1:-1]
    mask=np.zeros_like(cue,dtype=bool)
    ids=np.argsort(-inner.ravel(),kind='stable')[:round(inner.size*.10)]
    mask[1:-1,1:-1]=np.isin(np.arange(inner.size),ids).reshape(inner.shape)
    return cue,mask


def recompute(row,folder,pairs):
    folder=folder/row['pair']
    a,b,cue,upper=pairs[row['pair']]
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
    require(row['prior_max_error']<1e-5,'Prior construction mismatch')
    with Image.open(folder/'prior.png') as im:
        pmap=np.asarray(im,dtype=float)/255
    require(pmap.shape==(256,256) and abs(pmap.mean()-row['prior_mean'])<.002,'Saved prior mismatch')
    with Image.open(folder/'B.png') as im:
        b8=np.asarray(im,dtype=float)/255
    require(np.max(np.abs(b8-cue))<=.002,'Reference B differs from source recomputation')
    tag=row['method']
    for level,sz in [(3,64),(2,128),(1,256)]:
        name=f'dec{level}_'
        maps={}
        for key in ['b','g','bg']:
            with Image.open(folder/(name+key+'.png')) as im:
                value=np.asarray(im,dtype=float)/255
            require(value.shape==(sz,sz) and abs(value.mean()-row[name+key])<.002,'Gate/metadata discrepancy')
            maps[key]=value
        require(np.max(np.abs(maps['bg']-maps['b']*maps['g']))<.006,'Gate product')
        import torch
        ref=torch.nn.functional.interpolate(torch.from_numpy(cue)[None,None],size=(sz,sz),mode='bilinear',align_corners=False)[0,0].numpy()
        require(abs(ref-maps['b']).max()<.002 and abs(ref.std()-row[name+'b_std'])<1e-6,'Incorrect cue')
    regions,full=local_quality(gray,upper)
    require(abs(full-q)<1.e-10,'Local score consistency')
    with Image.open(folder/'mask_swap.png') as im: rev=np.asarray(im,dtype=float)/255
    with Image.open(folder/'fused_swap.png') as im: rf=np.asarray(im)
    e_rev=abs(rf.astype(float)-(rev[...,None]*b+(1-rev[...,None])*a)).max()
    require(e_rev<=1.01,'Reverse RGB mismatch')
    require(abs(mask.mean()-row['mean_w'])<.002 and abs(rev.mean()-row['reverse_mean_w'])<.002,'W mean')
    require(abs(abs(mask+rev-1).mean()-row['mask_swap_mae'])<.004,'W swap')
    require(abs(abs(rf.astype(float)-f).mean()/255-row['swap_mae'])<.004,'RGB swap')
    require(abs((mask*(1-mask)).mean()-row['mask_ambiguity'])<.002,'W ambiguity')
    require(abs(sum(abs(np.diff(mask,axis=k)).mean() for k in [0,1])-row['mask_tv'])<.008,'W TV')
    qrev,_=edge_scores(gray[1],gray[0],cv2.cvtColor(rf,cv2.COLOR_RGB2GRAY).astype(float))
    # Exploratory structural diagnostics. Bottom quartile of source-only local texture.
    smooth=np.maximum(*[cv2.GaussianBlur(im**2,(7,7),1.5)-cv2.GaussianBlur(im,(7,7),1.5)**2 for im in gray[:2]])
    flat=smooth<=np.percentile(smooth[1:-1,1:-1],25)
    flat[[0,-1],:]=False
    flat[:,[0,-1]]=False
    ftv=0.
    hard=mask>=.5
    for ax in [0,1]:
        both=flat&np.roll(flat,1,axis=ax)
        ftv+=abs(mask-np.roll(mask,1,axis=ax))[both].mean()
    changes=sum(np.diff(hard,axis=k).mean() for k in [0,1])
    tiny=0
    for area in (hard,~hard):
        _,_,stats,_=cv2.connectedComponentsWithStats(area.astype('uint8'),connectivity=8)
        sizes=stats[1:,cv2.CC_STAT_AREA]
        tiny+=int(sizes[sizes<=16].sum())
    return dict(**regions,swap_Q=qrev,swap_Q_delta=qrev-q,flat_tv=ftv,tiny_fraction=tiny/mask.size,hard_changes=changes,
                reverse_copy='B' if np.array_equal(b,rf) else ('A' if np.array_equal(a,rf) else '-'),
                reverse_err=e_rev,copy='A' if np.array_equal(a,f) else ('B' if np.array_equal(b,f) else '-'),
                missing_SCD=missing,mask_mean=mask.mean(),max_rgb_rounding_error=err)


def summarize(folder,frame,seeds):
    folder.mkdir(exist_ok=True,parents=True)
    cols=MEASURES+GATES
    csv(folder/'per_pair.csv',frame)
    regions=frame.groupby(['seed','scene','method'])[cols].mean().reset_index()
    require(len(regions)==len(seeds)*len(GROUPS)*frame.scene.nunique(),'Missing group')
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


def budget(out):
    frames=[]
    seen=set()
    for i,name in enumerate(['fcgca_screen_256','fcgca_bgda_phase2','prior_ablation_256','injection_ablation_256','residual_ablation_256','bgda_ablation_256','bgda_refine_256','b2_spatial_256','mask_loss_256'],1):
     base=BASE/'experiments'/name
     for s in sorted(base.glob('s*/runs.json')):
      for k,v in json.loads(s.read_text(encoding='utf8')).items():
       run=(base/v).resolve()
       if run in seen:continue
       seen.add(run)
       m=json.loads((run/'run_meta.json').read_text(encoding='utf8'))
       args=m['args']
       c=pd.read_csv(run/'logs/epochs.csv')
       frames.append(dict(stage=(i-1 if i>=7 else i),seed=args['seed'],group=k,size=args['img_size'],batch=args['batch_size'],epochs=len(c),steps=c.steps.iloc[-1],amp=args['amp'],best=int(c.val_loss.idxmin())+1,min_val=c.val_loss.min(),end_val=c.val_loss.iloc[-1],train1=c.train_loss.iloc[0],train8=c.train_loss.iloc[-1],skips=c.skipped.sum()))
    f=pd.DataFrame(frames)
    
    assert list(f.groupby('stage').size())==[18,12,9,6,9,21,9,12]
    assert (f.epochs==8).all() and (f.steps==344).all() and f.skips.sum()==0
    f.to_csv(out/'unique_training_budget.csv',index=False,encoding="utf-8-sig")
    print(pd.crosstab(f.stage,f.best))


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
    require(plan['modes']==MODES and plan['trainer_sha256']==digest(BASE/'scripts/phase8_train.py') and plan['contrast_vectors']==CONTRASTS and plan['groups']==GROUPS,'Design changed')
    require(plan['weights']=={k:list(v) for k,v in WEIGHTS.items()},'Regularizer coefficients')
    ev=read(root/'evaluation.json')
    require(ev['adapter_sha']==digest(BASE/'scripts/phase8_run.py'),'Adapter changed')
    require(ev['plan']==digest(root/'plan.json') and ev['code_sha']==digest(BASE/'scripts/phase8_eval.py'),'Changed evaluator')
    require(all(digest(BASE/p)==h for p,h in plan['extra_hash'].items()),'Extra source changed')
    require(all(digest(SCREEN/'data'/p)==h for p,h in read(root/'split.json')['canonical_files'].items()),'Primary source changed')
    import torch
    torch.set_num_threads(2)
    sources={}
    for i in [*range(1,16),*range(21,29)]:
        base=SCREEN/'data/val' if i<=15 else BASE/'dataset/val/tmp'
        pair=f'pair{i}'
        sources[pair]=[source(base/pair/n) for n in ['A.jpg','B.jpg']]
        sources[pair].extend(source_mask(*sources[pair]))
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
            curve['common_val']=2*curve.val_detail+.5*curve.val_ssim
            curve['common_train']=2*curve.train_detail+.5*curve.train_ssim
            with torch.no_grad():
                def matching(path1,path2):
                    x,y=[torch.load(f,map_location='cpu',weights_only=True) for f in (path1,path2)]
                    return x.keys()==y.keys() and all(torch.equal(x[k],y[k]) for k in x)
                require(matching(checkpoint(run,'last'),run/'checkpoints/epoch_08.pth'),'Final mismatch')
                require(matching(run/'checkpoints/best.pth',run/'checkpoints'/('epoch_%02d.pth'%(1+curve.val_loss.idxmin()))),'Native best epoch mismatch')
            training.append(curve.assign(seed=seed,method=tag))
            for selection in ('last','common'):
                loc=root/selection/f's{seed}'/tag
                rec=read(loc/'record.json')
                st=rec['stats']
                epoch=8 if selection=='last' else int(curve.loc[curve.common_val.idxmin(),'epoch'])
                require(st['epoch']==epoch and st['steps']==344 and st['deeplab_verified']==0 and st['mode']==MODES[tag] and st['b_calls']==6*len(rec['records']) and st['window_calls']==16*len(rec['records']),'Wrong checkpoint')
                require(st['weight_sha256']==digest(checkpoint(run,selection)),'Weight hash mismatch')
                checkpoints.append(dict(selection=selection,**st))
                require(st['common_epoch']==1+curve.common_val.idxmin() and abs(st['common_loss']-curve.common_val.min())<1.e-9,'Wrong selection')
                require((st['w_bin'],st['w_tv'])==WEIGHTS[tag],'Wrong penalty')
                for row in rec['records']:
                    require(row['seed']==seed and row['method']==tag,'Row identity')
                    checks=recompute(row,loc,sources)
                    entries.append(dict(selection=selection,**row,**checks))
    df=pd.DataFrame(entries)
    require(not df.duplicated(['seed','method','selection','pair']).any(),'Repeated entry')
    for (_,_,pair),subset in df.groupby(['selection','seed','pair']):
        require(len(subset)==len(GROUPS) and subset.prior_mean.max()-subset.prior_mean.min()<1.e-7,'Prior mismatch')
        require(len({digest(root/r.selection/f's{r.seed}'/r.method/pair/'prior.png') for r in subset.itertuples()})==1,'Prior maps differ')
    csv(out/'runs.csv',pd.DataFrame(checkpoints))
    csv(out/'training.csv',pd.concat(training,ignore_index=True))
    csv(out/'audit.csv',df[['selection','seed','method','pair','scene','split','copy','reverse_copy','missing_SCD','mask_mean','reverse_mean_w','max_rgb_rounding_error','reverse_err']])
    for name,choice,split,count in [('last','last','main',15),('common','common','main',15),('extra','last','extra',8)]:
        data=df[(df.selection==choice)&(df.split==split)]
        require(len(data)==count*len(seeds)*len(GROUPS) and data.pair.nunique()==count,'Incomplete dataset')
        summarize(out/name,data,seeds)
        print(name,len(data),'exact RGB copies',len(data[data['copy']!='-']),'missing SCD',data.missing_SCD.sum())
    # Historical repetitions use the same seeds and do not count as additional independent seeds.
    old=pd.read_csv(PREVIOUS/'report/last/per_pair.csv')
    replay=df[(df.selection=='last') & (df.method=='L11') & (df.split=='main')].merge(old[old.method=='B2'],on=['seed','pair'],suffixes=('_new','_old'),validate='one_to_one')
    replay['same_rgb']=[digest(root/'last'/f's{r.seed}'/'L11'/r.pair/'fused.png')==digest(PREVIOUS/'last'/f's{r.seed}'/'B2'/r.pair/'fused.png') for r in replay.itertuples()]
    require(len(replay)==15*len(seeds),'Historical matches')
    csv(out/'replay.csv',replay[['seed','pair','Qabf_new','Qabf_old','same_rgb']])
    if a.first==3:
        budget(out)
        rows=[]
        for choice in ('last','common'):
            frame=pd.read_csv(out/choice/'paired_effects.csv')
            for name,part in frame.groupby('contrast'):
                tags=[k for k,w in zip(GROUPS,CONTRASTS[name]) if w!=0]
                affected=set(df[(df.method.isin(tags)) & ((df['copy']!='-') | (df.mask_mean<.001) | (df.mask_mean>.999)) & (df.selection=='last') & (df.split=='main')].scene)
                scenes=part.groupby('scene').Qabf.mean()
                retained=scenes[~scenes.index.isin(affected)]
                seedmeans=part.groupby('seed').Qabf.mean()
                omit=(seedmeans.sum()-seedmeans)/2
                rows.append(dict(selection=choice,contrast=name,full=scenes.mean(),excluded=' '.join(sorted(affected)),remain=len(retained),
                        remaining_Q=retained.mean(),leave_one_seed_low=omit.min(),leave_one_seed_high=omit.max()))
        csv(out/'sensitivity.csv',pd.DataFrame(rows))
        near=df.assign(low=((df.mask_mean<.001)|(df.mask_mean>.999)).astype(int),exact=(df['copy']!='-').astype(int),rev_exact=(df['reverse_copy']!='-').astype(int),rev_extreme=((df.reverse_mean_w<.001)|(df.reverse_mean_w>.999)).astype(int))
        csv(out/'mask_review.csv',near.groupby(['selection','split','method']).agg(total=('pair','size'),extreme=('low','sum'),exact=('exact','sum'),reverse_copy=('rev_exact','sum'),reverse_extreme=('rev_extreme','sum')).reset_index())
    print('Audited',len(entries),'images. Number of seeds',len(seeds),'folder',out)

if __name__=='__main__':
    main()
