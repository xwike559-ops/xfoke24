"""Evaluate the frozen validation split, caching complete checkpoints only."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd
import torch

from screen_fcgca import BASE, DEFAULT, GROUPS, SEEDS, POLICY, verify, read, digest, lock
from paper_eval import (PRIMARY,AUX,metrics,save,norm8,to_tensor,discover_source_pairs,
                        PredictConfig,SwinFusionPredictor,export)

GATE_COLS=['q1','q2','gate_sum','gap','sum_error','both_low','both_high',
           'spatial_std','gate_swap','update_rms','base_rms','relative_update']
CHECKS={'last':'swin_fusion_final.pth','best':'best.pth'}


def rgb(p):
    return cv2.cvtColor(cv2.resize(cv2.imdecode(np.fromfile(p,np.uint8),cv2.IMREAD_COLOR),
                                   (256,256),interpolation=cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB)


def rms(t):
    return t.square().mean().sqrt().item()


@torch.inference_mode()
def evaluate(pairs,run,seed,tag,ck,folder,dev,reference):
    model=SwinFusionPredictor(str(ck),PredictConfig(device=dev),run_meta_path=str(run/'run_meta.json')).model
    if getattr(model.cross_fuse,'gate',None)!=GROUPS[tag]:
        raise ValueError('Wrong gate restored')
    seg=model.semantic_prior.seg.state_dict()
    if seg.keys()!=reference.keys() or any(not torch.equal(t.cpu(),reference[k]) for k,t in seg.items()):
        raise ValueError('DeepLab weights mismatch')
    stats=read(run/'logs/status.json')
    meta=read(run/'run_meta.json')
    captures={}
    def base_hook(_,inputs):
        captures['base']=(inputs[0]+inputs[1])/2
    def residual_hook(_,inputs):
        captures['update']=inputs[0]-captures['base']
    if tag!='F0':
        model.cross_fuse.register_forward_pre_hook(base_hook)
        model.cross_fuse.fusion.register_forward_pre_hook(residual_hook)
    rows=[]
    for p in pairs:
        a,b=rgb(p['source_a']),rgb(p['source_b'])
        x,y=to_tensor(a,dev),to_tensor(b,dev)
        f,m,_=model(x,y)
        target=folder/p['name']
        result=norm8(f)
        save(target/'fused.png',result)
        save(target/'mask.png',norm8(m))
        if tag=='F0':
            save(target/'sourceA.png',a)
            save(target/'sourceB.png',b)
            save(target/'prior.png',norm8(model.last_prior))
        extra={}
        if tag!='F0':
            u,v=model.last_quality_1,model.last_quality_2
            save(target/'q1.png',norm8(u.view(32,32)))
            save(target/'q2.png',norm8(v.view(32,32)))
            if tag in ('F2','F4','F5') and (u+v-1).abs().max().item()>2e-7:
                raise ValueError('Gate complement failed')
            if tag=='F5' and not torch.all((u==.5)&(v==.5)):
                raise ValueError('Expected equal residual weights')
            update=rms(captures['update'])
            base=rms(captures['base'])
            extra=dict(q1=u.mean().item(),q2=v.mean().item(),gate_sum=(u+v).mean().item(),
                       gap=(u-v).abs().mean().item(),sum_error=(u+v-1).abs().mean().item(),
                       both_low=((u<.5)&(v<.5)).float().mean().item(),
                       both_high=((u>.5)&(v>.5)).float().mean().item(),
                       spatial_std=(u.std()+v.std()).item()/2,update_rms=update,
                       base_rms=base,relative_update=update/max(1e-12,base))
        r,n,_=model(y,x)
        if tag!='F0':
            extra['gate_swap']=((u-model.last_quality_2).abs().mean()+(v-model.last_quality_1).abs().mean()).item()/2
        row=dict(seed=seed,method=tag,pair=p['name'],**metrics(a,b,result,allow_undefined_scd=True),
                 swap_mae=(f-r).abs().mean().item(),mask_swap_mae=(m+n-1).abs().mean().item(),
                 mask_ambiguity=(m*(1-m)).mean().item(),
                 mask_tv=(m.diff(dim=2).abs().mean()+m.diff(dim=3).abs().mean()).item(),**extra)
        if not all(np.isfinite(row[k]) for k in PRIMARY+AUX+list(extra) if row[k] is not None):
            raise ValueError('Nonfinite metrics')
        rows.append(row)
    return dict(records=rows,stats=dict(seed=seed,method=tag,weight_sha256=digest(ck),
        epoch=stats['epoch'] if ck.name==CHECKS['last'] else stats['best_epoch'],
        best_epoch=stats['best_epoch'],best_val=stats['best_val'],last_val=stats['val_loss'],
        deeplab_verified=len(seg),trainable=meta['model']['trainable_params'],
        total=meta['model']['total_params'],steps=stats['steps'],device=dev,run=str(run)))


def summarize(out,rows,runs,curves):
    df=pd.DataFrame(rows)
    if len(df)!=len(runs)*15 or df.duplicated(['seed','method','pair']).any():
        raise ValueError('Incomplete validation')
    # SCD remains available per pair only. Never compare unequal denominators.
    cols=[col for col in PRIMARY+AUX if col!='SCD']
    export(out,'per_pair',df)
    export(out,'runs',pd.DataFrame(runs))
    export(out,'training',pd.concat(curves,ignore_index=True))
    by=df.groupby(['seed','method'])[cols+GATE_COLS].mean().reset_index()
    export(out,'by_seed',by)
    export(out,'summary',by.groupby('method')[cols+GATE_COLS].mean().reset_index())
    export(out,'std_across_seeds',by.groupby('method')[cols+GATE_COLS].std().reset_index())
    effects=[]
    for (seed,pair),frame in df.groupby(['seed','pair']):
        f=frame.set_index('method')[cols]
        if set(f.index)!=set(GROUPS):
            raise ValueError('Incomplete screen block')
        changes={}
        for name in POLICY['contrasts']:
            a,b=name.split('-')
            changes[name]=f.loc[a]-f.loc[b]
        changes['interaction']=changes['F4-F3']-changes['F2-F1']
        changes['competition_mean']=(changes['F4-F3']+changes['F2-F1'])/2
        changes['placement_mean']=(changes['F4-F2']+changes['F3-F1'])/2
        for name,delta in changes.items():
            effects.append(dict(seed=seed,pair=pair,contrast=name,**delta.to_dict()))
    eff=pd.DataFrame(effects)
    export(out,'paired_effects',eff)
    bs=eff.groupby(['seed','contrast'],sort=False)[cols].mean().reset_index()
    export(out,'effects_by_seed',bs)
    export(out,'effects_sd',bs.groupby('contrast')[cols].std().reset_index())
    rng=np.random.default_rng(42)
    idx=rng.integers(0,15,(10000,15))
    notes=[]
    for name,f in eff.groupby('contrast',sort=False):
        q=f.groupby('pair').Qabf.mean().to_numpy()
        low,high=np.quantile(q[idx].mean(axis=1),[.025,.975])
        notes.append(dict(contrast=name,wins=int((q>0).sum()),losses=int((q<0).sum()),
                          median=np.median(q),q_low=low,q_high=high,
                          positive_seeds=int((bs.loc[bs.contrast==name,'Qabf']>0).sum())))
    export(out,'effects',bs.groupby('contrast',sort=False)[cols].mean().reset_index().merge(pd.DataFrame(notes)))
    print(by[['seed','method','Qabf','Nabf','MI','VIF']].to_string(index=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=DEFAULT)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--wait',action='store_true',help='Wait for training to finish, checking every 15 seconds')
    parser.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS))
    a=parser.parse_args()
    root=a.root.resolve()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    plan=read(root/'plan.json')
    if any(digest(BASE/p)!=h for p,h in plan['code'].items()) or digest(root/'split.json')!=plan['split_sha256']:
        raise ValueError('Revision mismatch')
    for p,h in read(root/'split.json')['canonical_files'].items():
        if digest(root/'data'/p)!=h:
            raise ValueError('Modified input')
    pairs=discover_source_pairs(root/'data/val')
    if len(pairs)!=15:
        raise ValueError('Validation must have 15 pairs')
    from importlib.metadata import version
    out=root/'validation'
    out.mkdir(exist_ok=True)
    lock(out/'protocol_v2.json',dict(device=a.device,precision='float32',metrics='8-bit gray, 256x256',
         scd='undefined for constant residuals, report per-pair only',
         packages={k:version(k) for k in ['torch','torchvision','numpy','scipy','pandas','opencv-python']},
         plan_sha256=digest(root/'plan.json'),code={str(p.relative_to(BASE)):digest(p) for p in
         [Path(__file__),BASE/'scripts/paper_eval.py',BASE/'predictor.py',*sorted((BASE/'.metric-work').glob('*.py'))]}))
    official=Path(torch.hub.get_dir())/'checkpoints/deeplabv3_resnet50_coco-cd0a2569.pth'
    if digest(official)!='cd0a25694c4a0f7106b38f4938bf90a874f2f241cc410b8f63c7024399538f06':
        raise ValueError('Reference checkpoint changed')
    reference=torch.load(official,map_location='cpu',weights_only=True)
    curves=[]
    cached={k:[] for k in CHECKS}
    common=None
    for seed in a.seeds:
        runs={}
        for tag in GROUPS:
            folder=root/f's{seed}'/tag
            start=time.monotonic()
            while True:
                models=list(folder.glob('*/checkpoints/swin_fusion_final.pth'))
                if len(models)==1:
                    break
                if models or not a.wait or time.monotonic()-start>900:
                    raise RuntimeError(f'Expected exactly one finished {seed}/{tag}')
                time.sleep(15)
            run=models[0].parents[1]
            runs[tag]=run
            verify(runs,seed)
            meta=read(run/'run_meta.json')
            conf=meta['args'].copy()
            for field in ['experiment_name','seed','bottleneck_attn_mode','focus_gate','output_root']:
                conf.pop(field)
            ident=(conf,meta['manifest_sha256'],meta['source_sha256'])
            if common and common!=ident:
                raise ValueError('Protocol mismatch across seeds')
            common=ident
            curve=pd.read_csv(run/'logs/epochs.csv')
            if len(curve)!=8 or curve.skipped.sum()!=0:
                raise ValueError('Incomplete epochs')
            curves.append(curve.assign(method=tag,seed=seed))
            for selection,file in CHECKS.items():
                ck=run/'checkpoints'/file
                save_dir=out/selection/f's{seed}'/tag
                save_dir.mkdir(exist_ok=True,parents=True)
                cache=save_dir/'record.json'
                if not cache.exists():
                    data=evaluate(pairs,run,seed,tag,ck,save_dir,a.device,reference)
                    tmp=cache.with_suffix('.tmp')
                    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')
                    tmp.replace(cache)
                data=read(cache)
                if data['stats']['weight_sha256']!=digest(ck):
                    raise ValueError(f'Changed checkpoint {ck}')
                cached[selection].append(data)
                print('Evaluated',selection,seed,tag,len(data['records']),flush=True)
        for selection,items in cached.items():
            dest=out/selection
            completed=sorted({x['stats']['seed'] for x in items})
            if tuple(completed)!=SEEDS:
                dest=dest/('subset_'+'_'.join(map(str,completed)))
                dest.mkdir(exist_ok=True)
            summarize(dest,[r for item in items for r in item['records']],[item['stats'] for item in items],curves)
    print('Evaluation complete',flush=True)


if __name__=='__main__':
    main()
