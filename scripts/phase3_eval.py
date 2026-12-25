"""Evaluation only. Reuse phase 1 metrics and select last/best without looking at test."""
import argparse
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time
import cv2
import torch
import pandas as pd
from phase3_train import reference as a9_run, ROOT, SCREEN, BASE, SEEDS, GROUPS, verify, read, lock, digest, setup
import numpy as np
from screen_eval import CHECKS,discover_source_pairs,rgb,rms
from paper_eval import PRIMARY,AUX,metrics,save,norm8,to_tensor,PredictConfig,SwinFusionPredictor


@torch.inference_mode()
def evaluate(pairs,run,seed,tag,ck,folder,dev,reference):
    model=SwinFusionPredictor(str(ck),PredictConfig(device=dev),run_meta_path=str(run/'run_meta.json')).model
    if model.cross_fuse.gate!='sigmoid_residual' or model.boundary_attn_mode!='full':
        raise ValueError('Expected F3 and full BGDA')
    prior=model.semantic_prior
    seg={}
    if (prior is not None)!=(tag!='P0'):
        raise ValueError('Unexpected prior module')
    if prior is not None:
        if [prior.use_deeplab,prior.lam,prior.gamma]!=GROUPS[tag][1:]:
            raise ValueError('Incorrect prior restored')
        if prior.seg is not None:
            seg=prior.seg.state_dict()
    if tag=='P3':
        if seg.keys()!=reference.keys() or any(not torch.equal(t.cpu(),reference[k]) for k,t in seg.items()):
            raise ValueError('DeepLab mismatch')
    elif seg:
        raise ValueError('Unexpected DeepLab')
    stats=read(run/'logs/status.json')
    meta=read(run/'run_meta.json')
    captures={}
    def base_hook(_,inputs):
        captures['base']=(inputs[0]+inputs[1])/2
    def residual_hook(_,inputs):
        captures['update']=inputs[0]-captures['base']
    model.cross_fuse.register_forward_pre_hook(base_hook)
    model.cross_fuse.fusion.register_forward_pre_hook(residual_hook)
    if tag=='P3':
        def record_conf(_,inputs,output):
            captures['conf']=torch.softmax(output['out'],dim=1).amax(dim=1,keepdim=True)
        prior.seg.register_forward_hook(record_conf)
    rows=[]
    for p in pairs:
        a,b=rgb(p['source_a']),rgb(p['source_b'])
        x,y=to_tensor(a,dev),to_tensor(b,dev)
        f,m,_=model(x,y)
        target=folder/p['name']
        result=norm8(f)
        save(target/'fused.png',result)
        save(target/'mask.png',norm8(m))
        if tag=='P0':
            if model.last_prior is not None:
                raise ValueError('No-prior variant generated a map')
            save(target/'sourceA.png',a)
            save(target/'sourceB.png',b)
            pdx={}
        else:
            prior_map=model.last_prior
            d=prior._focus_difference(prior._to_gray(x),prior._to_gray(y))
            raw=d
            if tag=='P3':
                edge=prior._normalize01(prior._grad_mag(captures['conf']))
                raw=d*(1+2*edge)
                save(target/'edge.png',norm8(edge))
            ref=prior._normalize01(raw).clamp(0,1).pow(GROUPS[tag][3])
            torch.testing.assert_close(prior_map,ref,rtol=1e-5,atol=1e-6)
            save(target/'prior.png',norm8(prior_map))
            pdx=dict(prior_mean=prior_map.mean().item(),prior_std=prior_map.std().item(),
                     prior_p95=prior_map.quantile(.95).item(),prior_max_error=(ref-prior_map).abs().max().item())
        u,v=model.last_quality_1,model.last_quality_2
        save(target/'q1.png',norm8(u.view(32,32)))
        save(target/'q2.png',norm8(v.view(32,32)))
        update=rms(captures['update'])
        base=rms(captures['base'])
        extra=dict(q1=u.mean().item(),q2=v.mean().item(),gate_sum=(u+v).mean().item(),
                   gap=(u-v).abs().mean().item(),sum_error=(u+v-1).abs().mean().item(),
                   both_low=((u<.5)&(v<.5)).float().mean().item(),
                   both_high=((u>.5)&(v>.5)).float().mean().item(),
                   spatial_std=(u.std()+v.std()).item()/2,update_rms=update,
                   base_rms=base,relative_update=update/max(1e-12,base))
        r,n,_=model(y,x)
        extra['gate_swap']=((u-model.last_quality_2).abs().mean()+(v-model.last_quality_1).abs().mean()).item()/2
        row=dict(seed=seed,method=tag,pair=p['name'],**metrics(a,b,result,allow_undefined_scd=True),
                 swap_mae=(f-r).abs().mean().item(),mask_swap_mae=(m+n-1).abs().mean().item(),
                 mask_ambiguity=(m*(1-m)).mean().item(),
                 mask_tv=(m.diff(dim=2).abs().mean()+m.diff(dim=3).abs().mean()).item(),**extra,**pdx)
        if not all(np.isfinite(row[k]) for k in PRIMARY+AUX+list(extra)+list(pdx) if row[k] is not None):
            raise ValueError('Nonfinite metrics')
        rows.append(row)
    return dict(records=rows,stats=dict(seed=seed,method=tag,weight_sha256=digest(ck),
        epoch=stats['epoch'] if ck.name==CHECKS['last'] else stats['best_epoch'],
        best_epoch=stats['best_epoch'],best_val=stats['best_val'],last_val=stats['val_loss'],
        deeplab_verified=len(seg),trainable=meta['model']['trainable_params'],
        total=meta['model']['total_params'],steps=stats['steps'],device=dev,run=str(run)))


def validate(root,wait):
    setup(root)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    official=Path(torch.hub.get_dir())/'checkpoints/deeplabv3_resnet50_coco-cd0a2569.pth'
    if digest(official)!='cd0a25694c4a0f7106b38f4938bf90a874f2f241cc410b8f63c7024399538f06':
        raise ValueError('Reference checkpoint changed')
    old=read(SCREEN/'validation/protocol_v2.json')
    if any(digest(BASE/p)!=h for p,h in old['code'].items()):
        raise ValueError('Phase 1 evaluation source changed')
    lock(root/'evaluation.json',dict(plan=digest(root/'plan.json'),code_sha=digest(Path(__file__)),
         metrics=old['metrics'],source=old['code'],device='cpu',precision='float32',
         primary='last on validation',extra='last only, exploratory paired variants',workers=2,threads=2,
         torch=str(torch.__version__),opencv=cv2.__version__,undefined_SCD='retain in raw rows only'))
    reference=torch.load(official,map_location='cpu',weights_only=True)
    pairs=discover_source_pairs(SCREEN/'data/val')
    if len(pairs)!=15:
        raise ValueError('Wrong primary sample size')
    extra=[]
    for i in range(21,29):
        p=BASE/'dataset/val/tmp'/f'pair{i}'
        extra.append(dict(name=p.name,source_a=p/'A.jpg',source_b=p/'B.jpg'))

    def one(seed,tag,run,which):
        folder=root/which/f's{seed}'/tag
        folder.mkdir(exist_ok=True,parents=True)
        checkpoint=run/'checkpoints'/CHECKS[which]
        cache=folder/'record.json'
        rows=pairs+extra if which=='last' else pairs
        if not cache.exists():
            data=evaluate(rows,run,seed,tag,checkpoint,folder,'cpu',reference)
            data['stats']['method']=tag
            for row in data['records']:
                row['method']=tag
                i=int(row['pair'][4:])
                row['split']='main' if i<=15 else 'extra'
                row['scene']=row['pair'] if i<=15 else f'extra{1+(i-21)//2}'
            tmp=cache.with_suffix('.tmp')
            tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')
            tmp.replace(cache)
        data=read(cache)
        if (data['stats']['weight_sha256']!=digest(checkpoint) or
            data['stats']['method']!=tag or data['stats']['seed']!=seed or
            len(data['records'])!=len(rows) or data['stats']['deeplab_verified']!=(370 if tag=='P3' else 0)):
            raise ValueError(f'Invalid evaluation record {cache}')
        print('Scored',which,seed,tag,len(rows),flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[]
        for seed in SEEDS:
            runs={}
            for tag in ('P3','P0','P1','P2'):
                start=time.monotonic()
                sub=root/f's{seed}'/tag
                while True:
                    found=[a9_run(seed)/'checkpoints/swin_fusion_final.pth'] if tag=='P3' else list(sub.glob('*/checkpoints/swin_fusion_final.pth'))
                    if len(found)==1:
                        break
                    if found or not wait or time.monotonic()-start>900:
                        raise RuntimeError(f'Expected one completed training in {sub}')
                    for future in futures:
                        if future.done():
                            future.result()
                    time.sleep(8)
                run=found[0].parents[1]
                runs[tag]=run
                verify(runs,seed)
                curve=pd.read_csv(run/'logs/epochs.csv')
                if len(curve)!=8 or curve.skipped.sum() or not curve.val_loss.notna().all():
                    raise ValueError(f'Invalid training {run}')
                for which in CHECKS:
                    futures.append(pool.submit(one,seed,tag,run,which))
        for future in futures:
            future.result()
    print('Evaluation complete',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--wait',action='store_true')
    a=p.parse_args()
    validate(a.root.resolve(),a.wait)
