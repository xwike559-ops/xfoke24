"""Evaluation only. Reuse phase 1 metrics and select last/best without looking at test."""
import argparse
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time
import cv2
import torch
import pandas as pd
from phase7_train import ref, variants, selftest, MODES, REUSE, ROOT, SCREEN, BASE, SEEDS, GROUPS, verify, read, lock, digest, setup
import numpy as np
from screen_eval import CHECKS,discover_source_pairs,rgb,rms
from paper_eval import PRIMARY,AUX,metrics,save,norm8,to_tensor,PredictConfig,SwinFusionPredictor


@torch.inference_mode()
def evaluate(pairs,run,seed,tag,ck,folder,dev):
    model=SwinFusionPredictor(str(ck),PredictConfig(device=dev),run_meta_path=str(run/'run_meta.json')).model
    if model.cross_fuse.gate!='sigmoid_residual' or model.boundary_attn_mode!=MODES[tag]:
        raise ValueError('Expected F3 and requested mode')
    prior=model.semantic_prior
    from src.models.swin2d_parts import WindowAttention
    layers=[m for m in model.modules() if isinstance(m,WindowAttention)]
    assert len(layers)==8 and all(m.prior_bias_mode=='sum_log' and float(m.prior_beta)==1. for m in layers)
    calls=[]
    def check(module,args,kw):
        assert kw.get('M_win') is not None
        calls.append(id(module))
    hooks=[m.register_forward_pre_hook(check,with_kwargs=True) for m in layers]
    if prior is None:
        raise ValueError('Unexpected prior module')
    if prior is not None:
        if [prior.use_deeplab,prior.lam,prior.gamma]!=GROUPS[tag][1:]:
            raise ValueError('Incorrect prior restored')
        assert prior.seg is None
    stats=read(run/'logs/status.json')
    meta=read(run/'run_meta.json')
    captures={}
    def base_hook(_,inputs):
        captures['base']=(inputs[0]+inputs[1])/2
    def residual_hook(_,inputs):
        captures['update']=inputs[0]-captures['base']
    model.cross_fuse.register_forward_pre_hook(base_hook)
    model.cross_fuse.fusion.register_forward_pre_hook(residual_hook)
    from src.models.hybrid_fusion_net import BoundaryGuidedAttention
    expected_mode=MODES[tag]
    assert model.cross_fuse.residual_mode=='pure' and model.cross_fuse.focus_alpha==1.
    assert model.mask_refine_mode=='none' and model.mask_prior_mode=='none'
    expected_stages=0 if tag=='B0' else 3
    assert sum(isinstance(m,BoundaryGuidedAttention) for m in model.modules())==expected_stages
    local={}
    gate_data={}
    images={}
    b_calls=[]
    def keep(key):
        def fn(m,inputs,output):
            local[key]=output
        return fn
    def check_boundary(level):
        def fn(m,inputs,output):
            features,src=inputs
            b_calls.append(level)
            assert getattr(m,'experiment_mode',m.mode)==expected_mode
            target_b=torch.nn.functional.interpolate(local['B'],size=features.shape[-2:],mode='bilinear',align_corners=False)
            torch.testing.assert_close(src,target_b)
            assert m.mode=='spatial_only' and not hasattr(m,'channel_fc')
            if tag=='BM':
                refmean=src.double().flatten(2).mean(-1,keepdim=True).unsqueeze(-1).to(src).expand_as(src)
                eff=src.mean((-2,-1),keepdim=True).expand_as(src)
                torch.testing.assert_close(eff,refmean,atol=1e-7,rtol=1e-6)
            elif tag=='BU':
                eff=torch.ones_like(src)
            elif tag=='BS':
                h,w=src.shape[-2:]
                eff=torch.cat([src[:,:,h//2:,:],src[:,:,:h//2,:]],2)
                eff=torch.cat([eff[:,:,:,w//2:],eff[:,:,:,:w//2]],3)
            else:
                eff=src
            name=f'dec{level}_'
            g=local.pop('logits').sigmoid()
            bg=g*eff
            feat=local.pop('feature')
            spatial=features*(1.+bg)+.5*feat*bg
            gate_data[name+'g']=g.mean().item()
            gate_data[name+'bg']=bg.mean().item()
            gate_data[name+'b']=eff.mean().item()
            images[name+'g']=norm8(g)
            images[name+'bg']=norm8(bg)
            images[name+'b']=norm8(eff)
            gate_data[name+'b_std']=eff.std(unbiased=False).item()
            gate_data[name+'bg_std']=bg.std(unbiased=False).item()
            if tag!='BU':
                torch.testing.assert_close(eff.mean(),src.mean(),atol=1e-7,rtol=1e-6)
            if tag in ('BU','BM'):assert eff.max()==eff.min()
            torch.testing.assert_close(output,spatial,rtol=1e-5,atol=1.e-6)
            gate_data[name+'ratio']=rms(output)/max(rms(features),1.e-12)
            gate_data[name+'spatial_ratio']=rms(spatial)/max(rms(features),1.e-12)
        return fn
    if tag!='B0':
        for level in (3,2,1):
            module=getattr(model,f'bga{level}')
            hooks.extend([module.gate_conv.register_forward_hook(keep('logits')),
                              module.boundary_pw.register_forward_hook(keep('feature'))])
            hooks.append(module.register_forward_hook(check_boundary(level)))
    rows=[]
    for p in pairs:
        a,b=rgb(p['source_a']),rgb(p['source_b'])
        x,y=to_tensor(a,dev),to_tensor(b,dev)
        edge=(model._image_grad_mag(prior._to_gray(x))-model._image_grad_mag(prior._to_gray(y))).abs()
        local['B']=model._normalize_map(edge)
        f,m,_=model(x,y)
        target=folder/p['name']
        result=norm8(f)
        save(target/'fused.png',result)
        save(target/'mask.png',norm8(m))
        if tag=='B0':
            save(target/'sourceA.png',a)
            save(target/'sourceB.png',b)
        save(target/'B.png',norm8(local['B']))
        for key,arr in images.items():
            save(target/(key+'.png'),arr)
        prior_map=model.last_prior
        d=prior._focus_difference(prior._to_gray(x),prior._to_gray(y))
        baseline=prior._normalize01(d).clamp(0,1).pow(GROUPS[tag][3])
        torch.testing.assert_close(prior_map,baseline,rtol=1e-5,atol=1e-6)
        save(target/'prior.png',norm8(prior_map))
        pdx=dict(prior_mean=prior_map.mean().item(),prior_std=prior_map.std().item(),
                 prior_p95=prior_map.quantile(.95).item(),prior_max_error=(baseline-prior_map).abs().max().item(),
                 boundary_mean=float(local['B'].mean()),**gate_data)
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
    assert b_calls==([3,2,1] if tag!='B0' else [])*(2*len(pairs))
    for h in hooks: h.remove()
    assert all(calls.count(id(m))==2*len(pairs) for m in layers)
    return dict(records=rows,stats=dict(seed=seed,method=tag,weight_sha256=digest(ck),
        epoch=stats['epoch'] if ck.name==CHECKS['last'] else stats['best_epoch'],
        best_epoch=stats['best_epoch'],best_val=stats['best_val'],last_val=stats['val_loss'],
        deeplab_verified=0,mode=MODES[tag],window_calls=len(calls),b_calls=len(b_calls),trainable=meta['model']['trainable_params'],
        total=meta['model']['total_params'],steps=stats['steps'],device=dev,run=str(run)))


def validate(root,wait):
    setup(root)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    old=read(SCREEN/'validation/protocol_v2.json')
    if any(digest(BASE/p)!=h for p,h in old['code'].items()):
        raise ValueError('Phase 1 evaluation source changed')
    lock(root/'evaluation.json',dict(plan=digest(root/'plan.json'),code_sha=digest(Path(__file__)),
         metrics=old['metrics'],source=old['code'],device='cpu',precision='float32',
         primary='last on validation',extra='last only, exploratory paired variants',workers=2,threads=2,
         torch=str(torch.__version__),opencv=cv2.__version__,undefined_SCD='retain in raw rows only'))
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
            data=evaluate(rows,run,seed,tag,checkpoint,folder,'cpu')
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
            len(data['records'])!=len(rows) or data['stats']['deeplab_verified']!=0):
            raise ValueError(f'Invalid evaluation record {cache}')
        print('Scored',which,seed,tag,len(rows),flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[]
        for seed in SEEDS:
            runs={}
            for tag in MODES:
                start=time.monotonic()
                sub=root/f's{seed}'/tag
                while True:
                    found=[ref(seed,tag)/'checkpoints/swin_fusion_final.pth'] if tag in REUSE else list(sub.glob('*/checkpoints/swin_fusion_final.pth'))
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
    selftest()
    with variants():
        validate(a.root.resolve(),a.wait)
