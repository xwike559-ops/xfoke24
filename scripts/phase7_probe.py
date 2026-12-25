"""Exploratory decoder replay. Change only the spatial cue, retaining trained B2 weights."""
from phase7_train import ROOT, PREVIOUS, SCREEN, ref, SEEDS
from screen_eval import rgb
from phase6_summary import local_quality,source_mask
from paper_eval import norm8, edge_scores, to_tensor, PredictConfig, SwinFusionPredictor
from PIL import Image
import numpy as np
import pandas as pd
import torch
import cv2

def gray(image):
    return cv2.cvtColor(image,cv2.COLOR_RGB2GRAY).astype('float64')

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    entries=[]
    for seed in SEEDS:
        run=ref(seed,'B2')
        for which,ck in [('last','swin_fusion_final.pth'),('best','best.pth')]:
            model=SwinFusionPredictor(str(run/'checkpoints'/ck),PredictConfig(device='cpu'),run_meta_path=str(run/'run_meta.json')).model.eval()
            assert model.boundary_attn_mode=='spatial_only' and model.mask_refine_mode==model.mask_prior_mode=='none'
            saved={}
            def capture(key):
                def keep(_,args):
                    if saved.get('active'):
                        saved[key]=args
                return keep
            for level in (3,2,1):
                getattr(model,f'bga{level}').register_forward_pre_hook(capture(level))
                if level!=3:
                    getattr(model,f'dec{level}').register_forward_pre_hook(capture(f'dec{level}'))
            for i in range(1,16):
                pair=f'pair{i}'
                a,b=[rgb(SCREEN/'data/val'/pair/n) for n in ['A.jpg','B.jpg']]
                x,y=to_tensor(a,'cpu'),to_tensor(b,'cpu')
                saved.clear()
                saved['active']=True
                orig,mask,_=model(x,y)
                saved['active']=False
                with Image.open(PREVIOUS/which/f's{seed}'/'B2'/pair/'fused.png') as im:
                    assert np.array_equal(np.asarray(im),norm8(orig))
                ga,gb=gray(a),gray(b)
                _,upper=source_mask(a,b)
                other=~upper
                other[[0,-1],:]=False
                other[:,[0,-1]]=False
                high0,_=local_quality([ga,gb,gray(norm8(orig))],upper)
                q0,n0=edge_scores(ga,gb,gray(norm8(orig)))
                for mode in ('real','flat_mean','shift','ones','mean3','mean2','mean1'):
                    z=saved[3][0]
                    for level in (3,2,1):
                        if level!=3:
                            up=getattr(model,f'up{level}')(z)
                            skip=saved[f'dec{level}'][0][:,up.shape[1]:]
                            z=getattr(model,f'dec{level}')(torch.cat([up,skip],dim=1))
                        field=saved[level][1]
                        if mode in ('flat_mean',f'mean{level}'):
                            field=field.mean((-1,-2),keepdim=True).expand_as(field)
                        elif mode=='shift':
                            field=torch.roll(field,(field.shape[-2]//2,field.shape[-1]//2),dims=(-2,-1))
                        elif mode=='ones':
                            field=torch.ones_like(field)
                        z=getattr(model,f'bga{level}')(z,field)
                    w=model.mask_head(z).sigmoid()
                    out=w*x+(1-w)*y
                    if mode=='real':
                        torch.testing.assert_close(out,orig,rtol=0,atol=0)
                        torch.testing.assert_close(w,mask,rtol=0,atol=0)
                        continue
                    q,n=edge_scores(ga,gb,gray(norm8(out)))
                    high,_=local_quality([ga,gb,gray(norm8(out))],upper)
                    movement=(mask-w).abs().squeeze().numpy()
                    entries.append(dict(selection=which,seed=seed,pair=pair,replace=mode,original_Q=q0,
                        original_N=n0,mask_high=movement[upper].mean(),mask_rest=movement[other].mean(),
                        d_high=high0['q_highB']-high['q_highB'],d_rest=high0['q_rest']-high['q_rest'],replaced_Q=q,replaced_N=n,real_minus_control_Q=q0-q,
                        real_minus_control_N=n0-n,mask_mae=float((mask-w).abs().mean()),fused_mae=float((orig-out).abs().mean())))
            print('Replayed',seed,which,flush=True)
    df=pd.DataFrame(entries)
    assert len(df)==540 and np.isfinite(df.select_dtypes('number')).all().all()
    dst=ROOT/'report'
    dst.mkdir(exist_ok=True,parents=True)
    df.to_csv(dst/'frozen_pairs.csv',index=False,encoding='utf-8-sig')
    for cols,path in [(['selection','replace','seed'],'frozen_by_seed'),(['selection','replace'],'frozen')]:
        out=df.groupby(cols)[['real_minus_control_Q','real_minus_control_N','mask_mae','fused_mae','d_high','d_rest','mask_high','mask_rest']].mean()
        out.to_csv(dst/(path+'.csv'),encoding='utf-8-sig')
    print(out)
if __name__=='__main__':
    main()
