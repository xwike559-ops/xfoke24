"""Post-hoc inference intervention on frozen P3, not a refitted model."""
import torch
from phase3_train import ROOT, SCREEN, SEEDS, read
from paper_eval import to_tensor, PredictConfig, SwinFusionPredictor, norm8, edge_scores
import cv2
import pandas as pd
import numpy as np
from screen_eval import rgb
from PIL import Image

class FrozenMap(torch.nn.Module):
    seg=None
    def forward(self,*unused):
        return self.value

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    rows=[]
    maps={}
    for seed in SEEDS:
        run=ROOT/read(ROOT/f's{seed}/runs.json')['P3']
        model=SwinFusionPredictor(str(run/'checkpoints/swin_fusion_final.pth'),PredictConfig(device='cpu'),
                run_meta_path=str(run/'run_meta.json')).model.eval()
        p=model.semantic_prior
        model.semantic_prior=FrozenMap()
        for i in range(1,16):
            pair=f'pair{i}'
            inputs=[rgb(SCREEN/'data/val'/pair/n) for n in ['A.jpg','B.jpg']]
            a,b=[to_tensor(z,'cpu') for z in inputs]
            if pair not in maps:
                d=p._focus_difference(p._to_gray(a),p._to_gray(b))
                e=p._normalize01(p._grad_mag(p._semantic_conf((a+b)/2)))
                interior=e.clone()
                interior[...,0,:]=interior[...,-1,:]=interior[...,:,0]=interior[...,:,-1]=0.
                maps[pair]={k:p._normalize01(d*(1+2*edge)).clamp(0,1).pow(1.5)
                    for k,edge in [('original',e),('no_frame_boost',interior),('structure_only',torch.zeros_like(e))]}
            row=dict(pair=pair,seed=seed)
            for name,m in maps[pair].items():
                model.semantic_prior.value=m
                f=norm8(model(a,b)[0])
                if name=='original':
                    with Image.open(ROOT/'last'/f's{seed}'/'P3'/pair/'fused.png') as im:
                        assert np.array_equal(f,np.asarray(im)),(seed,pair)
                q,n=edge_scores(*[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY).astype('float64') for x in (*inputs,f)])
                row[name+'_Q']=q
                row[name+'_N']=n
                if name!='original':
                    row[name+'_dQ']=q-row['original_Q']
                    row[name+'_dN']=n-row['original_N']
            rows.append(row)
    df=pd.DataFrame(rows)
    assert len(df)==45
    df.to_csv(ROOT/'report/inference_probe.csv',index=False,encoding='utf-8-sig')
    print(df.groupby('seed').mean(numeric_only=True).to_string())
    print(df.mean(numeric_only=True))
if __name__=='__main__':
    main()
