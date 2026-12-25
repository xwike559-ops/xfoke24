"""Audit how the same window input changes under each operator. No tuning or training."""
from phase4_train import ref, ROOT, SCREEN, MODES, injection
from src.models.swin2d_parts import WindowAttention
from screen_eval import rgb
from paper_eval import SwinFusionPredictor,PredictConfig,to_tensor,norm8
import pandas as pd
import numpy as np
from PIL import Image
import torch

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    run=ref(45,'I2')
    model=SwinFusionPredictor(str(run/'checkpoints/swin_fusion_final.pth'),PredictConfig(device='cpu'),
                run_meta_path=str(run/'run_meta.json')).model.eval()
    layers=[m for m in model.modules() if isinstance(m,WindowAttention)]
    assert len(layers)==8
    stats=[]
    def hook(m,args,kwargs,y):
        x=args[0]
        p=kwargs['M_win']
        mask=kwargs['mask']
        original=m.prior_bias_mode
        captured=[]
        handle=m.softmax.register_forward_hook(lambda mod,inputs,z:captured.append(z))
        try:
            a=m.forward(x,mask,None)
            for tag in ['I1','I2','I3']:
                m.prior_bias_mode=MODES[tag]
                z=m.forward(x,mask,p)
                if tag=='I2':
                    torch.testing.assert_close(z,y)
                tv=.5*(captured[-1]-captured[0]).abs().sum(-1).mean().item()
                if tag=='I1':
                    assert tv==0.
                    torch.testing.assert_close(z,a*(1+p))
                stats.append(dict(seed=45,pair=pair,block=layers.index(m)+1,method=tag,
                    aligned_p=p.mean().item(),attn_tv=tv,
                    relative_rms=float((z-a).square().mean().sqrt()/a.square().mean().sqrt())))
                captured.pop()
        finally:
            m.prior_bias_mode=original
            handle.remove()
    handles=[m.register_forward_hook(hook,with_kwargs=True) for m in layers]
    for k in range(1,16):
        pair=f'pair{k}'
        args=[to_tensor(rgb(SCREEN/'data/val'/pair/n),'cpu') for n in ['A.jpg','B.jpg']]
        result=norm8(model(*args)[0])
        with Image.open(ROOT.parent/'prior_ablation_256'/'last/s45/P2'/pair/'fused.png') as im:
            assert np.array_equal(result,np.asarray(im))
    for h in handles:h.remove()
    df=pd.DataFrame(stats)
    assert len(df)==360 and not df.duplicated(['pair','block','method']).any()
    folder=ROOT/'report'
    folder.mkdir(exist_ok=True)
    df.to_csv(folder/'window_probe.csv',index=False,encoding='utf-8-sig')
    print(df.groupby('method').mean(numeric_only=True))

if __name__=='__main__':
    with injection():
        main()
