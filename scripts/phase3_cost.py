"""Time online prior and fusion in one forward pass. CUDA batch 1, paired input."""
import gc
import torch
import pandas as pd
from phase3_train import ROOT, SCREEN, SEEDS, GROUPS, read, verify
from screen_eval import rgb
from paper_eval import to_tensor, PredictConfig, SwinFusionPredictor

@torch.inference_mode()
def measure(tag,run,block):
    ck=run/'checkpoints/swin_fusion_final.pth'
    net=SwinFusionPredictor(str(ck),PredictConfig(device='cuda'),
        run_meta_path=str(run/'run_meta.json')).model.eval()
    assert (net.semantic_prior is None)==(tag=='P0')
    tick=[torch.cuda.Event(enable_timing=True) for i in range(4)]
    if net.semantic_prior is not None:
        net.semantic_prior.register_forward_pre_hook(lambda *_:tick[1].record())
        net.semantic_prior.register_forward_hook(lambda *_:tick[2].record())
    pairs=[[rgb(SCREEN/f'data/val/pair{i}'/name) for name in ('A.jpg','B.jpg')] for i in range(1,16)]
    records=[]
    for j in range(-15,30):
        x,y=[to_tensor(z,'cuda') for z in pairs[j%15]]
        assert x.dtype==torch.float32 and tuple(x.shape)==(1,3,256,256)
        torch.cuda.synchronize()
        if j==0:
            torch.cuda.reset_peak_memory_stats()
        tick[0].record()
        out=net(x,y)
        tick[3].record()
        torch.cuda.synchronize()
        total=tick[0].elapsed_time(tick[3])
        prior=tick[1].elapsed_time(tick[2]) if tag!='P0' else 0.
        assert 0<=prior<total
        if j>=0:
            records.append(dict(method=tag,seed=45,block=block,pair=j%15+1,trial=j+1,
                prior_ms=prior,rest_ms=total-prior,forward_ms=total,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                gpu=torch.cuda.get_device_name(),torch_version=torch.__version__))
        del out,x,y
    return records

if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    paths={k:ROOT/v for k,v in read(ROOT/'s45/runs.json').items()}
    verify(paths,45)
    rows=[]
    for i,order in enumerate([list(GROUPS),list(reversed(GROUPS))],1):
        for tag in order:
            gc.collect()
            torch.cuda.empty_cache()
            rows.extend(measure(tag,paths[tag],i))
    out=ROOT/'report'
    out.mkdir(exist_ok=True)
    df=pd.DataFrame(rows)
    assert len(df)==240
    df.to_csv(out/'cost_raw.csv',index=False,encoding='utf-8-sig')
    stats=df.groupby('method').agg(prior_ms=('prior_ms','median'),rest_ms=('rest_ms','median'),
        forward_ms=('forward_ms','median'),p90_ms=('forward_ms',lambda x:x.quantile(.9)),peak_mib=('peak_mib','max'))
    stats.to_csv(out/'cost.csv',encoding='utf-8-sig')
    print(stats.to_string())
