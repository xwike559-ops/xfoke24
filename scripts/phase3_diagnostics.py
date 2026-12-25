"""Post-hoc diagnostics, no change to the evaluation protocol or scores."""
from phase3_train import ROOT, SCREEN, read
from paper_eval import to_tensor, PredictConfig, SwinFusionPredictor
from screen_eval import rgb
import pandas as pd
import torch
import numpy as np

def omit():
    folder=ROOT/'report'
    a=pd.read_csv(folder/'audit.csv')
    bad=a[(a['copy']!='-') & (a.selection=='last') & (a.split=='main')]
    excluded=set(bad.scene)
    rows=[]
    for which in ['last','best']:
        df=pd.read_csv(folder/which/'paired_effects.csv')
        for name,g in df.groupby('contrast'):
            means=g.groupby('scene').Qabf.mean()
            reduced=means[~means.index.isin(excluded)]
            jack=(means.sum()-means)/(len(means)-1)
            byseed=g.groupby('seed').Qabf.mean()
            lso=(byseed.sum()-byseed)/(len(byseed)-1)
            rows.append(dict(selection=which,contrast=name,full=means.mean(),excluded=' '.join(sorted(excluded)),
                other_scenes=len(reduced),remaining=reduced.mean(),leave_scene_min=jack.min(),
                leave_scene_max=jack.max(),leave_seed_min=lso.min(),leave_seed_max=lso.max()))
    out=pd.DataFrame(rows)
    out.to_csv(folder/'sensitivity.csv',index=False,encoding='utf-8-sig')
    print(out.query("selection=='last'").round(7).to_string(index=False))

@torch.inference_mode()
def border():
    torch.set_num_threads(3)
    folder=ROOT/'report'
    run=ROOT/read(ROOT/'s45/runs.json')['P3']
    model=SwinFusionPredictor(str(run/'checkpoints/swin_fusion_final.pth'),PredictConfig(device='cpu'),
                run_meta_path=str(run/'run_meta.json')).model.eval()
    p=model.semantic_prior
    frame=torch.ones((256,256),dtype=torch.bool)
    frame[1:-1,1:-1]=False
    pairs=pd.read_csv(folder/'last/per_pair.csv').query("method=='P3' and seed==45").set_index('pair')
    stats=[]
    for i in range(1,16):
        pair=f'pair{i}'
        a,b=[to_tensor(rgb(SCREEN/'data/val'/pair/n),'cpu') for n in ['A.jpg','B.jpg']]
        d=p._focus_difference(p._to_gray(a),p._to_gray(b))
        conf=p._semantic_conf((a+b)/2)
        grad=p._grad_mag(conf)
        e=p._normalize01(grad)
        raw=d*(1+2*e)
        target=p._normalize01(raw).clamp(0,1)**1.5
        base=p._normalize01(d).clamp(0,1)**1.5
        assert abs(target.mean().item()-pairs.loc[pair,'prior_mean'])<1e-5
        noframe=raw.clone()
        noframe[...,frame]=d[...,frame]
        alt=p._normalize01(noframe).clamp(0,1)**1.5
        stats.append(dict(pair=pair,edge_max_on_frame=bool(e[0,0][frame].max()==e.max()),
            weighted_max_on_frame=bool(raw[0,0][frame].max()==raw.max()),
            edge_frame=float(e[0,0][frame].mean()),edge_inside=float(e[0,0][~frame].mean()),
            p2_inside=float(base[0,0][~frame].mean()),p3_inside=float(target[0,0][~frame].mean()),
            frame_neutral_inside=float(alt[0,0][~frame].mean()),
            interior_mae=float((alt-target)[0,0][~frame].abs().mean())))
    out=pd.DataFrame(stats)
    out.to_csv(folder/'border.csv',index=False,encoding='utf-8-sig')
    print(out.mean(numeric_only=True))
    print('affected interiors',sum(out.interior_mae>1e-6))

if __name__=='__main__':
    omit()
    border()
