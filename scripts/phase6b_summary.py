"""Exploratory B7 analysis kept separate from the core experiment."""
from phase6_summary import require, recompute, read, source, source_mask, csv, digest, ROOT as CORE, MEASURES, GATES
from phase6b_train import ROOT, BASE, SCREEN, SEEDS, verify, MODES
import numpy as np
import pandas as pd
from pathlib import Path
import torch

def main():
    torch.set_num_threads(2)
    report=CORE/'report'
    out=report/'exploratory'
    out.mkdir(exist_ok=True,parents=True)
    require(read(ROOT/'plan.json')['trainer_sha256']==digest(BASE/'scripts/phase6b_train.py'),'Changed candidate trainer')
    ev=read(ROOT/'evaluation.json')
    require(ev['code_sha']==digest(BASE/'scripts/phase6b_eval.py') and ev['plan']==digest(ROOT/'plan.json'),'Changed candidate evaluator')
    sources={}
    for i in [*range(1,16),*range(21,29)]:
        base=SCREEN/'data/val' if i<=15 else BASE/'dataset/val/tmp'
        pair=f'pair{i}'
        sources[pair]=[source(base/pair/n) for n in ['A.jpg','B.jpg']]
        sources[pair].extend(source_mask(*sources[pair]))
    entries=[]
    curves=[]
    states=[]
    for seed in SEEDS:
        runs={k:ROOT/v for k,v in read(ROOT/f's{seed}/runs.json').items()}
        verify(runs,seed)
        run=runs['B7']
        curve=pd.read_csv(run/'logs/epochs.csv')
        require(len(curve)==8 and not curve.skipped.sum() and curve.steps.iloc[-1]==344,'Candidate updates')
        curves.append(curve.assign(seed=seed,method='B7'))
        for choice,name in [('last','swin_fusion_final.pth'),('best','best.pth')]:
            loc=ROOT/choice/f's{seed}/B7'
            saved=read(loc/'record.json')
            st=saved['stats']
            require(st['weight_sha256']==digest(run/'checkpoints'/name) and st['mode']==MODES['B7'] and st['steps']==344 and st['trainable']==4356128,'Candidate weight')
            require(st['epoch']==(8 if choice=='last' else int(curve.val_loss.idxmin())+1),'Candidate selection')
            require(st['b_calls']==6*len(saved['records']) and st['window_calls']==16*len(saved['records']),'Decoder calls')
            states.append(dict(selection=choice,**st))
            for row in saved['records']:
                require(row['seed']==seed and row['method']=='B7','Candidate identity')
                for fname in ('B.png','prior.png'):
                    require(digest(loc/row['pair']/fname)==digest(CORE/choice/f's{seed}/B3'/row['pair']/fname),'Cue changed')
                entries.append(dict(selection=choice,**row,**recompute(row,loc,sources)))
    d=pd.DataFrame(entries)
    require(len(d)==114 and not d.duplicated(['selection','seed','pair']).any(),'Candidate coverage')
    csv(out/'per_pair.csv',d)
    csv(out/'training.csv',pd.concat(curves,ignore_index=True))
    csv(out/'runs.csv',pd.DataFrame(states))
    tables=[]
    byseed=[]
    paired=[]
    scores=[]
    for name,choice,split,n in [('last','last','main',15),('best','best','main',15),('extra','last','extra',8)]:
        cand=d[(d.selection==choice)&(d.split==split)]
        require(len(cand)==n*3,'B7 group size')
        old=pd.read_csv(report/name/'per_pair.csv')
        m=cand.groupby('seed')[MEASURES+GATES].mean()
        scores.append(dict(selection=name,**m.mean().to_dict(),q_sd=m.Qabf.std(),
                           extreme=int(((cand.mask_mean<.001)|(cand.mask_mean>.999)).sum()),exact=int((cand['copy']!='-').sum())))
        for tag in ['B3','B2','B0','B6']:
            def select(df):
                return df.groupby(['seed','scene'])[MEASURES].mean()
            delta=select(cand)-select(old[old.method==tag])
            require(np.isfinite(delta).all().all(),'Unpaired candidate comparisons')
            identifier='B7-'+tag
            paired.append(delta.reset_index().assign(selection=name,contrast=identifier))
            bs=delta.groupby(level=0).mean()
            byseed.append(bs.reset_index().assign(selection=name,contrast=identifier))
            q=delta.Qabf.groupby(level=1).mean()
            tables.append(dict(selection=name,contrast=identifier,**bs.mean().to_dict(),positive_seeds=int((bs.Qabf>0).sum()),scene_wins=int((q>0).sum()),scenes=len(q)))
    csv(out/'summary.csv',pd.DataFrame(scores))
    csv(out/'effects.csv',pd.DataFrame(tables))
    csv(out/'effects_by_seed.csv',pd.concat(byseed,ignore_index=True))
    csv(out/'paired_effects.csv',pd.concat(paired,ignore_index=True))
    print(pd.DataFrame(tables)[['selection','contrast','Qabf','Nabf','positive_seeds','scene_wins']])
    print('B7 audited',len(d),'images')
    from phase6_figures import plt,grid,header,finish,blue,orange,berry,teal
    fig,axes=plt.subplots(1,2,figsize=(13.4,6.8))
    header(fig,'10    仅调节边界增量能否改善表现？',
        'B7 在查看 B6 的首个种子后新增，单独分析。空心圆为各种子的 15 对场景平均差，菱形为三种子平均差。单位为 ΔQabf × 1,000。')
    tab=pd.concat(byseed,ignore_index=True)
    for ax,which,title in zip(axes,['last','best'],['固定第 8 轮','验证损失最低']):
        grid(ax,'x')
        ax.axvline(0,c='#62788A')
        for i,(tag,col) in enumerate(zip(['B3','B2','B0'],[berry,orange,blue])):
            values=tab[(tab.selection==which)&(tab.contrast=='B7-'+tag)].Qabf.to_numpy()*1.e3
            ax.plot([values.min(),values.max()],[i,i],color=col,lw=1.5)
            ax.scatter(values,[i]*3,facecolor='white',edgecolor=col,s=60,zorder=3)
            ax.scatter(values.mean(),i,color=col,marker='D',s=74,zorder=5)
            ax.text(1.01,i,f'{values.mean():+.3f}',transform=ax.get_yaxis_transform(),va='center',color=col,weight='bold')
        ax.margins(x=.1)
        ax.set(yticks=range(3),yticklabels=['B7 − B3','B7 − B2','B7 − B0'],ylim=(2.6,-.6),title=title)
    fig.subplots_adjust(left=.102,right=.918,top=.729,bottom=.178,wspace=.53)
    finish(fig,report/'figures','10_candidate','正值表示 B7 的边缘传递更好。三个对照分别是原版、仅空间和完全关闭。两图按各自的差值范围标尺绘制。')

if __name__=='__main__':
    main()
