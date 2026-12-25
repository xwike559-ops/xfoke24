"""Count unique actual training runs from each protocol, excluding reused controls."""
import pandas as pd
from pathlib import Path
import json
from phase4_train import BASE
def budget(out):
    frames=[]
    seen=set()
    for i,name in enumerate(['fcgca_screen_256','fcgca_bgda_phase2','prior_ablation_256','injection_ablation_256'],1):
     base=BASE/'experiments'/name
     for s in sorted(base.glob('s*/runs.json')):
      for k,v in json.loads(s.read_text(encoding='utf8')).items():
       run=(base/v).resolve()
       if run in seen:continue
       seen.add(run)
       m=json.loads((run/'run_meta.json').read_text(encoding='utf8'))
       args=m['args']
       c=pd.read_csv(run/'logs/epochs.csv')
       frames.append(dict(stage=i,seed=args['seed'],group=k,size=args['img_size'],batch=args['batch_size'],epochs=len(c),steps=c.steps.iloc[-1],amp=args['amp'],best=int(c.val_loss.idxmin())+1,min_val=c.val_loss.min(),end_val=c.val_loss.iloc[-1],train1=c.train_loss.iloc[0],train8=c.train_loss.iloc[-1],skips=c.skipped.sum()))
    f=pd.DataFrame(frames)
    
    assert list(f.groupby('stage').size())==[18,12,9,6]
    assert (f.epochs==8).all() and (f.steps==344).all() and f.skips.sum()==0
    f.to_csv(out/'unique_training_budget.csv',index=False,encoding="utf-8-sig")
    print(pd.crosstab(f.stage,f.best))
