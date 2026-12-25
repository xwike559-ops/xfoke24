"""Evaluation only. Reuse phase 1 metrics and select last/best without looking at test."""
import argparse
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time
import cv2
import torch
import pandas as pd
from phase2_train import ROOT, SCREEN, BASE, SEEDS, GROUPS, verify, read, lock, digest, setup
from screen_eval import evaluate, CHECKS, discover_source_pairs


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
            # F0 and F3 identify the bottleneck family for the diagnostics only.
            # Predictor restores the actual boundary setting from this run's metadata.
            family='F0' if GROUPS[tag][0]=='true_cross' else 'F3'
            data=evaluate(rows,run,seed,family,checkpoint,folder,'cpu',reference)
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
            len(data['records'])!=len(rows) or data['stats']['deeplab_verified']!=370):
            raise ValueError(f'Invalid evaluation record {cache}')
        print('Scored',which,seed,tag,len(rows),flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[]
        for seed in SEEDS:
            runs={}
            for tag in GROUPS:
                start=time.monotonic()
                sub=root/f's{seed}'/tag
                while True:
                    found=list(sub.glob('*/checkpoints/swin_fusion_final.pth'))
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
