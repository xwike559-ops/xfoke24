"""Quantitative fusion evaluation. No mutation of training or input directories."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

BASE = Path(__file__).resolve().parents[1]
sys.path[:0]=[str(BASE),str(BASE/'.metric-work')]
from predictor import SwinFusionPredictor, PredictConfig
from factorial import verify, GROUPS
from eval_multi_method import discover_source_pairs, find_fused_image
from edge_quality import edge_scores
from Metric import MI_function, SF_function, AG_function, VIF_function, EN_function, SCD_function
from ssim import ssim, ms_ssim

PRIMARY = ['Qabf','Nabf','MI','VIF','EN','SF','AG','SCD','SSIM_src','MS_SSIM_src']
AUX = ['swap_mae','mask_swap_mae','mask_ambiguity','mask_tv']
FACTORS = {
    'FCGCA | BGDA off':{'A8':1,'A4':-1},
    'FCGCA | BGDA on':{'A9':1,'A7':-1},
    'BGDA | True Cross':{'A7':1,'A4':-1},
    'BGDA | FCGCA':{'A9':1,'A8':-1},
    'FCGCA mean':{'A8':.5,'A4':-.5,'A9':.5,'A7':-.5},
    'BGDA mean':{'A7':.5,'A4':-.5,'A9':.5,'A8':-.5},
    'Interaction':{'A9':1,'A8':-1,'A7':-1,'A4':1}}


def image(path):
    with Image.open(path) as im:
        return np.array(im.convert('RGB'))


def save(path,array):
    path.parent.mkdir(exist_ok=True, parents=True)
    Image.fromarray(array).save(path)


def norm8(x):
    y=x.detach().float().cpu().squeeze().numpy()
    if not np.isfinite(y).all():
        raise FloatingPointError('Nonfinite model output')
    if y.ndim==3:
        y=y.transpose(1,2,0)
    return np.rint(np.clip(y,0,1)*255).astype('uint8')


def metrics(a,b,f,*,allow_undefined_scd=False):
    if a.shape!=b.shape or a.shape!=f.shape:
        raise ValueError(f'Unaligned images: {a.shape}, {b.shape}, {f.shape}')
    a,b,f=[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY).astype('float64') for x in (a,b,f)]
    if min(f.shape)<=160:
        raise ValueError("MS-SSIM requires image sides >160. Use a larger evaluation size.")
    q,n=edge_scores(a,b,f)
    # A constant residual has no Pearson correlation. Keep other metrics intact.
    missing_scd = allow_undefined_scd and (np.ptp(f-a)==0 or np.ptp(f-b)==0)
    result=dict(Qabf=q,Nabf=n,MI=MI_function(a,b,f),VIF=VIF_function(a,b,f),EN=EN_function(f),
                SF=SF_function(f),AG=AG_function(f),SCD=None if missing_scd else SCD_function(a,b,f),
                SSIM_src=(ssim(a,f)+ssim(b,f)).item()/2,
                MS_SSIM_src=(ms_ssim(a,f)+ms_ssim(b,f)).item()/2)
    if not all(np.isfinite(v) for v in result.values() if v is not None):
        raise ValueError("Undefined score (constant or degenerate input). Inspect this pair before reporting.")
    return result


def digest(path):
    with path.open("rb") as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(2**20), b''):
            h.update(chunk)
        return h.hexdigest()


def read_json(p):
    return json.loads(p.read_text(encoding='utf8'))


def study_runs(root):
    runs={k:root/v for k,v in read_json(root/'runs.json').items()}
    if set(runs)!=set(GROUPS):
        raise ValueError("Expected all four conditions")
    verify(runs)
    return runs


def to_tensor(x,device):
    return torch.from_numpy(x).permute(2,0,1).unsqueeze(0).to(device).float()/255.


@torch.inference_mode()
def evaluate_run(pairlist,run,tag,seed,out,device,checkpoint):
    ck=run/'checkpoints'/checkpoint
    meta=read_json(run/'run_meta.json')
    predictor=SwinFusionPredictor(str(ck),PredictConfig(device=device),run_meta_path=str(run/'run_meta.json'))
    model=predictor.model.eval()
    stat=read_json(run/'logs/status.json')
    size=predictor.cfg.img_size
    records=[]
    for pair in pairlist:
        name=pair['name']
        original=[image(pair[k]) for k in ('source_a','source_b')]
        if original[0].shape != original[1].shape:
            raise ValueError(f'Unaligned sources: {name}')
        a,b=[cv2.resize(x,(size,size),interpolation=cv2.INTER_LINEAR) for x in original]
        x,y=to_tensor(a,device),to_tensor(b,device)
        target=out/'images'/str(seed)/name
        if tag=='A4':
            save(target/'sourceA.png',a)
            save(target/'sourceB.png',b)
        if not records:
            for _ in range(2):
                model(x,y)
            if device.startswith('cuda'):
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
        start=time.perf_counter()
        f,m,_=model(x,y)
        if device.startswith('cuda'):
            torch.cuda.synchronize(device)
        timing=(time.perf_counter()-start)*1000
        rgb=norm8(f)
        save(target/f'{tag}.png',rgb)
        save(target/f'{tag}_mask.png',norm8(m))
        if tag=='A9':
            if model.last_prior is not None:
                save(target/'prior.png',norm8(model.last_prior))
            for j,q in enumerate([model.last_quality_1,model.last_quality_2],1):
                if q is not None:
                    side=int(q.shape[-1]**.5)
                    save(target/f'Q{j}.png',norm8(q.reshape(side,side)))
        fr,mr,_=model(y,x)
        swapped=(f-fr).abs().mean().item()
        mask_error=(m+mr-1).abs().mean().item()
        ambiguity=(m*(1-m)).mean().item()
        tv=(m.diff(dim=2).abs().mean()+m.diff(dim=3).abs().mean()).item()
        if not np.isfinite([swapped,mask_error,ambiguity,tv]).all():
            raise ValueError("Non-finite diagnostics")
        records.append(dict(seed=seed,method=tag,pair=name,**metrics(a,b,rgb),swap_mae=swapped,
                            mask_swap_mae=mask_error,mask_ambiguity=ambiguity,mask_tv=tv,forward_ms=timing))
    if model.semantic_prior is None or model.semantic_prior.seg is None:
        raise ValueError('The factorial protocol requires the same DeepLab prior')
    reference=Path(torch.hub.get_dir())/'checkpoints/deeplabv3_resnet50_coco-cd0a2569.pth'
    if digest(reference)!='cd0a25694c4a0f7106b38f4938bf90a874f2f241cc410b8f63c7024399538f06':
        raise ValueError('Unexpected reference weights')
    seg=model.semantic_prior.seg.state_dict()
    official=torch.load(reference,map_location='cpu',weights_only=True)
    if seg.keys()!=official.keys() or any(not torch.equal(v.cpu(),official[k]) for k,v in seg.items()):
        raise ValueError(f'DeepLab weights mismatch in {run}')
    return records, dict(deeplab_verified=len(seg),seed=seed,method=tag,weight_sha256=digest(ck),
        epoch=(stat['best_epoch'] if checkpoint=='best.pth' else stat['epoch']),
        best_epoch=stat['best_epoch'],best_val=stat['best_val'],last_val=stat['val_loss'],
        trainable=meta['model']['trainable_params'],total=meta['model']['total_params'],
        train_peak_mib=pd.read_csv(run/'logs/epochs.csv').peak_mib.max(),device=device,
        inference_peak_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.startswith('cuda') else 0)


def contrast(df):
    rows=[]
    for (seed,name),frame in df.groupby(['seed','pair']):
        f=frame.set_index('method')[PRIMARY+AUX]
        if len(f)!=4 or set(f.index)!=set(GROUPS):
            raise ValueError('Incomplete or duplicate factorial cells')
        for label,weights in FACTORS.items():
            values=sum(weight*f.loc[tag] for tag,weight in weights.items())
            rows.append(dict(seed=seed,pair=name,contrast=label,**values.to_dict()))
    return pd.DataFrame(rows)


def export(out, name, df):
    df.to_csv(out/f'{name}.csv',index=False,encoding='utf-8-sig',float_format='%.10g')


def summarize(out, df, runs, curves):
    export(out,'per_pair',df)
    cols=PRIMARY+ (AUX if runs else [])
    by_seed=df.groupby(['seed','method'],sort=True)[cols].mean().reset_index()
    export(out,'by_seed',by_seed)
    export(out,'summary',by_seed.groupby('method')[cols].mean().reset_index())
    export(out,'std_across_pairs',df.groupby(['method','pair'])[cols].mean().groupby(level=0).std().reset_index())
    if runs:
        export(out,'training',pd.concat(curves,ignore_index=True))
        export(out,'runs',pd.DataFrame(runs))
        effects=contrast(df)
        export(out,'paired_effects',effects)
        per_seed=effects.groupby(['seed','contrast'],sort=False)[cols].mean().reset_index()
        export(out,'effects_by_seed',per_seed)
        export(out,'effects',per_seed.groupby('contrast',sort=False)[cols].mean().reset_index())
        if df.seed.nunique()>1:
            export(out,'std_across_seeds',by_seed.groupby('method')[cols].std().reset_index())
            export(out,'effect_std_across_seeds',per_seed.groupby('contrast',sort=False)[cols].std().reset_index())
    print(by_seed[['seed','method','Qabf','Nabf','MI','VIF']].to_string(index=False))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=BASE/'dataset'/'test')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--checkpoint',choices=['best.pth','swin_fusion_final.pth'],default='swin_fusion_final.pth')
    p.add_argument('--expected',type=int)
    p.add_argument('--threads',type=int,default=2)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--study',type=Path,nargs='+',help='factorial run folders')
    source.add_argument('--method',action='append',help='repeat NAME=folder with results, native resolution')
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    cv2.setNumThreads(1)
    pairs=discover_source_pairs(a.input)
    if a.expected is not None and len(pairs)!=a.expected:
        raise ValueError(f'Expected {a.expected} pairs, discovered {len(pairs)}')
    out=a.out
    out.mkdir(parents=True,exist_ok=False)
    from importlib.metadata import version
    meta={'packages':{k:version(k) for k in ('torch','torchvision','timm','opencv-python','pillow','pandas','numpy','scipy','pytorch-msssim','matplotlib')},'source':str(a.input.resolve()), 'pairs':{r['name']:[digest(r[k]) for k in ('source_a','source_b')] for r in pairs},
          'checkpoint':a.checkpoint if a.study else None,'precision':'FP32' if a.study else 'external',
          'evaluation':'uint8 Y (OpenCV RGB2GRAY), full frame', 'threads':a.threads}
    rows,runs,curves=[],[],[]
    if a.study:
        reference=None
        seen=set()
        meta['roots']=[str(root.resolve()) for root in a.study]
        for root in a.study:
            batch=study_runs(root)
            runmeta=read_json(batch['A4']/'run_meta.json')
            config=runmeta['args'].copy()
            seed=config.pop('seed')
            config.pop('output_root')
            protocol=(config,runmeta['source_sha256'],runmeta['manifest_sha256'])
            if seed in seen or (reference and protocol!=reference):
                raise ValueError("Seed repeated or study protocols differ")
            reference=protocol
            seen.add(seed)
            meta['train']=config
            meta['train_val_sha256']=runmeta['manifest_sha256']
            for tag,run in batch.items():
                frame=pd.read_csv(run/'logs/epochs.csv')
                if len(frame)!=config['epochs'] or frame.skipped.sum():
                    raise ValueError(f"Training incomplete or skipped steps: {run}")
                part,stats=evaluate_run(pairs,run,tag,seed,out,a.device,a.checkpoint)
                curves.append(frame.assign(method=tag,seed=seed))
                rows.extend(part)
                runs.append(stats)
                print(seed,tag,len(part),flush=True)
    else:
        paths={}
        for item in a.method:
            tag,folder=item.split('=',1)
            if tag in paths or not tag or not all(c.isalnum() or c in '._-' for c in tag):
                raise ValueError('Use distinct alphanumeric names')
            paths[tag]=str(Path(folder).resolve())
            for pair in pairs:
                folder_out=out/'images'/'external'/pair['name']
                x,y=image(pair['source_a']),image(pair['source_b'])
                z=image(find_fused_image(folder,pair))
                if tag in ('sourceA','sourceB','prior','Q1','Q2'):
                    raise ValueError("Reserved method name")
                save(folder_out/'sourceA.png',x)
                save(folder_out/'sourceB.png',y)
                save(folder_out/f'{tag}.png',z)
                rows.append(dict(seed='external',pair=pair['name'],method=tag,**metrics(x,y,z)))
        meta['external']=paths
    meta['code_sha256']={f.name:digest(f) for f in [Path(__file__),BASE/'scripts'/'factorial.py',
                         BASE/'predictor.py',*sorted((BASE/'.metric-work').glob('*.py'))]}
    (out/'protocol.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf8')
    summarize(out,pd.DataFrame(rows),runs,curves)


if __name__=='__main__':
    main()
