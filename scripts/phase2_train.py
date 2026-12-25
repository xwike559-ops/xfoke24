"""Paired F3 x BGDA, with fresh matched runs. Start from project root."""
import argparse
import gc
import json
import sys
import os
from pathlib import Path
import numpy as np
from PIL import Image
from screen_fcgca import BASE, DEFAULT as SCREEN, FEATURES, read, digest, lock

ROOT=BASE/'experiments'/'fcgca_bgda_phase2'
SEEDS=(45,46,47)
GROUPS={'A6':['true_cross','none'],'A7':['true_cross','full'],
        'A8':['focus_competition','none'],'A9':['focus_competition','full']}
GATES={tag:'sigmoid_residual' if b=='focus_competition' else 'sigmoid_value'
       for tag,(b,g) in GROUPS.items()}
CONTRASTS={'A9-A7':[-0,-1,0,1],'A8-A6':[-1,0,1,0],'A7-A6':[-1,1,0,0],'A9-A8':[0,0,-1,1],
           'interaction':[1,-1,-1,1],'F3_mean':[-.5,-.5,.5,.5],'BGDA_mean':[-.5,.5,-.5,.5]}
def setup(root):
    prior=read(SCREEN/'plan.json')
    split=read(SCREEN/'split.json')
    if digest(SCREEN/'split.json')!=prior['split_sha256'] or any(digest(BASE/k)!=v for k,v in prior['code'].items()):
        raise ValueError('Training code or phase 1 split changed')
    source=SCREEN/'data'
    if {p.relative_to(source).as_posix():digest(p) for p in source.rglob('*') if p.is_file()}!=split['canonical_files']:
        raise ValueError('Input changed')
    def avg(folder):
        a,b=[np.array(Image.open(folder/name).convert('L').resize((64,64)),dtype=float).ravel() for name in ('A.jpg','B.jpg')]
        return (a+b)*.5
    canonical=sorted(source.glob('*/pair*'))
    extra=[BASE/'dataset/val/tmp'/f'pair{i}' for i in range(21,29)]
    corr=np.corrcoef([avg(p) for p in canonical+extra])
    if len(canonical)!=100 or not np.isfinite(corr).all() or corr[-8:,:100].max()>=.98:
        raise ValueError('Review extra scenes')
    for i in range(8):
        peers=np.flatnonzero(corr[100+i,100:]>.98).tolist()
        if peers!=[i//2*2,i//2*2+1]:
            raise ValueError('Unexpected scene clusters')
    root.mkdir(exist_ok=True,parents=True)
    lock(root/'plan.json',dict(groups=GROUPS,focus_gate=GATES,seeds=list(SEEDS),
        primary='A9-A7, fixed epoch 8, validation Qabf; check Nabf, VIF, swap MAE and seed changes',
        sensitivity='lowest validation loss, first epoch on tie, no test selection',
        extra='val/tmp pair21-28. Average the two variants per scene before the four scenes. Diagnostic only.',
        extra_max_correlation=float(corr[-8:,:100].max()),
        extra_hash={str(p.relative_to(BASE)):digest(p) for d in extra for p in [d/'A.jpg',d/'B.jpg']},
        contrast_vectors=CONTRASTS,epochs=8,amp='bf16',batch_size=2,size=256,alpha=1,residual='pure',
        screen_sha256=digest(SCREEN/'plan.json'),split_sha256=digest(SCREEN/'split.json'),
        trainer_sha256=digest(Path(__file__)),features=FEATURES))
    lock(root/'split.json',split)
    print('Matched phase-1 inputs. 85 train / 15 validation. Supplementary 8 variants grouped into 4 scenes.',flush=True)


def verify(runs,seed):
    hashes={}
    expected=read(SCREEN/'s42/runs.json')
    reference=read(SCREEN/expected['F0']/'run_meta.json')
    ignored=['output_root','experiment_name','seed','focus_gate','bottleneck_attn_mode','boundary_attn_mode']
    base={k:v for k,v in reference['args'].items() if k not in ignored}
    for tag,run in runs.items():
        meta=read(run/'run_meta.json')
        config=meta['args']
        if not (config['seed']==seed and config['experiment_name']==tag
                and [config['bottleneck_attn_mode'],config['boundary_attn_mode']]==GROUPS[tag]
                and config['focus_gate']==GATES[tag] and meta['training']['amp']=='bf16'
                and config['paired_init'] and config['skip_test']
                and {k:v for k,v in config.items() if k not in ignored}==base
                and meta['manifest_sha256']==reference['manifest_sha256']
                and meta['source_sha256']==reference['source_sha256']):
            raise ValueError(f'Unexpected training configuration in {run}')
        for name,h in read(run/'logs/init_hashes.json').items():
            name=name.replace('cross_fuse.ffn.','cross_fuse.fusion.')
            if hashes.setdefault(name,h)!=h:
                raise ValueError(f'Initialization mismatch {tag} {name}')
        status=read(run/'logs/status.json')
        if status['epoch']!=8 or status['steps']!=344 or status['skipped']:
            raise ValueError(f'Incomplete training {run}')
    return len(hashes)


def train(root):
    import cv2
    import torch
    from src.main import main
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA BF16 unavailable')
    for seed in SEEDS:
        runs={}
        for tag,(b,g) in GROUPS.items():
            sub=root/f's{seed}'/tag
            found=list(sub.glob('*/checkpoints/last.pt'))
            if len(found)>1:
                raise ValueError(f'Ambiguous run in {sub}')
            print(f'=== seed {seed} {tag} {b} / {g} ===',flush=True)
            if found and not (found[0].parent/'swin_fusion_final.pth').exists():
                old=torch.load(found[0],map_location='cpu',weights_only=True)
                if old['epoch']==8:
                    from src.engine.trainer import save_atomic
                    save_atomic(old['model'],found[0].parent/'swin_fusion_final.pth')
                del old
            if not found or not (found[0].parent/'swin_fusion_final.pth').exists():
                cmd=['start.py','--epochs','8']
                if found:
                    cmd+=['--resume',str(found[0])]
                else:
                    cmd+=['--output-root',str(sub),'--experiment-name',tag,'--device','cuda',
                          '--train-dir',str(SCREEN/'data/train'),'--val-dir',str(SCREEN/'data/val'),
                          '--skip-test','--tensorboard','--seed',str(seed),'--paired-init',
                          '--img-size','256','--batch-size','2','--amp','bf16',
                          '--feature-attn-config',FEATURES,'--boundary-attn-mode',g,
                          '--bottleneck-attn-mode',b,'--focus-gate',GATES[tag]]
                sys.argv=cmd
                main()
                gc.collect()
                torch.cuda.empty_cache()
            runs[tag]=next(sub.glob('*/checkpoints/swin_fusion_final.pth')).parents[1]
            print('Checked paired initial tensors',verify(runs,seed),flush=True)
        lock(root/f's{seed}/runs.json',{k:str(v.relative_to(root)) for k,v in runs.items()})
    print('Phase 2 training complete.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args()
    os.chdir(BASE)
    root=args.root.resolve()
    setup(root)
    if not args.prepare_only:
        train(root)
