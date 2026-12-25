"""Phase 1. Run from project root using the MultiFusion environment."""
import argparse
import gc
import hashlib
import json
import shutil
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from factorial import FEATURES

GROUPS = {"F0": None, "F1": "sigmoid_value", "F2": "softmax_value",
          "F3": "sigmoid_residual", "F4": "softmax_residual", "F5": "fixed_residual"}
SEEDS = (42,43,44)
DEFAULT = BASE/'experiments'/'fcgca_screen_256'
POLICY = dict(groups=GROUPS,seeds=list(SEEDS),epochs=8,size=256,batch=2,amp="bf16",
              bgda="full",residual="pure",alpha=1.0,temperature=1.0,features=FEATURES,
              primary="validation Qabf, fixed epoch 8",guard="Nabf (lower), VIF, MI, swap_mae",
              sensitivity="minimum validation loss, earliest tie",
              contrasts=["F2-F1","F4-F3","F4-F2","F3-F1","F4-F5","F4-F0","F1-F0","F2-F0","F3-F0","F5-F0"],
              selection="Compare paired Qabf with F0 and fixed gates. Check consistency across seeds, scenes, artifact and swap costs. No test selection.")


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def lock(p, value):
    if p.exists():
        if read(p)!=value:
            raise ValueError(f'Changed protocol or inputs: {p}')
    else:
        p.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf8')


def prepare(root):
    from PIL import Image
    import numpy as np
    def preview(p):
        with Image.open(p) as im:
            return np.asarray(im.convert('L').resize((64,64)),dtype=float).reshape(-1)
    pairs = {d:[BASE/'dataset'/d/f'pair{i}' for i in range(1,n+1)] for d,n in [('train',100),('val',15)]}
    names = ['A.jpg','B.jpg']
    avgs = [np.mean([preview(p/k) for k in names],axis=0) for d in pairs.values() for p in d]
    corr = np.corrcoef(avgs)[:100,100:]
    remove = np.where(corr.max(axis=1)>.98)[0]
    if len(remove)!=15 or len(set(corr[remove].argmax(axis=1)))!=15:
        raise ValueError('Review scene exclusion list for new data')
    excluded = [dict(train=pairs['train'][i].name,val=pairs['val'][corr[i].argmax()].name,
                     corr=float(corr[i].max())) for i in remove]
    pairs['train'] = [p for i,p in enumerate(pairs['train']) if i not in remove]
    hashes = {}
    for d,paths in pairs.items():
        for p in paths:
            dest = root/'data'/d/p.name
            dest.mkdir(exist_ok=True,parents=True)
            for k in names:
                src=p/k
                if not (dest/k).exists():
                    shutil.copyfile(src,dest/k)
                sha=digest(src)
                if digest(dest/k)!=sha or sha in hashes.values():
                    raise ValueError(f'Duplicate or changed data {src}')
                hashes[src.relative_to(BASE/'dataset').as_posix()]=sha
    if set(hashes)!=set(p.relative_to(root/'data').as_posix() for p in (root/'data').rglob('*') if p.is_file()):
        raise ValueError("Unexpected file in screening data")
    lock(root/'split.json',dict(excluded=excluded,canonical_files=hashes,
        max_kept_train_val_corr=float(np.delete(corr,remove,axis=0).max())))
    lock(root/'plan.json',dict(**POLICY,split_sha256=digest(root/'split.json'),
         code={str(p.relative_to(BASE)):digest(p) for p in [*sorted((BASE/'src').rglob('*.py')),Path(__file__),BASE/'scripts/factorial.py']}))


def verify(runs,seed):
    hashes={}
    control=None
    for tag,run in runs.items():
        meta=read(run/'run_meta.json')
        cfg=meta['args'].copy()
        gate=GROUPS[tag]
        if (cfg.pop('focus_gate')!=(gate or 'sigmoid_value') or
            cfg.pop('bottleneck_attn_mode')!=('focus_competition' if gate else 'true_cross') or
            cfg['boundary_attn_mode']!='full' or cfg['seed']!=seed or not cfg['paired_init'] or
            cfg.pop('experiment_name')!=tag or meta['training']['amp']!='bf16' or not cfg['skip_test']):
            raise ValueError(f'Unexpected model {run}')
        cfg.pop('output_root')
        protocol=(cfg,meta['manifest_sha256'],meta['source_sha256'])
        if control and control!=protocol:
            raise ValueError(f'Protocol mismatch {run}')
        control=protocol
        for name,h in read(run/'logs/init_hashes.json').items():
            name=name.replace('cross_fuse.ffn.','cross_fuse.fusion.')
            if hashes.setdefault(name,h)!=h:
                raise ValueError(f'Unmatched initialization {name}')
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
        for tag,gate in GROUPS.items():
            sub=root/f's{seed}'/tag
            found=list(sub.glob('*/checkpoints/last.pt'))
            if len(found)>1:
                raise ValueError(f'Ambiguous checkpoints in {sub}')
            print(f'=== seed {seed}  {tag}  {gate or "true_cross"} ===',flush=True)
            if not found or not (found[0].parent/'swin_fusion_final.pth').exists():
                cmd=['start.py','--epochs','8']
                if found:
                    cmd+=['--resume',str(found[0])]
                else:
                    cmd+=['--output-root',str(sub),'--experiment-name',tag,'--device','cuda',
                          '--train-dir',str(root/'data/train'),'--val-dir',str(root/'data/val'),
                          '--skip-test','--tensorboard','--seed',str(seed),'--paired-init',
                          '--img-size','256','--batch-size','2','--amp','bf16',
                          '--feature-attn-config',FEATURES,'--boundary-attn-mode','full',
                          '--bottleneck-attn-mode','focus_competition' if gate else 'true_cross',
                          '--focus-gate',gate or 'sigmoid_value']
                sys.argv=cmd
                main()
                gc.collect()
                torch.cuda.empty_cache()
            runs[tag]=next(sub.glob('*/checkpoints/swin_fusion_final.pth')).parents[1]
            print('Checked paired initial tensors', verify(runs,seed),flush=True)
        lock(root/f's{seed}/runs.json',{k:str(v.relative_to(root)) for k,v in runs.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args()
    root=args.root.resolve()
    root.mkdir(exist_ok=True,parents=True)
    prepare(root)
    print('Split frozen, 85 train and 15 validation pairs.',flush=True)
    if not args.prepare_only:
        train(root)
