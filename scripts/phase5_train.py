"""Phase 5: direct versus query-subtracted cross attention, crossed with output gating."""
import argparse
import os
import gc
import sys
from pathlib import Path
from phase3_train import BASE, SCREEN, ROOT as PREVIOUS, read, lock, digest, SEEDS, FEATURES, original_eca, run_matched, verify as verify_old

ROOT=BASE/'experiments/residual_ablation_256'
REUSE={'R3':'P2'}
GROUPS={t:[True,False,0.,1.5] for t in ('R0','R1','R2','R3')}
MODES={'R0':['direct','fixed_residual'],'R1':['pure','fixed_residual'],
       'R2':['direct','sigmoid_residual'],'R3':['pure','sigmoid_residual']}
CONTRASTS={'R3-R2':[0,0,-1,1],'R1-R0':[-1,1,0,0],'interaction':[1,-1,-1,1],
           'R3-R1':[0,-1,0,1],'R2-R0':[-1,0,1,0],'mean_residual':[-.5,.5,-.5,.5]}

def ref(seed,tag):
    return PREVIOUS/read(PREVIOUS/f's{seed}/runs.json')[REUSE[tag]]

def verify(runs,seed):
    baseline=ref(seed,'R3')
    old=read(baseline/'run_meta.json')
    expected=read(baseline/'logs/init_hashes.json')
    for tag,run in runs.items():
        if tag in REUSE:
            verify_old({REUSE[tag]:run},seed)
        meta=read(run/'run_meta.json')
        args=dict(old['args'],experiment_name=REUSE.get(tag,tag),focus_gate=MODES[tag][1],focus_competition_residual=MODES[tag][0],
             use_semantic_prior=GROUPS[tag][0],prior_gamma=GROUPS[tag][3],output_root=meta['args']['output_root'])
        if args!=meta['args'] or any(old[k]!=meta[k] for k in ['manifest_sha256','source_sha256','environment','training']):
            raise ValueError(f'Mismatched run {tag}, {seed}')
        gated=MODES[tag][1]=='sigmoid_residual'
        shared={k:v for k,v in expected.items() if gated or not k.startswith('cross_fuse.quality_')}
        if meta['model']['trainable_params']!=(4356128 if gated else 4336110) or read(run/'logs/init_hashes.json')!=shared:
            raise ValueError('Not matched at initialization')
        status=read(run/'logs/status.json')
        if status['epoch']!=8 or status['steps']!=344 or status['skipped']:
            raise ValueError('Incomplete run')
    return {k:len(read(run/'logs/init_hashes.json')) for k,run in runs.items()}

def setup(root):
    prev=read(PREVIOUS/'plan.json')
    split=read(SCREEN/'split.json')
    source=SCREEN/'data'
    if (digest(SCREEN/'split.json')!=prev['split_sha256'] or
        {p.relative_to(source).as_posix():digest(p) for p in source.rglob('*') if p.is_file()}!=split['canonical_files']
        or any(digest(BASE/p)!=h for p,h in prev['extra_hash'].items())):
        raise ValueError('Input changed')
    hashes={}
    for seed in SEEDS:
        verify({t:ref(seed,t) for t in REUSE},seed)
        for tag,old in REUSE.items():
            run=ref(seed,tag)
            meta=read(run/'run_meta.json')
            if any(digest(Path(p))!=h for p,h in meta['source_sha256'].items()):
                raise ValueError('Source changed')
            for sel,ck in [('last','swin_fusion_final.pth'),('best','best.pth')]:
                st=read(PREVIOUS/sel/f's{seed}'/old/'record.json')['stats']
                if digest(run/'checkpoints'/ck)!=st['weight_sha256']:
                    raise ValueError('Reference weight changed')
                hashes[f'{tag}/{seed}/{ck}']=st['weight_sha256']
    root.mkdir(exist_ok=True,parents=True)
    lock(root/'plan.json',dict(groups=GROUPS,modes=MODES,seeds=list(SEEDS),
        primary='R3-R2 learned gating pure vs direct validation Qabf epoch 8; guard Nabf, VIF and swap MAE',
        secondary='R1-R0 fixed gates, interaction=(R3-R2)-(R1-R0), gate effects by construction, mean residual',
        sensitivity='minimum validation loss earliest tie; no test selection',
        extra=prev['extra'],extra_hash=prev['extra_hash'],contrast_vectors=CONTRASTS,
        size=256,batch_size=2,amp='bf16',epochs=8,prior='P2 I2 sum_log beta=1',bottleneck='same bidirectional MHA, alpha=1',bgda='full',
        reused=hashes,split_sha256=prev['split_sha256'],trainer_sha256=digest(Path(__file__)),
        helper_sha256=digest(BASE/'scripts/phase3_train.py')))
    lock(root/'split.json',split)
    print('Verified previous weights, split and source hashes.',flush=True)

def train(root):
    import cv2
    import torch
    from src.main import main
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA BF16 unavailable')
    for seed in SEEDS:
        eca=original_eca(seed)
        runs={t:ref(seed,t) for t in REUSE}
        for tag,(residual,gate) in MODES.items():
            if tag in REUSE:
                continue
            sub=root/f's{seed}'/tag
            found=list(sub.glob('*/checkpoints/last.pt'))
            if len(found)>1:
                raise ValueError(f'Ambiguous run in {sub}')
            print(f'=== seed {seed} {tag} residual={residual} gate={gate} ===',flush=True)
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
                          '--feature-attn-config',FEATURES,'--boundary-attn-mode','full',
                          '--bottleneck-attn-mode','focus_competition','--focus-gate',gate,'--focus-competition-residual',residual,
                          '--use-semantic-prior','--no-deeplab',
                          '--prior-bias-mode','sum_log','--prior-lam','0.0','--prior-gamma','1.5']
                sys.argv=cmd
                run_matched(main,seed,eca)
                gc.collect()
                torch.cuda.empty_cache()
            runs[tag]=next(sub.glob('*/checkpoints/swin_fusion_final.pth')).parents[1]
            print('Checked paired initial tensors',verify(runs,seed),flush=True)
        lock(root/f's{seed}/runs.json',{k:os.path.relpath(v,root) for k,v in runs.items()})
    print('Phase 5 training complete.',flush=True)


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
