"""P0-P3: encoder prior with F3 and full BGDA held fixed."""
import argparse
import gc
import os
from pathlib import Path
import sys
from screen_fcgca import BASE, DEFAULT as SCREEN, FEATURES, read, digest, lock
from phase2_train import ROOT as PREVIOUS, SEEDS

ROOT=BASE/'experiments'/'prior_ablation_256'
GROUPS={'P0':[False,False,0.,1.0],'P1':[True,False,0.,1.0],
        'P2':[True,False,0.,1.5],'P3':[True,True,2.,1.5]}
FACTORS=['use_semantic_prior','use_deeplab','prior_lam','prior_gamma']
CONTRASTS={'P3-P2':[0,0,-1,1],'P1-P0':[-1,1,0,0],'P2-P1':[0,-1,1,0],
           'P3-P0':[-1,0,0,1],'P3-P1':[0,-1,0,1],'P2-P0':[-1,0,1,0]}


def reference(seed):
    return PREVIOUS/read(PREVIOUS/f's{seed}/runs.json')['A9']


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
        ref=reference(seed)
        verify({'P3':ref},seed)
        meta=read(ref/'run_meta.json')
        if any(digest(Path(p))!=h for p,h in meta['source_sha256'].items()):
            raise ValueError('Training code changed')
        for sel,ck in [('last','swin_fusion_final.pth'),('best','best.pth')]:
            stats=read(PREVIOUS/sel/f's{seed}/A9/record.json')['stats']
            if digest(ref/'checkpoints'/ck)!=stats['weight_sha256']:
                raise ValueError('A9 weight changed')
            hashes[f'{seed}/{ck}']=stats['weight_sha256']
    root.mkdir(exist_ok=True,parents=True)
    lock(root/'plan.json',dict(groups=GROUPS,fields=FACTORS,seeds=list(SEEDS),
        primary='P3-P2 validation Qabf at epoch 8, Nabf guard, VIF and swap error',
        auxiliary='P1-P0 structure, P2-P1 gamma, P3-P0 full, P3-P1 modes, P2-P0 powered structure',
        sensitivity='minimum validation loss (earliest tie); no test selection',
        extra=prev['extra'],extra_hash=prev['extra_hash'],contrast_vectors=CONTRASTS,
        size=256,batch_size=2,amp='bf16',epochs=8,bottleneck='F3 sigmoid_residual',bgda='full',
        reused_P3=hashes,split_sha256=prev['split_sha256'],trainer_sha256=digest(Path(__file__))))
    lock(root/'split.json',split)
    print('P3 reference verified across seeds 45-47. Data and source hashes matched.',flush=True)


def verify(runs,seed):
    ref=reference(seed)
    old=read(ref/'run_meta.json')
    baseline=old['args']
    expected=read(ref/'logs/init_hashes.json')
    shared={k:v for k,v in expected.items() if not k.startswith('semantic_prior.')}
    if (baseline['focus_gate']!='sigmoid_residual' or baseline['boundary_attn_mode']!='full'
        or baseline['bottleneck_attn_mode']!='focus_competition' or baseline['prior_semantic_mode']!='edge'
        or not baseline['paired_init'] or not baseline['skip_test'] or baseline['seed']!=seed):
        raise ValueError('Not an F3 + BGDA reference')
    for tag,run in runs.items():
        meta=read(run/'run_meta.json')
        args=meta['args']
        if ([args[k] for k in FACTORS]!=GROUPS[tag] or args['experiment_name']!=('A9' if tag=='P3' else tag)
            or {k:v for k,v in args.items() if k not in FACTORS+['experiment_name','output_root']}!=
               {k:v for k,v in baseline.items() if k not in FACTORS+['experiment_name','output_root']}
            or meta['manifest_sha256']!=old['manifest_sha256'] or meta['source_sha256']!=old['source_sha256']
            or meta['training']!=old['training'] or meta['environment']!=old['environment']
            or meta['model']['trainable_params']!=old['model']['trainable_params']):
            raise ValueError(f'Unexpected training configuration {run}')
        hashes=read(run/'logs/init_hashes.json')
        if {k:v for k,v in hashes.items() if not k.startswith('semantic_prior.')}!=shared:
            raise ValueError('Shared initialization changed')
        status=read(run/'logs/status.json')
        if status['epoch']!=8 or status['steps']!=344 or status['skipped']:
            raise ValueError(f'Incomplete training {run}')
    return len(shared)

def original_eca(seed):
    # Reconstruct the two Conv1d tensors from the original seed, never trained weights.
    import hashlib
    import torch
    import inspect
    from src.models.hybrid_fusion_net import HybridFusionNet
    cfg=read(reference(seed)/'run_meta.json')['args']
    expected=read(reference(seed)/'logs/init_hashes.json')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        template=HybridFusionNet(**{k:cfg[k] for k in inspect.signature(HybridFusionNet).parameters if k in cfg})
        keys=['em1.extra.0.conv.weight','em4.extra.0.conv.weight']
        eca={k:template.state_dict()[k].clone() for k in keys}
        for k,t in eca.items():
            if hashlib.sha256(t.numpy().tobytes()).hexdigest()!=expected[k]:
                raise ValueError(f'Cannot reconstruct initial ECA: {k}')
        return eca

def run_matched(main,seed,eca):
    # Scope the correction to this invocation without changing other experiments.
    import hashlib
    from src.models.hybrid_fusion_net import HybridFusionNet
    from unittest.mock import patch
    init=HybridFusionNet.init_paired
    def paired(model,requested):
        if requested!=seed:
            raise ValueError('Unexpected seed')
        init(model,seed)
        state=model.state_dict()
        for key,value in eca.items():
            state[key].copy_(value)
        expected=read(reference(seed)/'logs/init_hashes.json')
        for k,t in state.items():
            if not k.startswith('semantic_prior.') and hashlib.sha256(t.numpy().tobytes()).hexdigest()!=expected[k]:
                raise ValueError(f'Shared tensor mismatch before training {k}')
    with patch.object(HybridFusionNet,'init_paired',paired):
        main()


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
        runs={'P3':reference(seed)}
        for tag,(on,deep,lam,gamma) in GROUPS.items():
            if tag=='P3':
                continue
            sub=root/f's{seed}'/tag
            found=list(sub.glob('*/checkpoints/last.pt'))
            if len(found)>1:
                raise ValueError(f'Ambiguous run in {sub}')
            print(f'=== seed {seed} {tag} prior={on} lambda={lam} gamma={gamma} ===',flush=True)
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
                          '--bottleneck-attn-mode','focus_competition','--focus-gate','sigmoid_residual',
                          '--use-semantic-prior' if on else '--no-semantic-prior','--no-deeplab',
                          '--prior-lam',str(lam),'--prior-gamma',str(gamma)]
                sys.argv=cmd
                run_matched(main,seed,eca)
                gc.collect()
                torch.cuda.empty_cache()
            runs[tag]=next(sub.glob('*/checkpoints/swin_fusion_final.pth')).parents[1]
            print('Checked paired initial tensors',verify(runs,seed),flush=True)
        lock(root/f's{seed}/runs.json',{k:os.path.relpath(v,root) for k,v in runs.items()})
    print('Phase 3 training complete.',flush=True)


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
