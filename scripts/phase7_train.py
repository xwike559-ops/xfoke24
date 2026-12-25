"""Phase 7. Change only the spatial cue within B2, with a fixed off baseline."""
import argparse
import os
import gc
import sys
from pathlib import Path
from phase3_train import BASE, SCREEN, read, lock, digest, SEEDS, FEATURES, original_eca, run_matched
from phase6_train import ROOT as PREVIOUS, verify as verify_old

ROOT=BASE/'experiments/b2_spatial_256'
REUSE={'B0':'B0','B2':'B2'}
MODES={'B0':'none','B2':'spatial_only','BM':'spatial_mean','BS':'spatial_shift','BU':'spatial_ones'}
GROUPS={tag:[True,False,0.,1.5] for tag in MODES}
CONTRASTS={'B2-BM':[0,1,-1,0,0], 'B2-BS':[0,1,0,-1,0], 'B2-BU':[0,1,0,0,-1],
           'B2-B0':[-1,1,0,0,0], 'BM-B0':[-1,0,1,0,0], 'BS-B0':[-1,0,0,1,0],
           'BU-B0':[-1,0,0,0,1], 'BM-BU':[0,0,1,0,-1], 'BS-BM':[0,0,-1,1,0]}
CUSTOM=tuple(MODES[t] for t in MODES if t not in REUSE)

def effective_map(mode,b):
    import torch
    if mode=='spatial_mean':
        return b.mean((-2,-1),keepdim=True).expand_as(b)
    if mode=='spatial_shift':
        return torch.roll(b,(b.shape[-2]//2,b.shape[-1]//2),dims=(-2,-1))
    if mode=='spatial_ones':
        return torch.ones_like(b)
    return b

from contextlib import contextmanager
from unittest.mock import patch
@contextmanager
def variants():
    """Scoped extension. Save the actual mode in both CLI args and model metadata."""
    from src.models.hybrid_fusion_net import HybridFusionNet, BoundaryGuidedAttention
    import inspect
    init=HybridFusionNet.__init__
    sig=inspect.signature(init)
    fw=BoundaryGuidedAttention.forward
    add=argparse.ArgumentParser.add_argument
    def extended(parser,*args,**kw):
        if '--boundary-attn-mode' in args:
            kw['choices']=tuple(kw['choices'])+CUSTOM
        return add(parser,*args,**kw)
    def create(self,*args,**kwargs):
        bound=sig.bind(self,*args,**kwargs)
        mode=bound.arguments.get('boundary_attn_mode','none')
        if mode in CUSTOM:
            bound.arguments['boundary_attn_mode']='spatial_only'
        init(*bound.args,**bound.kwargs)
        if mode in CUSTOM:
            self.boundary_attn_mode=mode
            for layer in self.modules():
                if isinstance(layer,BoundaryGuidedAttention):
                    layer.experiment_mode=mode
    create.__signature__=sig
    def applied(self,x,boundary_map):
        mode=getattr(self,'experiment_mode',self.mode)
        return fw(self,x,effective_map(mode,boundary_map))
    with patch.object(HybridFusionNet,'__init__',create),patch.object(BoundaryGuidedAttention,'forward',applied),patch.object(argparse.ArgumentParser,'add_argument',extended):
        yield

def selftest():
    import torch
    from src.models.hybrid_fusion_net import BoundaryGuidedAttention
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(45)
        x=torch.randn(2,8,16,16)
        b=torch.rand(2,1,16,16)
        m=BoundaryGuidedAttention(8,mode='spatial_only').eval()
        flat=torch.stack([v.mean()*torch.ones_like(v) for v in b])
        shifted=torch.roll(b,(8,8),dims=(-2,-1))
        expected=[m(x,k) for k in (b,flat,shifted,torch.ones_like(b))]
        with variants():
            for mode,want in zip(('spatial_only',*CUSTOM),expected):
                m.experiment_mode=mode
                m.zero_grad(set_to_none=True)
                actual=m(x,b)
                torch.testing.assert_close(actual,want)
                actual.mean().backward()
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())

def ref(seed,tag):
    return PREVIOUS/read(PREVIOUS/f's{seed}/runs.json')[REUSE[tag]]

def verify(runs,seed):
    baseline=ref(seed,'B2')
    old=read(baseline/'run_meta.json')
    expected=read(baseline/'logs/init_hashes.json')
    for tag,run in runs.items():
        if tag in REUSE:
            verify_old({REUSE[tag]:run},seed)
        meta=read(run/'run_meta.json')
        args=dict(old['args'],experiment_name=REUSE.get(tag,tag),boundary_attn_mode=MODES[tag],output_root=meta['args']['output_root'])
        if args!=meta['args'] or any(old[k]!=meta[k] for k in ['manifest_sha256','source_sha256','environment','training']):
            raise ValueError(f'Mismatched run {tag}, {seed}')
        shared={k:v for k,v in expected.items() if tag!='B0' or not k.startswith(('bga1.','bga2.','bga3.'))}
        if read(run/'logs/init_hashes.json')!=shared:
            raise ValueError(f'Initial tensors not paired {tag} {seed}')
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
        primary='B2-BM: real vs spatially constant per-image per-stage mean, Qabf epoch 8. Guard Nabf/VIF/swap MAE.',
        secondary='B2-BS half roll both axes, B2-BU unit map, B0 off anchor; diagnose high-B inner top 10%, rest; compare frozen B2 substitutions separately.',
        sensitivity='minimum validation loss earliest tie; no test selection',
        extra=prev['extra'],extra_hash=prev['extra_hash'],contrast_vectors=CONTRASTS,
        size=256,batch_size=2,amp='bf16',epochs=8,prior='P2 I2 sum_log beta=1',bottleneck='same bidirectional MHA, alpha=1',bgda='dec3 dec2 dec1, alpha=1, beta=.5, no channel; cues modified AFTER resize per image before spatial gating',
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
        for tag,mode in MODES.items():
            if tag in REUSE:
                continue
            sub=root/f's{seed}'/tag
            found=list(sub.glob('*/checkpoints/last.pt'))
            if len(found)>1:
                raise ValueError(f'Ambiguous run in {sub}')
            print(f'=== seed {seed} {tag} BGDA={mode} ===',flush=True)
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
                          '--feature-attn-config',FEATURES,'--boundary-attn-mode',mode,
                          '--bottleneck-attn-mode','focus_competition','--focus-gate','sigmoid_residual','--focus-competition-residual','pure',
                          '--use-semantic-prior','--no-deeplab',
                          '--prior-bias-mode','sum_log','--prior-lam','0.0','--prior-gamma','1.5']
                sys.argv=cmd
                with variants():
                    run_matched(main,seed,eca)
                gc.collect()
                torch.cuda.empty_cache()
            runs[tag]=next(sub.glob('*/checkpoints/swin_fusion_final.pth')).parents[1]
            print('Checked paired initial tensors',verify(runs,seed),flush=True)
        lock(root/f's{seed}/runs.json',{k:os.path.relpath(v,root) for k,v in runs.items()})
    print('Phase 7 training complete.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args()
    os.chdir(BASE)
    root=args.root.resolve()
    selftest()
    setup(root)
    if not args.prepare_only:
        train(root)
