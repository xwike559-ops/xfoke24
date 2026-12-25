"""Phase 4. Experiment-only window injection modes with explicit run metadata."""
import argparse
import os
import gc
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from phase3_train import BASE, SCREEN, ROOT as PREVIOUS, read, lock, digest, SEEDS, FEATURES, original_eca, run_matched, verify as verify_old

ROOT=BASE/'experiments/injection_ablation_256'
REUSE={'I0':'P0','I2':'P2'}
GROUPS={'I0':[False,False,0.,1.],'I1':[True,False,0.,1.5],
        'I2':[True,False,0.,1.5],'I3':[True,False,0.,1.5]}
MODES={'I0':'sum_log','I1':'feature_out','I2':'sum_log','I3':'key_log1p'}
CONTRASTS={'I2-I1':[0,-1,1,0],'I1-I0':[-1,1,0,0],'I2-I0':[-1,0,1,0],
           'I3-I1':[0,-1,0,1],'I2-I3':[0,0,1,-1],'I3-I0':[-1,0,0,1]}

def ref(seed,tag):
    return PREVIOUS/read(PREVIOUS/f's{seed}/runs.json')[REUSE[tag]]

@contextmanager
def injection():
    """Scope to this process. The normal project defaults and previous trials stay intact."""
    import torch
    from src.models.swin2d_parts import WindowAttention
    original=WindowAttention.forward
    bias=WindowAttention._semantic_bias
    add=argparse.ArgumentParser.add_argument
    def extend(parser,*args,**kw):
        if '--prior-bias-mode' in args:
            kw['choices']=tuple(kw['choices'])+('feature_out','key_log1p')
        return add(parser,*args,**kw)
    def scores(layer,M_win,eps=1e-6):
        if M_win is not None and layer.prior_bias_mode=='key_log1p':
            p=M_win.reshape(M_win.shape[0],-1).clamp(0.,1.)
            return torch.log1p(p[:,None,None,:])
        return bias(layer,M_win,eps)
    def forward(layer,x,mask=None,M_win=None):
        if M_win is not None and layer.prior_bias_mode=='feature_out':
            y=original(layer,x,mask=mask,M_win=None)
            p=M_win.reshape(*x.shape[:2],1).clamp(0.,1.)
            return y*(1.+layer.prior_beta*p).to(y.dtype)
        return original(layer,x,mask=mask,M_win=M_win)
    with patch.object(WindowAttention,'forward',forward),patch.object(WindowAttention,'_semantic_bias',scores),patch.object(argparse.ArgumentParser,'add_argument',extend):
        yield

def selftest():
    import torch
    from src.models.swin2d_parts import WindowAttention
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1234)
        m=WindowAttention(8,2,2).eval()
        x=torch.randn(2,4,8)
        p=torch.rand(2,4,1)
        mask=torch.zeros(2,4,4)
        mask[0,:,3]=-100.
        base=m(x,mask=mask)
        standard=m(x,mask=mask,M_win=p)
        with injection():
            torch.testing.assert_close(m(x,mask,p),standard,atol=0,rtol=0)
            torch.testing.assert_close(m(x,mask,torch.ones_like(p)*.37),base)
            m.prior_bias_mode='feature_out'
            torch.testing.assert_close(m(x,mask,p),base*(1+p))
            m.prior_bias_mode='key_log1p'
            torch.testing.assert_close(m(x,mask,torch.ones_like(p)*.37),base)
            captured=[]
            h=m.softmax.register_forward_hook(lambda mod,args,y:captured.append(y))
            m(x,mask)
            z=m(x,mask,p)
            h.remove()
            expected=captured[0]*(1+p[:,None,:,0][:,:,None,:])
            torch.testing.assert_close(captured[1],expected/expected.sum(-1,keepdim=True))
            assert (z-base).abs().max()>1e-6
            z.mean().backward()
            assert torch.isfinite(m.qkv.weight.grad).all()

def verify(runs,seed):
    baseline=ref(seed,'I2')
    old=read(baseline/'run_meta.json')
    expected=read(baseline/'logs/init_hashes.json')
    for tag,run in runs.items():
        if tag in REUSE:
            verify_old({REUSE[tag]:run},seed)
        meta=read(run/'run_meta.json')
        args=dict(old['args'],experiment_name=REUSE.get(tag,tag),prior_bias_mode=MODES[tag],
             use_semantic_prior=GROUPS[tag][0],prior_gamma=GROUPS[tag][3],output_root=meta['args']['output_root'])
        if args!=meta['args'] or any(old[k]!=meta[k] for k in ['manifest_sha256','source_sha256','environment','training']):
            raise ValueError(f'Mismatched run {tag}, {seed}')
        if meta['model']['trainable_params']!=4356128 or read(run/'logs/init_hashes.json')!=expected:
            raise ValueError('Not matched at initialization')
        status=read(run/'logs/status.json')
        if status['epoch']!=8 or status['steps']!=344 or status['skipped']:
            raise ValueError('Incomplete run')
    return len(expected)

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
        primary='I2-I1 validation Qabf epoch 8; guard Nabf, VIF and swap MAE',
        secondary='I3-I1 matched 1+p multiplier on keys vs output; I2-I3 attention formula; each vs I0',
        sensitivity='minimum validation loss earliest tie; no test selection',
        extra=prev['extra'],extra_hash=prev['extra_hash'],contrast_vectors=CONTRASTS,
        size=256,batch_size=2,amp='bf16',epochs=8,bottleneck='F3 sigmoid_residual',bgda='full',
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
        for tag,(on,deep,lam,gamma) in GROUPS.items():
            if tag in REUSE:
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
                          '--prior-bias-mode',MODES[tag],'--prior-lam',str(lam),'--prior-gamma',str(gamma)]
                sys.argv=cmd
                with injection():
                    run_matched(main,seed,eca)
                gc.collect()
                torch.cuda.empty_cache()
            runs[tag]=next(sub.glob('*/checkpoints/swin_fusion_final.pth')).parents[1]
            print('Checked paired initial tensors',verify(runs,seed),flush=True)
        lock(root/f's{seed}/runs.json',{k:os.path.relpath(v,root) for k,v in runs.items()})
    print('Phase 4 training complete.',flush=True)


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
