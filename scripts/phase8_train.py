"""Phase 8. Binary and TV regularizers in the spatial-only B2 decoder."""
import argparse
import os
import gc
import sys
from pathlib import Path
from phase3_train import BASE, SCREEN, read, lock, digest, SEEDS, FEATURES, original_eca, run_matched
from phase6_train import ROOT as PREVIOUS, verify as verify_old

ROOT=BASE/'experiments/mask_loss_256'
WEIGHTS={'L00':(0.,0.),'L01':(0.,.02),'L10':(.05,0.),'L11':(.05,.02)}
MODES={k:'spatial_only' for k in WEIGHTS}
GROUPS={k:[True,False,0.,1.5] for k in WEIGHTS}
CONTRASTS={'L11-L01':[0,-1,0,1],'L11-L10':[0,0,-1,1],
           'L10-L00':[-1,0,1,0],'L01-L00':[-1,1,0,0],
           'L11-L00':[-1,0,0,1],'interaction':[1,-1,-1,1],
           'binary_main':[-.5,-.5,.5,.5],'tv_main':[-.5,.5,-.5,.5]}
from contextlib import contextmanager
from unittest.mock import patch
import csv

@contextmanager
def save_epochs():
    from src.engine import trainer
    original=trainer.save_atomic
    def save(payload,path):
        if path.name=='last.pt':
            original(payload['model'],path.parent/('epoch_%02d.pth'%payload['epoch']))
        original(payload,path)
    with patch.object(trainer,'save_atomic',save):
        yield

def reference(seed):
    return PREVIOUS/read(PREVIOUS/f's{seed}/runs.json')['B2']

def image_loss(row):
    return 2.*float(row['val_detail'])+.5*float(row['val_ssim'])

def selection(run):
    with (run/'logs/epochs.csv').open(encoding='utf-8-sig') as fp:
        rows=list(csv.DictReader(fp))
    assert [int(r['epoch']) for r in rows]==list(range(1,9))
    row=min(rows,key=image_loss)
    return int(row['epoch']),image_loss(row)

def checkpoint(run,which):
    assert which in ('last','common')
    return run/'checkpoints'/('swin_fusion_final.pth' if which=='last' else 'epoch_%02d.pth'%selection(run)[0])

def verify(runs,seed):
    baseline=reference(seed)
    old=read(baseline/'run_meta.json')
    expected=read(baseline/'logs/init_hashes.json')
    assert len(expected)==464
    for tag,run in runs.items():
        meta=read(run/'run_meta.json')
        b,t=WEIGHTS[tag]
        args=dict(old['args'],experiment_name=tag,w_mask_bin=b,w_mask_tv=t,output_root=meta['args']['output_root'])
        assert args==meta['args'] and all(old[k]==meta[k] for k in ('manifest_sha256','source_sha256','environment','training','model','semantic_prior')),(tag,seed)
        loss=meta['loss']['hparams']
        assert loss==dict(old['loss']['hparams'],w_mask_bin=b,w_mask_tv=t)
        assert read(run/'logs/init_hashes.json')==expected
        status=read(run/'logs/status.json')
        assert status['epoch']==8 and status['steps']==344 and not status['skipped']
        with (run/'logs/epochs.csv').open(encoding='utf-8-sig') as fp:
            for i,r in enumerate(csv.DictReader(fp),1):
                assert int(r['epoch'])==i and int(r['steps'])==43*i and int(r['skipped'])==0
                assert (run/'checkpoints'/f'epoch_{i:02d}.pth').exists()
                for side in ('train_','val_'):
                    def value(k):return float(r[side+k])
                    recon=2*value('detail')+.5*value('ssim')+b*value('binary')+t*value('tv')
                    assert abs(recon-value('loss'))<1e-6,(tag,i,side)
        selection(run)
    return {k:selection(r)[0] for k,r in runs.items()}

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
        run=reference(seed)
        verify_old({'B2':run},seed)
        meta=read(run/'run_meta.json')
        assert all(digest(Path(p))==h for p,h in meta['source_sha256'].items())
        assert meta['loss']['hparams']['w_detail']==2 and meta['loss']['hparams']['w_ssim']==.5
        hashes[str(seed)]=digest(run/'logs/init_hashes.json')
    root.mkdir(exist_ok=True,parents=True)
    lock(root/'plan.json',dict(groups=GROUPS,modes=MODES,seeds=list(SEEDS),
        weights=WEIGHTS,primary='Fixed epoch 8 Qabf. Binary conditional L11-L01 and TV conditional L11-L10. Inspect Nabf, VIF, source copies, extreme masks, swap MAE and mask TV/ambiguity.',
        secondary='L10-L00, L01-L00, L11-L00, factorial interaction and main effects. Group supplemental versions as four scenes at epoch 8.',
        sensitivity='common: earliest minimum of 2 val_detail + 0.5 val_ssim from raw validation terms, no regularizers. No test selection.',
        extra=prev['extra'],extra_hash=prev['extra_hash'],contrast_vectors=CONTRASTS,
        size=256,batch_size=2,amp='bf16',epochs=8,prior='P2 I2 sum_log beta=1',bottleneck='same bidirectional MHA, alpha=1',bgda='dec3 dec2 dec1, alpha=1, beta=.5, B2 real cue; spatial only',
        paired_reference_init=hashes,split_sha256=prev['split_sha256'],trainer_sha256=digest(Path(__file__)),
        helper_sha256=digest(BASE/'scripts/phase3_train.py')))
    lock(root/'split.json',split)
    print('Verified paired initial states, split and source hashes.',flush=True)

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
        runs={}
        for tag,mode in MODES.items():
            b,t=WEIGHTS[tag]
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
                          '--w-mask-bin',str(b),'--w-mask-tv',str(t),
                          '--feature-attn-config',FEATURES,'--boundary-attn-mode',mode,
                          '--bottleneck-attn-mode','focus_competition','--focus-gate','sigmoid_residual','--focus-competition-residual','pure',
                          '--use-semantic-prior','--no-deeplab',
                          '--prior-bias-mode','sum_log','--prior-lam','0.0','--prior-gamma','1.5']
                sys.argv=cmd
                with save_epochs():
                    run_matched(main,seed,eca)
                gc.collect()
                torch.cuda.empty_cache()
            runs[tag]=next(sub.glob('*/checkpoints/swin_fusion_final.pth')).parents[1]
            print('Verified 464 paired tensors and losses; common epochs',verify(runs,seed),flush=True)
        lock(root/f's{seed}/runs.json',{k:os.path.relpath(v,root) for k,v in runs.items()})
    print('Phase 8 training complete.',flush=True)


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
