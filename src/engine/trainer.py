"""AMP training with epoch-atomic, weights_only compatible resume files."""
import csv
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm


def save_atomic(payload, path):
    stage = path.with_suffix(".partial")
    torch.save(payload, stage)
    os.replace(stage, path)


def rng_state(generator):
    kind, keys, index, has_gauss, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(kind, keys.tolist(), index, has_gauss, cached),
                cpu=torch.get_rng_state(), shuffle=generator.get_state() if generator else None,
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state, generator):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    if generator and state["shuffle"] is not None:
        generator.set_state(state["shuffle"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def resolve_amp(amp, device):
    if amp == 'auto':
        amp = ('bf16' if torch.cuda.is_bf16_supported() else 'fp16') if device.type == 'cuda' else 'off'
    if amp != 'off' and device.type != 'cuda':
        raise ValueError("Use --amp off on CPU")
    if amp == 'bf16' and not torch.cuda.is_bf16_supported():
        raise ValueError("Device does not support BF16")
    return amp


def write_history(run, history):
    path = run / 'logs' / 'epochs.csv'
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    os.replace(tmp, path)


def train_model(model, train_loader, val_loader, criterion, optimizer, device, num_epochs=10,
                *, run_dir=None, config=None, resume=None, dataset_hash=None):
    cfg = config or {}
    device = torch.device(device)
    amp = resolve_amp(cfg.get('amp', 'off'), device)
    dtype = torch.bfloat16 if amp == 'bf16' else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=(amp == 'fp16'))
    accum = cfg.get('accum_steps', 1)
    if not len(train_loader) or not len(val_loader) or accum < 1:
        raise ValueError("Empty train/validation loader or invalid accumulation")
    run = Path(run_dir) if run_dir else None
    history, best, best_epoch, steps = [], float('inf'), 0, 0
    generator = train_loader.generator
    if resume is not None:
        if resume['dataset_hash'] != dataset_hash or resume['amp'] != amp:
            raise ValueError('Dataset or AMP mode differs from checkpoint')
        model.load_state_dict(resume.pop('model'))
        optimizer.load_state_dict(resume.pop('optimizer'))
        scaler.load_state_dict(resume['scaler'])
        history, best = resume['history'], resume['best']
        best_epoch, steps = resume['best_epoch'], resume['steps']
        if num_epochs <= resume['epoch']:
            raise ValueError('--epochs must be greater than completed epochs')
    tb = None
    if run:
        (run/'logs').mkdir(exist_ok=True, parents=True)
        (run/'checkpoints').mkdir(exist_ok=True, parents=True)
        if cfg.get('tensorboard', False):
            from torch.utils.tensorboard import SummaryWriter
            tb = SummaryWriter(str(run/'logs'/'tb'), purge_step=len(history)+1 if history else None)
    if resume:
        restore_rng(resume['rng'], generator)
    print(f'Training from epoch {len(history)+1} / {num_epochs}, precision={amp}, accum={accum}', flush=True)

    def one_pass(loader, train):
        nonlocal steps
        model.train(train)
        if train:
            optimizer.zero_grad(set_to_none=True)
        sums, samples, skipped = None, 0, 0
        bar = tqdm(loader, desc='train' if train else 'val', disable=not os.isatty(2), mininterval=1)
        for i, (a,b) in enumerate(bar):
            a,b = a.to(device), b.to(device)
            with torch.set_grad_enabled(train):
                with torch.autocast(device.type, dtype=dtype, enabled=amp != 'off'):
                    fused, mask, _ = model(a,b)
                # SSIM, gradient and logarithmic reductions stay in FP32.
                losses = criterion(a,b,fused.float(),mask.float())
                loss = losses[0]
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Non-finite loss at batch {i}')
                if train:
                    window = min(accum, len(loader)-(i//accum)*accum)
                    scaler.scale(loss/window).backward()
                    if (i+1)%accum == 0 or i+1 == len(loader):
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=not scaler.is_enabled())
                        scale = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        if scaler.get_scale() < scale:
                            skipped += 1
                        else:
                            steps += 1
                        optimizer.zero_grad(set_to_none=True)
            values = torch.stack([x.detach().float() for x in losses]) * len(a)
            sums = values if sums is None else sums + values
            samples += len(a)
        if train and skipped == (len(loader)+accum-1)//accum:
            raise FloatingPointError("All optimizer steps skipped")
        names = (['loss','detail','ssim','struct','gradient','tv_edge','binary','tv']
                 if len(sums)==8 else ['loss','gradient','intensity','mask'])
        prefix = 'train_' if train else 'val_'
        return {prefix+k:v for k,v in zip(names, (sums/samples).tolist())}, skipped

    try:
        for epoch in range(len(history)+1,num_epochs+1):
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            train, skipped = one_pass(train_loader, True)
            elapsed = time.perf_counter()-start
            val, _ = one_pass(val_loader, False)
            seconds = time.perf_counter()-start
            row = dict(epoch=epoch, **train, **val, lr=optimizer.param_groups[0]['lr'],
                       steps=steps, skipped=skipped, seconds=seconds,
                       train_pairs_s=len(train_loader.dataset)/elapsed,
                       peak_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else 0)
            history.append(row)
            better = val['val_loss'] < best
            if better:
                best, best_epoch = val['val_loss'], epoch
            if run:
                ck = run/'checkpoints'
                state = dict(version=1, epoch=epoch, steps=steps, model=model.state_dict(),
                             optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), amp=amp,
                             best=best, best_epoch=best_epoch, history=history, config=cfg,
                             dataset_hash=dataset_hash, rng=rng_state(generator))
                save_atomic(state, ck/'last.pt')
                if better:
                    save_atomic(model.state_dict(), ck/'best.pth')
                write_history(run,history)
                status = dict(row, best_epoch=best_epoch, best_val=best, amp=amp)
                (run/'logs'/'status.json').write_text(json.dumps(status,indent=2),encoding='utf8')
                if tb:
                    for key, value in row.items():
                        tb.add_scalar(key, value, epoch)
                    tb.flush()
            print(f"Epoch {epoch}/{num_epochs} train={train['train_loss']:.6f} val={val['val_loss']:.6f} "
                  f"best={best_epoch} peak={row['peak_mib']:.0f}MiB {seconds:.1f}s",flush=True)
    finally:
        if tb:
            tb.close()
    return model

