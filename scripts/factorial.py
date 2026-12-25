"""Paired two-factor comparison. Use a new root for every protocol or seed."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {"A4":("true_cross","none"), "A7":("true_cross","full"),
          "A8":("focus_competition","none"), "A9":("focus_competition","full")}
FEATURES = "stage1:eca_spatial,stage2:multiscale,stage3:spatial,stage4:eca"


def verify(runs):
    common = {}
    configs = []
    for group, run in runs.items():
        meta = json.loads((run/'run_meta.json').read_text(encoding='utf8'))
        args = meta['args'].copy()
        pair = args.pop('bottleneck_attn_mode'),args.pop('boundary_attn_mode')
        if pair != GROUPS[group] or not args['paired_init']:
            raise ValueError(f'Unexpected configuration in {run}')
        args.pop('experiment_name')
        args.pop('output_root')
        configs.append((args,meta['manifest_sha256'],meta['training']['amp'],meta['source_sha256']))
        hashes=json.loads((run/'logs/init_hashes.json').read_text(encoding='utf8'))
        for k,v in hashes.items():
            if common.setdefault(k,v)!=v:
                raise ValueError(f"Initial parameter mismatch: {k}")
    if any(c!=configs[0] for c in configs):
        raise ValueError("Uncontrolled differences between runs")
    return len(common)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--size",type=int,default=256)
    p.add_argument("--epochs",type=int,default=8)
    p.add_argument("--batch",type=int,default=2)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--amp",choices=["bf16","fp16","off"],default="bf16")
    p.add_argument("--continue-runs",action="store_true")
    a=p.parse_args()
    root=a.root.resolve()
    root.mkdir(exist_ok=a.continue_runs,parents=True)
    settings={k:v for k,v in vars(a).items() if k not in ("root","continue_runs")}
    plan=root/'plan.json'
    if plan.exists() and json.loads(plan.read_text())!=settings:
        raise ValueError("Use the original settings or select a new root")
    plan.write_text(json.dumps(settings,indent=2))
    runs={}
    for group,(b,g) in GROUPS.items():
        print(group,b,g,flush=True)
        sub=root/group
        found=list(sub.glob("*/checkpoints/last.pt"))
        if len(found)>1:
            raise ValueError(f'Multiple checkpoint candidates under {sub}')
        cmd=[sys.executable,"-u","start.py","--epochs",str(a.epochs)]
        if found:
            run=found[0].parents[1]
            if (run/'checkpoints/swin_fusion_final.pth').exists():
                runs[group]=run
                continue
            cmd+=["--resume",str(found[0])]
        else:
            cmd+=["--experiment-name",group,"--output-root",str(sub),"--seed",str(a.seed),
                  "--img-size",str(a.size),"--batch-size",str(a.batch),"--device","cuda",
                  "--amp",a.amp,"--paired-init","--tensorboard","--skip-test",
                  "--bottleneck-attn-mode",b,"--boundary-attn-mode",g,
                  "--feature-attn-config",FEATURES,"--focus-competition-mode","learned"]
        subprocess.run(cmd,cwd=ROOT,check=True)
        runs[group]=next(sub.glob("*/checkpoints/last.pt")).parents[1]
        verify(runs)
    print("Matched initialization across shared tensors. Unique keys:",verify(runs))
    (root/'runs.json').write_text(json.dumps({k:str(v.relative_to(root)) for k,v in runs.items()},indent=2))


if __name__=='__main__':
    main()
