import argparse
import random
import sys
from pathlib import Path

# 允许两种运行方式都能找到项目包：
# 1) python start.py
# 2) python src/main.py
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))


def seed_worker(worker_id):
    import torch
    import numpy as np
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def parse_args():
    """集中管理训练参数，方便每次调模型时直接从命令行覆盖。"""
    parser = argparse.ArgumentParser(description="Train and evaluate Swin fusion experiments.")

    # 实验命名与输出根目录。
    # 每次运行会自动创建 experiments/runs/<时间戳-实验名>/，不用再手动改图片名区分版本。
    parser.add_argument("--experiment-name", type=str, default="swin_fusion")
    parser.add_argument("--output-root", type=str, default="experiments/runs")

    # 数据集目录，目录结构默认是 dataset/train、dataset/val、dataset/test。
    # 如果换数据集，只需要在命令行传入新的路径。
    parser.add_argument("--train-dir", type=str, default="dataset/train")
    parser.add_argument("--val-dir", type=str, default="dataset/val")
    parser.add_argument("--test-dir", type=str, default="dataset/test")

    # 基础训练参数。
    # img-size 需要和 Swin 窗口/patch 设置兼容；batch-size 受显存影响最大。
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)

    # 优化器参数。当前使用 AdamW，调参时最常改 lr 和 weight-decay。
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    # device 默认使用 cuda；也可以手动传 --device cpu 或 --device cuda:0。
    parser.add_argument("--device", type=str, default="cuda")

    # 语义/结构先验 M 参数。
    # 默认启用当前完整 baseline；做无先验对照实验时使用 --no-semantic-prior。
    prior_group = parser.add_mutually_exclusive_group()
    prior_group.add_argument("--use-semantic-prior", dest="use_semantic_prior", action="store_true")
    prior_group.add_argument("--no-semantic-prior", dest="use_semantic_prior", action="store_false")
    parser.set_defaults(use_semantic_prior=True)
    parser.add_argument(
        "--prior-diff-mode",
        choices=("lap", "grad", "sobel", "local_contrast", "multiscale_focus"),
        default="lap",
    )
    parser.add_argument(
        "--prior-semantic-mode",
        choices=("edge", "gate", "weighted_sum", "adaptive"),
        default="edge",
    )
    parser.add_argument("--prior-lam", type=float, default=2.0)
    parser.add_argument("--prior-gamma", type=float, default=1.5)
    parser.add_argument("--prior-semantic-alpha", type=float, default=0.7)
    parser.add_argument("--prior-semantic-mu", type=float, default=0.5)
    parser.add_argument("--prior-beta", type=float, default=1.0)
    parser.add_argument(
        "--prior-bias-mode",
        choices=("sum_log", "sum", "product", "diff", "hybrid"),
        default="sum_log",
    )
    parser.add_argument("--learnable-prior", action="store_true")
    deeplab_group = parser.add_mutually_exclusive_group()
    deeplab_group.add_argument("--use-deeplab", dest="use_deeplab", action="store_true")
    deeplab_group.add_argument("--no-deeplab", dest="use_deeplab", action="store_false")
    parser.set_defaults(use_deeplab=True)
    parser.add_argument(
        "--deeplab-ckpt-path",
        type=str,
        default=None,
        help="Path to custom DeepLabv3 checkpoint. If provided, loads fine-tuned weights instead of official pretrained.",
    )

    parser.add_argument(
        "--bottleneck-attn-mode",
        choices=("pseudo", "true_cross", "focus_competition"),
        default="pseudo",
    )
    parser.add_argument(
        "--feature-attn-mode",
        choices=("baseline", "eca", "spatial", "eca_spatial", "multiscale", "eca_multiscale"),
        default="baseline",
        help="Stage guide attention upgrade. baseline keeps the current model unchanged.",
    )
    parser.add_argument(
        "--feature-attn-stages",
        type=str,
        default="all",
        help="Where to apply feature attention: all, none, stage1, stage2, stage3, stage4, stage23, or comma-separated values.",
    )
    parser.add_argument(
        "--feature-attn-config",
        type=str,
        default=None,
        help="Per-stage attention config, e.g. stage1:spatial,stage2:eca_spatial,stage3:eca_multiscale,stage4:eca. Overrides --feature-attn-mode/stages when set.",
    )
    parser.add_argument(
        "--mask-prior-mode",
        choices=("none", "concat", "gate", "concat_gate"),
        default="none",
        help="How to inject M_full before mask_head. none keeps the current mask decoder unchanged.",
    )
    parser.add_argument(
        "--mask-prior-alpha",
        type=float,
        default=1.0,
        help="Gate strength for mask-prior modes gate and concat_gate.",
    )
    parser.add_argument(
        "--mask-refine-mode",
        choices=("none", "residual", "edge"),
        default="none",
        help="Optional refinement before mask_head. edge uses img1/img2 gradient difference, not M_full.",
    )
    parser.add_argument(
        "--mask-refine-alpha",
        type=float,
        default=1.0,
        help="Edge cue strength for --mask-refine-mode edge.",
    )
    parser.add_argument(
        "--boundary-attn-mode",
        choices=("none", "spatial_only", "channel_only", "full"),
        default="none",
        help="Boundary-guided decoder attention mode. none keeps the current decoder unchanged.",
    )
    parser.add_argument(
        "--boundary-attn-alpha",
        type=float,
        default=1.0,
        help="Boundary gate modulation strength for BGDA.",
    )
    parser.add_argument(
        "--boundary-attn-beta",
        type=float,
        default=0.5,
        help="Boundary enhance conv output strength for BGDA.",
    )
    parser.add_argument(
        "--boundary-attn-stages",
        type=str,
        default="dec1,dec2,dec3",
        help="Which decoder levels to apply BGDA: all, none, dec1, dec2, dec3, or comma-separated.",
    )
    parser.add_argument(
        "--focus-competition-mode",
        choices=("energy", "learned", "hybrid"),
        default="learned",
        help="Focus-confidence computation mode for focus_competition bottleneck.",
    )
    parser.add_argument(
        "--focus-competition-alpha",
        type=float,
        default=1.0,
        help="Gating strength for focus-competition cross-attention.",
    )
    parser.add_argument(
        "--focus-competition-residual",
        choices=("pure", "direct"),
        default="pure",
        help="Residual form: pure (r=a-t) or direct (r=a).",
    )

    parser.add_argument("--focus-gate", default="sigmoid_value",
                        choices=("sigmoid_value", "softmax_value", "sigmoid_residual",
                                 "softmax_residual", "fixed_residual"))

    # 损失函数与权重。
    # improved 是当前主线版本；stable 保留为对照实验。
    parser.add_argument("--loss", choices=("improved", "stable"), default="improved")
    # ImprovedFusionLoss 参数：细节、结构相似性、mask 二值化、mask 平滑。
    parser.add_argument("--w-detail", type=float, default=2.0)
    parser.add_argument("--w-ssim", type=float, default=0.5)
    parser.add_argument("--w-struct", type=float, default=0.0,
                        help="Phase A: mask-aligned gradient structural fidelity weight.")
    parser.add_argument("--w-ms-grad", type=float, default=0.0,
                        help="Phase C: multi-scale Sobel gradient fidelity weight.")
    parser.add_argument("--w-mask-bin", type=float, default=0.05)
    parser.add_argument("--w-tv-edge", type=float, default=0.0,
                        help="Phase B: edge-aware mask TV weight.")
    parser.add_argument("--tv-edge-sigma", type=float, default=0.15,
                        help="Phase B: edge sensitivity for tv_edge (lower = sharper boundaries).")
    parser.add_argument("--w-mask-tv", type=float, default=0.02)
    # StableFusionLoss 参数：梯度、强度、mask 正则。
    parser.add_argument("--w-grad", type=float, default=10.0,
                        help="StableFusionLoss gradient weight.")
    parser.add_argument("--w-intensity", type=float, default=1.0)
    parser.add_argument("--w-mask", type=float, default=0.1)

    # 测试阶段保存多少张单独结果图和总览图。
    # fused/mask 会进入 samples/，四宫格预览会进入 figures/。
    parser.add_argument("--max-samples", type=int, default=5)
    parser.add_argument("--max-figures", type=int, default=3)
    # 服务器或远程训练时通常不需要弹窗，默认只保存图片。
    parser.add_argument("--show-figures", action="store_true")

    parser.add_argument("--amp", choices=["auto","bf16","fp16","off"], default="off")
    parser.add_argument("--accum-steps", type=int, default=1)
    parser.add_argument("--resume", type=Path, help="Resume checkpoints/last.pt. epochs is total target.")
    parser.add_argument("--paired-init", action="store_true")
    parser.add_argument("--tensorboard", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.accum_steps < 1:
        parser.error("epochs and accum-steps must be positive")
    return args


def build_criterion(args, device):
    """根据 --loss 选择损失函数，并把命令行权重填进去。"""
    # 延迟导入是为了让 python start.py --help 不依赖完整训练环境。
    from src.losses.ImprovedFusionLoss import ImprovedFusionLoss
    from src.losses.stable_fusion_loss import StableFusionLoss

    if args.loss == "stable":
        return StableFusionLoss(
            w_grad=args.w_grad,
            w_intensity=args.w_intensity,
            w_mask=args.w_mask,
        ).to(device)

    return ImprovedFusionLoss(
        w_detail=args.w_detail,
        w_ssim=args.w_ssim,
        w_struct=args.w_struct,
        w_grad=args.w_ms_grad,
        w_tv_edge=args.w_tv_edge,
        w_mask_bin=args.w_mask_bin,
        w_mask_tv=args.w_mask_tv,
        tv_edge_sigma=args.tv_edge_sigma,
        gaussian_ksize=5,
        gaussian_sigma=1.0,
        ssim_ksize=11,
        ssim_sigma=1.5,
    ).to(device)


def main():
    args = parse_args()

    # 训练相关依赖放在 main 内部导入：
    # 看 --help 时不需要加载 torch/timm，也方便在轻量环境中检查参数说明。
    import numpy as np
    import torch
    import torch.optim as optim
    from torch.utils.data import DataLoader

    from src.data.multifocus_dataset import MultiFocusDataset
    from src.engine.evaluator import test_model, visualize_results
    import json
    import hashlib
    from src.engine.trainer import train_model, save_atomic, resolve_amp
    resume = None
    if args.resume:
        resume = torch.load(args.resume, map_location="cpu", weights_only=True)
        if resume.get("version") != 1 or args.resume.name != "last.pt":
            raise ValueError("Expected checkpoints/last.pt")
        resume["config"].setdefault("focus_gate", "sigmoid_value")
        options = {x.split("=")[0].lstrip("-").replace("-","_") for x in sys.argv[1:] if x.startswith("--")}
        for k, v in resume["config"].items():
            if k in ("epochs","skip_test","tensorboard") and k in options:
                continue
            if k in options and getattr(args,k) != v:
                raise ValueError(f"Cannot change {k} during resume")
            setattr(args,k,v)
        if args.epochs <= resume["epoch"]:
            raise ValueError("Set --epochs higher than completed epochs")
    config = {k:v for k,v in vars(args).items() if k!="resume"}
    from src.models.hybrid_fusion_net import HybridFusionNet
    from src.utils.experiment import make_run_dir, module_hparams, write_run_metadata

    # 固定随机种子，方便同一组参数下复现实验。
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # 强制 cuDNN 确定性：关闭 auto-tune，使用确定性卷积算法。
    # 会略微增加显存/降低速度，但对实验复现至关重要。
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # 自动选择训练设备；命令行传 --device 时优先使用手动指定值。
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")

    # 创建本次实验目录：
    # run_meta.json      保存参数记录
    # checkpoints/       保存模型权重
    # samples/           保存 fused/mask 单图
    # figures/           保存输入-输出-mask 总览图
    run_dir = args.resume.parent.parent if resume else make_run_dir(args.output_root, args.experiment_name)
    print(f"Experiment run: {run_dir}")

    # 读取 train/val/test 数据；路径错误时直接提示并退出。
    train_dataset = MultiFocusDataset(args.train_dir, img_size=args.img_size)
    val_dataset = MultiFocusDataset(args.val_dir, img_size=args.img_size)
    test_dataset = [] if args.skip_test else MultiFocusDataset(args.test_dir, img_size=args.img_size)
    manifest = {key: ds.image_pairs for key,ds in [('train', train_dataset), ('val', val_dataset)]}
    files = sorted({p for pairs in manifest.values() for pair in pairs for p in pair})
    manifest["sha256"] = {f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files}
    manifest_text = json.dumps(manifest, indent=2, ensure_ascii=False)
    data_hash = hashlib.sha256(manifest_text.encode()).hexdigest()
    if resume and resume["dataset_hash"] != data_hash:
        raise ValueError("Refusing to resume with different dataset or pair ordering")
    (run_dir/"logs"/"manifest.json").write_text(manifest_text, encoding="utf8")
    if not train_dataset or not val_dataset:
        raise ValueError("Empty train or val split")

    # DataLoader 负责把图片对组成 batch。
    # 测试集 batch 固定为 1，便于逐对保存结果图。
    g = torch.Generator()
    g.manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        worker_init_fn=seed_worker,
        generator=g,
    )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    print(f"Samples - Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    # 初始化融合模型，并记录可训练参数量，后续比较模型版本时很有用。
    model = HybridFusionNet(
        img_size=args.img_size,
        use_semantic_prior=args.use_semantic_prior,
        prior_diff_mode=args.prior_diff_mode,
        prior_semantic_mode=args.prior_semantic_mode,
        prior_lam=args.prior_lam,
        prior_gamma=args.prior_gamma,
        prior_semantic_alpha=args.prior_semantic_alpha,
        prior_semantic_mu=args.prior_semantic_mu,
        prior_beta=args.prior_beta,
        prior_bias_mode=args.prior_bias_mode,
        learnable_prior=args.learnable_prior,
        bottleneck_attn_mode=args.bottleneck_attn_mode,
        feature_attn_mode=args.feature_attn_mode,
        feature_attn_stages=args.feature_attn_stages,
        feature_attn_config=args.feature_attn_config,
        mask_prior_mode=args.mask_prior_mode,
        mask_prior_alpha=args.mask_prior_alpha,
        mask_refine_mode=args.mask_refine_mode,
        mask_refine_alpha=args.mask_refine_alpha,
        boundary_attn_mode=args.boundary_attn_mode,
        boundary_attn_alpha=args.boundary_attn_alpha,
        boundary_attn_beta=args.boundary_attn_beta,
        boundary_attn_stages=args.boundary_attn_stages,
        focus_competition_mode=args.focus_competition_mode,
        focus_gate=args.focus_gate,
        focus_competition_alpha=args.focus_competition_alpha,
        focus_competition_residual=args.focus_competition_residual,
        use_deeplab=args.use_deeplab,
        deeplab_ckpt_path=None if resume else args.deeplab_ckpt_path,
        deeplab_pretrained=not bool(resume),
    )
    if args.paired_init and not resume:
        model.init_paired(args.seed)
    if not resume and args.paired_init:
        hashes = {k: hashlib.sha256(v.numpy().tobytes()).hexdigest() for k,v in model.state_dict().items()}
        (run_dir/"logs"/"init_hashes.json").write_text(json.dumps(hashes, indent=2),encoding="utf8")
        torch.manual_seed(args.seed)
    model.to(device)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Swin-Fusion Model Parameters: {params / 1e6:.2f}M")
    print(f"Bottleneck attention mode: {args.bottleneck_attn_mode}")
    print(f"Feature attention mode: {args.feature_attn_mode} @ {args.feature_attn_stages}")
    if args.feature_attn_config:
        print(f"Feature attention config: {args.feature_attn_config}")
    print(f"Resolved feature attention: {model.feature_attn_stage_modes}")
    print(f"Mask prior mode: {args.mask_prior_mode} alpha={args.mask_prior_alpha}")
    print(f"Mask refine mode: {args.mask_refine_mode} alpha={args.mask_refine_alpha}")
    print(f"Boundary attn mode: {args.boundary_attn_mode} alpha={args.boundary_attn_alpha} beta={args.boundary_attn_beta} stages={args.boundary_attn_stages}")
    if args.bottleneck_attn_mode == "focus_competition":
        print(f"Focus competition mode: {args.focus_competition_mode} alpha={args.focus_competition_alpha} residual={args.focus_competition_residual}")

    # 构建损失函数和优化器。
    criterion = build_criterion(args, device)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    checkpoint_path = Path(run_dir) / "checkpoints" / "swin_fusion_final.pth"

    # 在训练开始前先写入本次实验的完整配置。
    # 这样即使训练中断，也能知道这次 run 用了哪些参数。
    write_run_metadata(
        run_dir,
        {
            "experiment_name": args.experiment_name,
            "args": config,
            "manifest_sha256": data_hash,
            "environment": {"python": sys.version, "torch": str(torch.__version__), "cuda": torch.version.cuda,
                            "gpu": torch.cuda.get_device_name(device) if device.type=="cuda" else None},
            "source_sha256": {str(f):hashlib.sha256(f.read_bytes()).hexdigest()
                              for f in sorted(Path(__file__).parent.rglob("*.py"))},
            "seed": args.seed,
            "device": str(device),
            "datasets": {
                "train": args.train_dir,
                "val": args.val_dir,
                "test": args.test_dir,
            },
            "training": {
                "img_size": args.img_size,
                "batch_size": args.batch_size,
                "epochs": args.epochs,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "num_workers": args.num_workers,
                "amp": resolve_amp(args.amp, device), "accum_steps": args.accum_steps,
                "paired_init": args.paired_init,
            },
            "model": {
                "name": model.__class__.__name__,
                "trainable_params": params,
                "total_params": sum(p.numel() for p in model.parameters()),
                "bottleneck_attn_mode": args.bottleneck_attn_mode,
                "feature_attn_mode": args.feature_attn_mode,
                "feature_attn_stages": args.feature_attn_stages,
                "feature_attn_config": args.feature_attn_config,
                "feature_attn_stage_modes": model.feature_attn_stage_modes,
                "mask_prior_mode": args.mask_prior_mode,
                "mask_prior_alpha": args.mask_prior_alpha,
                "mask_refine_mode": args.mask_refine_mode,
                "mask_refine_alpha": args.mask_refine_alpha,
                "boundary_attn_mode": args.boundary_attn_mode,
                "boundary_attn_alpha": args.boundary_attn_alpha,
                "boundary_attn_beta": args.boundary_attn_beta,
                "boundary_attn_stages": args.boundary_attn_stages,
                "focus_competition_mode": args.focus_competition_mode,
                "focus_gate": args.focus_gate,
                "focus_competition_alpha": args.focus_competition_alpha,
                "focus_competition_residual": args.focus_competition_residual,
            },
            "semantic_prior": {
                "use_semantic_prior": args.use_semantic_prior,
                "prior_diff_mode": args.prior_diff_mode,
                "prior_semantic_mode": args.prior_semantic_mode,
                "prior_lam": args.prior_lam,
                "prior_gamma": args.prior_gamma,
                "prior_semantic_alpha": args.prior_semantic_alpha,
                "prior_semantic_mu": args.prior_semantic_mu,
                "prior_beta": args.prior_beta,
                "prior_bias_mode": args.prior_bias_mode,
                "learnable_prior": args.learnable_prior,
                "use_deeplab": args.use_deeplab,
            },
            "loss": {
                "name": criterion.__class__.__name__,
                "hparams": module_hparams(criterion),
                "w_detail": args.w_detail,
                "w_ssim": args.w_ssim,
                "w_struct": args.w_struct,
                "w_ms_grad": args.w_ms_grad,
                "w_mask_bin": args.w_mask_bin,
                "w_tv_edge": args.w_tv_edge,
                "w_mask_tv": args.w_mask_tv,
                "tv_edge_sigma": args.tv_edge_sigma,
            },
            "outputs": {
                "checkpoint": str(checkpoint_path),
                "samples_dir": str(Path(run_dir) / "samples"),
                "figures_dir": str(Path(run_dir) / "figures"),
                "mask_stats": str(Path(run_dir) / "samples" / "mask_stats.csv"),
            },
        },
    )

    # 训练阶段：train_model 内部负责每个 epoch 的训练与验证 loss 打印。
    print("Starting training with Swin Transformer...")
    trained_model = train_model(
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        device,
        num_epochs=args.epochs, run_dir=run_dir, config=config,
        resume=resume, dataset_hash=data_hash,
    )

    # 模型权重保存在本次 run 的 checkpoints/，避免多个实验互相覆盖。
    save_atomic(trained_model.state_dict(), checkpoint_path)
    if args.skip_test:
        return
    print(f"Model saved: {checkpoint_path}")

    # 测试阶段：保存单独 fused/mask 图，以及更方便人工观察的四宫格总览图。
    print("Testing model...")
    results = test_model(
        trained_model,
        test_loader,
        device,
        output_dir=Path(run_dir) / "samples",
        max_save=args.max_samples,
    )
    visualize_results(
        results,
        output_dir=Path(run_dir) / "figures",
        max_items=args.max_figures,
        show=args.show_figures,
    )
    print(f"Results saved under: {run_dir}")


if __name__ == "__main__":
    main()
