import argparse
import json
import os
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from src.models.hybrid_fusion_net import HybridFusionNet


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class PredictConfig:
    img_size: int = 512
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    amp: bool = False
    return_mask: bool = True
    clamp_output: bool = True
    strict_load: bool = True
    in_channels: int = 3

    use_semantic_prior: bool = True
    prior_diff_mode: str = "lap"
    prior_semantic_mode: str = "edge"
    prior_lam: float = 2.0
    prior_gamma: float = 1.5
    prior_semantic_alpha: float = 0.7
    prior_semantic_mu: float = 0.5
    prior_beta: float = 1.0
    prior_bias_mode: str = "sum_log"
    learnable_prior: bool = False
    use_deeplab: bool = True
    deeplab_ckpt_path: Optional[str] = None
    deeplab_pretrained: bool = False

    bottleneck_attn_mode: str = "pseudo"
    feature_attn_mode: str = "baseline"
    feature_attn_stages: str = "all"
    feature_attn_config: Optional[str] = None
    mask_prior_mode: str = "none"
    mask_prior_alpha: float = 1.0
    mask_refine_mode: str = "none"
    mask_refine_alpha: float = 1.0
    boundary_attn_mode: str = "none"
    boundary_attn_alpha: float = 1.0
    boundary_attn_beta: float = 0.5
    boundary_attn_stages: str = "dec1,dec2,dec3"
    focus_competition_mode: str = "learned"
    focus_gate: str = "sigmoid_value"
    focus_competition_alpha: float = 1.0
    focus_competition_residual: str = "pure"


def _to_3ch_pil(img: Image.Image) -> Image.Image:
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img

#将张量转换成图片
def _save_tensor_image(t: torch.Tensor, path: str):
    if t.dim() == 4:
        t = t[0]
    t = torch.nan_to_num(t.detach().cpu(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1)
    os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
    transforms.ToPILImage()(t).save(path)


def _is_image_path(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTS


def _pick_ab_pair(folder: Path) -> Optional[Tuple[Path, Path]]:
    images = sorted([p for p in folder.iterdir() if _is_image_path(p)])
    if not images:
        return None

    def exact(names):
        wanted = {n.lower() for n in names}
        return [p for p in images if p.stem.lower() in wanted]

    a_candidates = exact(("a", "sourcea", "source_a", "img1", "image1", "input1","A"))
    b_candidates = exact(("b", "sourceb", "source_b", "img2", "image2", "input2","B"))

    if not a_candidates:
        a_candidates = [p for p in images if p.stem.lower().endswith("_a") or p.stem.lower().endswith("-a")]
    if not b_candidates:
        b_candidates = [p for p in images if p.stem.lower().endswith("_b") or p.stem.lower().endswith("-b")]

    if not a_candidates:
        a_candidates = [p for p in images if "sourcea" in p.name.lower() or "near" in p.name.lower()]
    if not b_candidates:
        b_candidates = [p for p in images if "sourceb" in p.name.lower() or "far" in p.name.lower()]

    if a_candidates and b_candidates:
        return a_candidates[0], b_candidates[0]
    return None


def find_image_pairs(root_dir: str) -> List[Tuple[Path, Path, Path]]:
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"input directory not found: {root_dir}")

    pairs: List[Tuple[Path, Path, Path]] = []
    for folder, _, _ in os.walk(root):
        folder_path = Path(folder)
        pair = _pick_ab_pair(folder_path)
        if pair is None:
            continue
        img1, img2 = pair
        rel = folder_path.relative_to(root)
        pairs.append((img1, img2, rel))
    return pairs


def _load_json(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"run_meta.json not found: {path}")
    return json.loads(p.read_text(encoding="utf-8"))


def _infer_run_meta_path(weight_path: str) -> Optional[Path]:
    """
    If weights are stored under <run_dir>/checkpoints/*.pth, infer
    <run_dir>/run_meta.json.
    """
    p = Path(weight_path)
    candidates = [
        p.parent.parent / "run_meta.json",
        p.parent / "run_meta.json",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def _cfg_from_run_meta(meta: Dict[str, Any], base: Optional[PredictConfig] = None) -> PredictConfig:
    cfg = base or PredictConfig()
    if not meta:
        return cfg

    training = meta.get("training", {})
    model = meta.get("model", {})
    prior = meta.get("semantic_prior", {})

    cfg.img_size = int(training.get("img_size", cfg.img_size))

    cfg.use_semantic_prior = bool(prior.get("use_semantic_prior", cfg.use_semantic_prior))
    cfg.prior_diff_mode = prior.get("prior_diff_mode", cfg.prior_diff_mode)
    cfg.prior_semantic_mode = prior.get("prior_semantic_mode", cfg.prior_semantic_mode)
    cfg.prior_lam = float(prior.get("prior_lam", cfg.prior_lam))
    cfg.prior_gamma = float(prior.get("prior_gamma", cfg.prior_gamma))
    cfg.prior_semantic_alpha = float(prior.get("prior_semantic_alpha", cfg.prior_semantic_alpha))
    cfg.prior_semantic_mu = float(prior.get("prior_semantic_mu", cfg.prior_semantic_mu))
    cfg.prior_beta = float(prior.get("prior_beta", cfg.prior_beta))
    cfg.prior_bias_mode = prior.get("prior_bias_mode", cfg.prior_bias_mode)
    cfg.learnable_prior = bool(prior.get("learnable_prior", cfg.learnable_prior))
    cfg.use_deeplab = bool(prior.get("use_deeplab", cfg.use_deeplab))
    cfg.deeplab_ckpt_path = prior.get("deeplab_ckpt_path", cfg.deeplab_ckpt_path)

    cfg.bottleneck_attn_mode = model.get("bottleneck_attn_mode", cfg.bottleneck_attn_mode)
    cfg.feature_attn_mode = model.get("feature_attn_mode", cfg.feature_attn_mode)
    cfg.feature_attn_stages = model.get("feature_attn_stages", cfg.feature_attn_stages)
    cfg.feature_attn_config = model.get("feature_attn_config", cfg.feature_attn_config)
    cfg.mask_prior_mode = model.get("mask_prior_mode", cfg.mask_prior_mode)
    cfg.mask_prior_alpha = float(model.get("mask_prior_alpha", cfg.mask_prior_alpha))
    cfg.mask_refine_mode = model.get("mask_refine_mode", cfg.mask_refine_mode)
    cfg.mask_refine_alpha = float(model.get("mask_refine_alpha", cfg.mask_refine_alpha))
    cfg.boundary_attn_mode = model.get("boundary_attn_mode", cfg.boundary_attn_mode)
    cfg.boundary_attn_alpha = float(model.get("boundary_attn_alpha", cfg.boundary_attn_alpha))
    cfg.boundary_attn_beta = float(model.get("boundary_attn_beta", cfg.boundary_attn_beta))
    cfg.boundary_attn_stages = model.get("boundary_attn_stages", cfg.boundary_attn_stages)
    cfg.focus_competition_mode = model.get("focus_competition_mode", cfg.focus_competition_mode)
    cfg.focus_gate = model.get("focus_gate", cfg.focus_gate)
    cfg.focus_competition_alpha = float(model.get("focus_competition_alpha", cfg.focus_competition_alpha))
    cfg.focus_competition_residual = model.get("focus_competition_residual", cfg.focus_competition_residual)
    return cfg


class SwinFusionPredictor:
    def __init__(
        self,
        weight_path: str,
        cfg: Optional[PredictConfig] = None,
        run_meta_path: Optional[str] = None,
        auto_meta: bool = True,
    ):
        self.cfg = cfg or PredictConfig()
        self.weight_path = weight_path

        meta_path = Path(run_meta_path) if run_meta_path else None
        if auto_meta and meta_path is None:
            meta_path = _infer_run_meta_path(weight_path)
        if meta_path is not None:
            self.cfg = _cfg_from_run_meta(_load_json(str(meta_path)), self.cfg)
            print(f"[Info] Loaded model config from: {meta_path}")
        else:
            print("[Warn] No run_meta.json found. Using predictor CLI/default model config.")

        self.device = torch.device(self.cfg.device)
        self.model = self._build_model().to(self.device)
        self.model.eval()
        self._load_weights(weight_path)

        self.tf = transforms.Compose([
            transforms.Resize((self.cfg.img_size, self.cfg.img_size)),
            transforms.ToTensor(),
        ])

    def _build_model(self) -> HybridFusionNet:
        return HybridFusionNet(
            img_size=self.cfg.img_size,
            use_semantic_prior=self.cfg.use_semantic_prior,
            prior_diff_mode=self.cfg.prior_diff_mode,
            prior_semantic_mode=self.cfg.prior_semantic_mode,
            prior_lam=self.cfg.prior_lam,
            prior_gamma=self.cfg.prior_gamma,
            prior_semantic_alpha=self.cfg.prior_semantic_alpha,
            prior_semantic_mu=self.cfg.prior_semantic_mu,
            prior_beta=self.cfg.prior_beta,
            prior_bias_mode=self.cfg.prior_bias_mode,
            learnable_prior=self.cfg.learnable_prior,
            bottleneck_attn_mode=self.cfg.bottleneck_attn_mode,
            feature_attn_mode=self.cfg.feature_attn_mode,
            feature_attn_stages=self.cfg.feature_attn_stages,
            feature_attn_config=self.cfg.feature_attn_config,
            mask_prior_mode=self.cfg.mask_prior_mode,
            mask_prior_alpha=self.cfg.mask_prior_alpha,
            mask_refine_mode=self.cfg.mask_refine_mode,
            mask_refine_alpha=self.cfg.mask_refine_alpha,
            boundary_attn_mode=self.cfg.boundary_attn_mode,
            boundary_attn_alpha=self.cfg.boundary_attn_alpha,
            boundary_attn_beta=self.cfg.boundary_attn_beta,
            boundary_attn_stages=self.cfg.boundary_attn_stages,
            focus_competition_mode=self.cfg.focus_competition_mode,
            focus_gate=self.cfg.focus_gate,
            focus_competition_alpha=self.cfg.focus_competition_alpha,
            focus_competition_residual=self.cfg.focus_competition_residual,
            use_deeplab=self.cfg.use_deeplab,
            deeplab_ckpt_path=self.cfg.deeplab_ckpt_path,
            deeplab_pretrained=self.cfg.deeplab_pretrained,
        )

    def _load_weights(self, weight_path: str):
        if not Path(weight_path).exists():
            raise FileNotFoundError(f"weights not found: {weight_path}")
        try:
            ckpt = torch.load(weight_path, map_location="cpu", weights_only=True)
        except TypeError:
            ckpt = torch.load(weight_path, map_location="cpu")
        if isinstance(ckpt, dict):
            if "state_dict" in ckpt:
                ckpt = ckpt["state_dict"]
            elif "model_state_dict" in ckpt:
                ckpt = ckpt["model_state_dict"]

        missing, unexpected = self.model.load_state_dict(ckpt, strict=self.cfg.strict_load)
        if missing or unexpected:
            print(f"[Warn] Missing keys: {missing}")
            print(f"[Warn] Unexpected keys: {unexpected}")
        print(f"[Info] Loaded weights from: {weight_path}")


    @torch.no_grad()    #表示不计算梯度，节省显存和计算量。 
    def predict_tensor(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        img1 = img1.to(self.device)
        img2 = img2.to(self.device)

        if img1.shape[-2:] != (self.cfg.img_size, self.cfg.img_size):
            img1 = F.interpolate(img1, size=(self.cfg.img_size, self.cfg.img_size),
                                 mode="bilinear", align_corners=False)
        if img2.shape[-2:] != (self.cfg.img_size, self.cfg.img_size):
            img2 = F.interpolate(img2, size=(self.cfg.img_size, self.cfg.img_size),
                                 mode="bilinear", align_corners=False)

        use_amp = self.cfg.amp and (self.device.type == "cuda")
        autocast_ctx = torch.amp.autocast(device_type=self.device.type, enabled=True) if use_amp else nullcontext()
        with autocast_ctx:
            out = self.model(img1, img2)

        if isinstance(out, (tuple, list)):
            if len(out) == 3:
                fused, mask, mask_logits = out
            elif len(out) == 2:
                fused, mask = out
                mask_logits = None
            else:
                fused = out[0]
                mask, mask_logits = None, None
        else:
            fused, mask, mask_logits = out, None, None

        if not torch.isfinite(fused).all():
            bad = torch.numel(fused) - int(torch.isfinite(fused).sum().item())
            print(f"[Warn] fused contains {bad} non-finite values before saving.")
        else:
            print(
                "[Info] fused range before clamp: "
                f"min={float(fused.min()):.6f}, max={float(fused.max()):.6f}, "
                f"mean={float(fused.mean()):.6f}"
            )

        if self.cfg.clamp_output:
            fused = torch.nan_to_num(fused.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1)
        if not self.cfg.return_mask:
            mask, mask_logits = None, None
        elif mask is not None:
            if not torch.isfinite(mask).all():
                bad = torch.numel(mask) - int(torch.isfinite(mask).sum().item())
                print(f"[Warn] mask contains {bad} non-finite values before saving.")
            else:
                print(
                    "[Info] mask range before clamp: "
                    f"min={float(mask.min()):.6f}, max={float(mask.max()):.6f}, "
                    f"mean={float(mask.mean()):.6f}"
                )
            mask = torch.nan_to_num(mask.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1)
        return fused, mask, mask_logits

    @torch.no_grad()
    def predict_pil(
        self,
        img1_pil: Image.Image,
        img2_pil: Image.Image,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        t1 = self.tf(_to_3ch_pil(img1_pil)).unsqueeze(0)
        t2 = self.tf(_to_3ch_pil(img2_pil)).unsqueeze(0)
        return self.predict_tensor(t1, t2)

    def predict_files(
        self,
        img1_path: str,
        img2_path: str,
        save_fused_path: Optional[str] = None,
        save_mask_path: Optional[str] = None,
    ):
        img1 = Image.open(img1_path)
        img2 = Image.open(img2_path)
        fused, mask, _ = self.predict_pil(img1, img2)

        if save_fused_path:
            _save_tensor_image(fused, save_fused_path)
        if save_mask_path and mask is not None:
            m = torch.nan_to_num(mask.detach().cpu(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1)
            if m.dim() == 4:
                m = m[0]
            os.makedirs(os.path.dirname(save_mask_path), exist_ok=True) if os.path.dirname(save_mask_path) else None
            transforms.ToPILImage()(m).save(save_mask_path)
        return fused, mask

    def predict_directory(
        self,
        input_dir: str,
        output_dir: str,
        fused_name: str = "fused.png",
        mask_name: str = "mask.png",
    ) -> int:
        pairs = find_image_pairs(input_dir)
        if not pairs:
            raise RuntimeError(f"No A/B image pairs found under: {input_dir}")

        output_root = Path(output_dir)
        output_root.mkdir(parents=True, exist_ok=True)

        for idx, (img1_path, img2_path, rel_dir) in enumerate(pairs, start=1):
            if str(rel_dir) == ".":
                save_dir = output_root / img1_path.parent.name
            else:
                save_dir = output_root / rel_dir
            save_dir.mkdir(parents=True, exist_ok=True)

            fused_path = save_dir / fused_name
            mask_path = save_dir / mask_name
            self.predict_files(
                str(img1_path),
                str(img2_path),
                save_fused_path=str(fused_path),
                save_mask_path=str(mask_path),
            )
            print(f"[{idx}/{len(pairs)}] {img1_path} + {img2_path} -> {save_dir}")

        return len(pairs)

    def export_onnx(
        self,
        onnx_path: str,
        opset: int = 17,
        dynamic: bool = True,
    ):
        self.model.eval()

        dummy = torch.randn(
            1,
            self.cfg.in_channels,
            self.cfg.img_size,
            self.cfg.img_size,
            device=self.device,
        )
        input_names = ["img1", "img2"]
        output_names = ["fused", "mask", "mask_logits"]

        dynamic_axes = None
        if dynamic:
            dynamic_axes = {
                "img1": {0: "batch", 2: "height", 3: "width"},
                "img2": {0: "batch", 2: "height", 3: "width"},
                "fused": {0: "batch", 2: "height", 3: "width"},
                "mask": {0: "batch", 2: "height", 3: "width"},
                "mask_logits": {0: "batch", 2: "height", 3: "width"},
            }

        torch.onnx.export(
            self.model,
            (dummy, dummy),
            onnx_path,
            opset_version=opset,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            do_constant_folding=True,
        )
        print(f"[OK] ONNX exported to: {onnx_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Run Swin fusion inference on one pair or a recursive pair directory.")
    parser.add_argument("--weights", type=str, default="swin_fusion_final.pth")
    parser.add_argument("--run-meta", type=str, default=None,
                        help="Optional run_meta.json. If omitted, predictor tries to infer it from weights path.")
    parser.add_argument("--no-auto-meta", action="store_true",
                        help="Disable automatic run_meta.json lookup.")
    parser.add_argument("--img1", type=str, default="input/A.jpg")
    parser.add_argument("--img2", type=str, default="input/B.jpg")
    parser.add_argument("--input-dir", type=str, default=r"E:\Multi-Fusion_EvaluateMetric\dataset\松茎-15\input",
                        help="Recursive directory mode. Finds A/B image pairs in all subfolders.")
    parser.add_argument("--batch-output-dir", type=str, default=r"E:\Multi-Fusion_EvaluateMetric\dataset\松茎-15\output\ours",
                        help="Output root for recursive directory mode.")
    parser.add_argument("--fused-name", type=str, default="fused.png",
                        help="Fused filename used in recursive directory mode.")
    parser.add_argument("--mask-name", type=str, default="mask.png",
                        help="Mask filename used in recursive directory mode.")
    parser.add_argument("--out-fused", "--out_fused", dest="out_fused", type=str, default="out/fused2.png")
    parser.add_argument("--out-mask", "--out_mask", dest="out_mask", type=str, default="out/mask2.png")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--img-size", type=int, default=None)
    amp_group = parser.add_mutually_exclusive_group()
    amp_group.add_argument("--amp", dest="amp", action="store_true",
                           help="Enable CUDA autocast. Off by default for numerical stability.")
    amp_group.add_argument("--no-amp", dest="amp", action="store_false")
    parser.set_defaults(amp=None)
    parser.add_argument("--non-strict-load", action="store_true",
                        help="Allow missing/unexpected checkpoint keys. Use only for debugging.")

    parser.add_argument("--bottleneck-attn-mode", choices=("pseudo", "true_cross", "focus_competition"), default=None)
    parser.add_argument("--feature-attn-config", type=str, default=None)
    parser.add_argument("--boundary-attn-mode", choices=("none", "spatial_only", "channel_only", "full"), default=None)
    parser.add_argument("--focus-competition-mode", choices=("energy", "learned", "hybrid"), default=None)
    parser.add_argument("--focus-gate", choices=("sigmoid_value", "softmax_value", "sigmoid_residual",
                                                 "softmax_residual", "fixed_residual"))
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = PredictConfig()
    if args.device is not None:
        cfg.device = args.device
    if args.img_size is not None:
        cfg.img_size = args.img_size
    if args.amp is not None:
        cfg.amp = args.amp
    if args.non_strict_load:
        cfg.strict_load = False
    if args.bottleneck_attn_mode is not None:
        cfg.bottleneck_attn_mode = args.bottleneck_attn_mode
    if args.feature_attn_config is not None:
        cfg.feature_attn_config = args.feature_attn_config
    if args.boundary_attn_mode is not None:
        cfg.boundary_attn_mode = args.boundary_attn_mode
    if args.focus_competition_mode is not None:
        cfg.focus_competition_mode = args.focus_competition_mode
    if args.focus_gate is not None:
        cfg.focus_gate = args.focus_gate

    predictor = SwinFusionPredictor(
        args.weights,
        cfg,
        run_meta_path=args.run_meta,
        auto_meta=not args.no_auto_meta,
    )
    if args.input_dir:
        count = predictor.predict_directory(
            args.input_dir,
            args.batch_output_dir,
            fused_name=args.fused_name,
            mask_name=args.mask_name,
        )
        print(f"Done. Processed {count} pairs. Outputs: {args.batch_output_dir}")
    else:
        predictor.predict_files(args.img1, args.img2, args.out_fused, args.out_mask)
        print(f"Done. Fused: {args.out_fused}; Mask: {args.out_mask}")


if __name__ == "__main__":
    main()
