import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from timm.layers import trunc_normal_
except ImportError:
    from timm.models.layers import trunc_normal_

from .swin2d_parts import (
    PatchEmbed2D,
    SwinTransformerBlock2D
)

# ----------------------------
# Semantic Prior M (DeepLabv3 + focus difference)
# ----------------------------
class SemanticPriorM(nn.Module):
    """
    Build 1-channel semantic-guided focus-difference prior M in [0,1]:
      D = |LoG/Laplacian(gray(img1)) - LoG/Laplacian(gray(img2))|
      S_conf = top1 softmax prob from DeepLabv3
      S_edge = |∇S_conf| (Sobel)
      M = Normalize( D * (1 + lam*S_edge) ) ^ gamma

    Inputs img1,img2 are [0,1] float tensors: (B,3,H,W)

    Current configurable modes:
      diff_mode = lap | grad | sobel | local_contrast | multiscale_focus
      semantic_mode = edge | gate | weighted_sum | adaptive

    Combination formulas:
      edge:         M = Normalize(D * (1 + lam * S_edge)) ^ gamma
      gate:         M = Normalize(D * S_conf) ^ gamma
      weighted_sum: M = Normalize(alpha * D + (1 - alpha) * S_edge) ^ gamma
      adaptive:     M = Normalize(D * (1 + lam * S_edge) + mu * D * S_conf) ^ gamma
    """
    def __init__(self, diff_mode="lap", semantic_mode="edge", lam=2.0, gamma=1.5,
                 semantic_alpha=0.7, semantic_mu=0.5, use_deeplab=True,
                 deeplab_ckpt_path=None, deeplab_pretrained=True):
        super().__init__()
        self.diff_mode = diff_mode
        self.semantic_mode = semantic_mode
        self.lam = float(lam)
        self.gamma = float(gamma)
        self.semantic_alpha = float(semantic_alpha)
        self.semantic_mu = float(semantic_mu)
        self.use_deeplab = bool(use_deeplab)
        self.deeplab_ckpt_path = deeplab_ckpt_path
        self.deeplab_pretrained = bool(deeplab_pretrained)

        if self.use_deeplab:
            try:
                from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights
            except Exception as e:
                raise ImportError("torchvision segmentation is required for DeepLabv3 prior.") from e

            # Load model with custom weights if provided, otherwise use official pretrained
            if self.deeplab_ckpt_path is not None:
                # Load custom fine-tuned weights
                self.seg = deeplabv3_resnet50(weights=None, weights_backbone=None, aux_loss=True)
                checkpoint = torch.load(self.deeplab_ckpt_path, map_location='cpu', weights_only=True)
                if 'model_state_dict' in checkpoint:
                    # If it's a checkpoint saved by our training script
                    self.seg.load_state_dict(checkpoint['model_state_dict'])
                else:
                    # If it's just the state_dict
                    self.seg.load_state_dict(checkpoint)
                print(f"Loaded custom DeepLabv3 weights from: {self.deeplab_ckpt_path}")
            elif self.deeplab_pretrained:
                # Use official pretrained weights
                weights = DeepLabV3_ResNet50_Weights.DEFAULT
                self.seg = deeplabv3_resnet50(weights=weights)
                print("Using official DeepLabv3 pretrained weights")
            else:
                self.seg = deeplabv3_resnet50(weights=None, weights_backbone=None, aux_loss=True)

            self.seg = self.seg.eval()
            for p in self.seg.parameters():
                p.requires_grad_(False)

            # DeepLabv3 normalization
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            self.register_buffer("dl_mean", mean, persistent=False)
            self.register_buffer("dl_std", std, persistent=False)
        else:
            self.seg = None
            self.register_buffer("dl_mean", torch.zeros(1,3,1,1), persistent=False)
            self.register_buffer("dl_std", torch.ones(1,3,1,1), persistent=False)

    @staticmethod
    def _to_gray(x):
        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        return 0.2989 * r + 0.5870 * g + 0.1140 * b

    @staticmethod
    def _normalize01(m):
        m = m - m.amin(dim=(-2, -1), keepdim=True)
        m = m / (m.amax(dim=(-2, -1), keepdim=True) + 1e-8)
        return m

    @staticmethod
    def _laplacian_mag(gray):
        k = torch.tensor([[0, 1, 0],
                          [1, -4, 1],
                          [0, 1, 0]], dtype=gray.dtype, device=gray.device).view(1, 1, 3, 3)
        y = F.conv2d(gray, k, padding=1)
        return y.abs()

    @staticmethod
    def _grad_mag(x):
        kx = torch.tensor([[-1, 0, 1],
                           [-2, 0, 2],
                           [-1, 0, 1]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
        ky = torch.tensor([[-1, -2, -1],
                           [0, 0, 0],
                           [1, 2, 1]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
        gx = F.conv2d(x, kx, padding=1)
        gy = F.conv2d(x, ky, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    @staticmethod
    def _local_contrast(gray, kernel_size=7):
        pad = kernel_size // 2
        mean = F.avg_pool2d(gray, kernel_size=kernel_size, stride=1, padding=pad)
        mean_sq = F.avg_pool2d(gray * gray, kernel_size=kernel_size, stride=1, padding=pad)
        var = (mean_sq - mean * mean).clamp_min(0.0)
        return torch.sqrt(var + 1e-6)

    @classmethod
    def _multiscale_focus_measure(cls, gray):
        responses = []
        for kernel_size in (3, 5, 9):
            local = cls._local_contrast(gray, kernel_size=kernel_size)
            smoothed = F.avg_pool2d(gray, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
            grad = cls._grad_mag(smoothed)
            responses.append(local + grad)
        return torch.stack(responses, dim=0).mean(dim=0)

    def _focus_difference(self, g1, g2):
        if self.diff_mode == "lap":
            D = (self._laplacian_mag(g1) - self._laplacian_mag(g2)).abs()
        elif self.diff_mode in ("grad", "sobel"):
            D = (self._grad_mag(g1) - self._grad_mag(g2)).abs()
        elif self.diff_mode == "local_contrast":
            D = (self._local_contrast(g1) - self._local_contrast(g2)).abs()
        elif self.diff_mode == "multiscale_focus":
            D = (self._multiscale_focus_measure(g1) - self._multiscale_focus_measure(g2)).abs()
        else:
            raise ValueError(
                "diff_mode must be one of: 'lap', 'grad', 'sobel', "
                "'local_contrast', 'multiscale_focus'"
            )
        return self._normalize01(D)

    @torch.no_grad()
    def _semantic_conf(self, img):
        """
        img: (B,3,H,W) in [0,1]
        return S_conf: (B,1,H,W) in [0,1]
        """
        if self.seg is None:
            # no semantic model: return ones (neutral)
            return torch.ones((img.shape[0], 1, img.shape[2], img.shape[3]), device=img.device, dtype=img.dtype)

        self.seg.eval()

        x = (img - self.dl_mean.to(img.device, img.dtype)) / self.dl_std.to(img.device, img.dtype)
        logits = self.seg(x)["out"]  # (B,C,h,w)
        prob = logits.softmax(dim=1)
        prob = F.interpolate(prob, size=img.shape[-2:], mode="bilinear", align_corners=False)
        conf, _ = prob.max(dim=1, keepdim=True)  # (B,1,H,W)
        return conf

    @torch.no_grad()
    def forward(self, img1, img2):
        """
        img1,img2: (B,3,H,W) in [0,1]
        return M: (B,1,H,W) in [0,1]
        """
        g1 = self._to_gray(img1)
        g2 = self._to_gray(img2)
    
        D = self._focus_difference(g1, g2)

        # Default baseline: use the averaged image pair for DeepLabv3 confidence
        # to reduce single-source semantic bias.
        S_conf = self._semantic_conf((img1+img2)/2)
       
        # Supported semantic_mode values:
        # edge, gate, weighted_sum, adaptive.
        S_edge = self._grad_mag(S_conf)
        S_edge = self._normalize01(S_edge)

        if self.semantic_mode == "edge":
            M = D * (1.0 + self.lam * S_edge)
        elif self.semantic_mode == "gate":
            M = D * S_conf
        elif self.semantic_mode == "weighted_sum":
            alpha = max(0.0, min(1.0, self.semantic_alpha))
            M = alpha * D + (1.0 - alpha) * S_edge
        elif self.semantic_mode == "adaptive":
            M = D * (1.0 + self.lam * S_edge) + self.semantic_mu * D * S_conf
        else:
            raise ValueError(
                "semantic_mode must be one of: 'edge', 'gate', "
                "'weighted_sum', 'adaptive'"
            )

        M = self._normalize01(M)
        if self.gamma != 1.0:
            M = M.clamp(0, 1).pow(self.gamma)
        return M


# ----------------------------
# Original blocks
# ----------------------------
class DenseConvBlock(nn.Module):
    def __init__(self, in_ch, growth=32, layers=3):
        super().__init__()
        self.layers = nn.ModuleList()
        ch = in_ch
        for _ in range(layers):
            self.layers.append(nn.Sequential(
                nn.Conv2d(ch, growth, 3, padding=1, bias=False),
                nn.BatchNorm2d(growth),
                nn.ReLU(inplace=True),
            ))
            ch += growth
        self.fuse = nn.Sequential(
            nn.Conv2d(ch, in_ch, 1, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        feats = [x]
        for layer in self.layers:
            y = layer(torch.cat(feats, dim=1))
            feats.append(y)
        out = self.fuse(torch.cat(feats, dim=1))
        return out


class SpatialEnhanceModule(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(ch, ch // 4, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch // 4, 1, 1, bias=True),
        )

    def forward(self, x):
        w = torch.sigmoid(self.proj(x))
        return x * w + x


class ECAChannelAttention(nn.Module):
    """Lightweight ECA-style channel attention with residual scaling."""
    def __init__(self, ch, kernel_size=3):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size,
                              padding=kernel_size // 2, bias=False)

    def forward(self, x):
        w = self.pool(x).squeeze(-1).transpose(1, 2)  # (B,1,C)
        w = torch.sigmoid(self.conv(w)).transpose(1, 2).unsqueeze(-1)
        return x * w + x


class SpatialAttentionModule(nn.Module):
    """CBAM-style spatial attention from channel average and max responses."""
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size,
                              padding=padding, bias=False)

    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)
        maxv, _ = x.max(dim=1, keepdim=True)
        w = torch.sigmoid(self.conv(torch.cat([avg, maxv], dim=1)))
        return x * w + x


class MultiScaleSpatialAttention(nn.Module):
    """Spatial attention with several receptive fields for local/global cues."""
    def __init__(self, kernel_sizes=(3, 5, 7)):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv2d(2, 1, kernel_size=k, padding=k // 2, bias=False)
            for k in kernel_sizes
        ])

    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)
        maxv, _ = x.max(dim=1, keepdim=True)
        stat = torch.cat([avg, maxv], dim=1)
        logits = torch.stack([conv(stat) for conv in self.convs], dim=0).mean(dim=0)
        w = torch.sigmoid(logits)
        return x * w + x


class StageAttentionEnhance(nn.Module):
    """
    Preserve the existing SpatialEnhanceModule baseline, then optionally add
    one controlled attention upgrade for ablation.
    """
    def __init__(self, ch, mode="baseline"):
        super().__init__()
        valid = ("baseline", "eca", "spatial", "eca_spatial", "multiscale", "eca_multiscale")
        if mode not in valid:
            raise ValueError(
                "feature_attn_mode must be one of: "
                "'baseline', 'eca', 'spatial', 'eca_spatial', 'multiscale', 'eca_multiscale'"
            )
        self.base = SpatialEnhanceModule(ch)
        extras = []
        if mode in ("eca", "eca_spatial", "eca_multiscale"):
            extras.append(ECAChannelAttention(ch))
        if mode in ("spatial", "eca_spatial"):
            extras.append(SpatialAttentionModule())
        if mode in ("multiscale", "eca_multiscale"):
            extras.append(MultiScaleSpatialAttention())
        self.extra = nn.Sequential(*extras) if extras else nn.Identity()

    def forward(self, x):
        return self.extra(self.base(x))


class MaskRefineBlock(nn.Module):
    """Lightweight residual refinement before mask_head."""
    def __init__(self, ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.block(x))


class EdgeGuidedMaskRefine(nn.Module):
    """Refine mask features with low-level focus-boundary cues from img1/img2."""
    def __init__(self, ch):
        super().__init__()
        self.edge_proj = nn.Sequential(
            nn.Conv2d(1, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True),
        )
        self.refine = MaskRefineBlock(ch)

    def forward(self, x, edge, alpha=1.0):
        x = x + float(alpha) * self.edge_proj(edge)
        return self.refine(x)


class BoundaryGuidedAttention(nn.Module):
    """
    Boundary-Guided Decoder Attention (BGDA).

    Enhances decoder features at focus/defocus boundary regions using
    a gradient-difference boundary prior B = |∇img1 - ∇img2|.

    Supports ablation modes:
      - spatial_only : boundary-gated spatial modulation + boundary enhance conv
      - channel_only : channel recalibration via SE-like gating
      - full         : spatial + channel (combined)

    This module is applied at selected decoder levels (dec1/dec2/dec3)
    to provide multi-scale boundary-aware feature refinement. It is
    independent of M_full and does not force prior-mask alignment.

    Args:
        ch: input feature channels
        mode: "none" | "spatial_only" | "channel_only" | "full"
        alpha: boundary gate modulation strength
        beta:  boundary enhance conv output strength
    """
    def __init__(self, ch, mode="full", alpha=1.0, beta=0.5):
        super().__init__()
        if mode not in ("none", "spatial_only", "channel_only", "full"):
            raise ValueError(
                "boundary_attn_mode must be one of: "
                "'none', 'spatial_only', 'channel_only', 'full'"
            )
        self.mode = mode
        self.alpha = float(alpha)
        self.beta = float(beta)

        if mode in ("spatial_only", "full"):
            # learnable spatial gate modulated by boundary prior
            self.gate_conv = nn.Sequential(
                nn.Conv2d(ch, ch // 4, 1, bias=False),
                nn.BatchNorm2d(ch // 4),
                nn.ReLU(inplace=True),
                nn.Conv2d(ch // 4, 1, 1, bias=True),
            )
            # depthwise-separable boundary enhance conv
            self.boundary_dw = nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False)
            self.boundary_pw = nn.Sequential(
                nn.Conv2d(ch, ch, 1, bias=False),
                nn.BatchNorm2d(ch),
                nn.ReLU(inplace=True),
            )

        if mode in ("channel_only", "full"):
            self.channel_pool = nn.AdaptiveAvgPool2d(1)
            self.channel_fc = nn.Sequential(
                nn.Conv2d(ch, ch // 4, 1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(ch // 4, ch, 1, bias=True),
            )

    def forward(self, x, boundary_map):
        """
        x:            (B, C, H, W)   decoder features
        boundary_map: (B, 1, H, W)   normalised gradient-difference in [0,1]
        returns:      (B, C, H, W)   boundary-enhanced features
        """
        if self.mode == "none":
            return x

        if self.mode in ("spatial_only", "full"):
            gate = torch.sigmoid(self.gate_conv(x))
            b_gate = boundary_map * gate

            b_feat = self.boundary_dw(x)
            b_feat = self.boundary_pw(b_feat)

            x = x * (1.0 + self.alpha * b_gate) + self.beta * b_feat * b_gate

        if self.mode in ("channel_only", "full"):
            ch_attn = torch.sigmoid(self.channel_fc(self.channel_pool(x)))
            x = x * ch_attn

        return x


class PatchTokenMixer(nn.Module):
    """
    Convert (B,C,H,W) -> tokens by PatchEmbed2D, apply Swin blocks, back to (B,C,H',W')
    + Accept semantic prior M at same spatial size as input x, then resize to token grid and pass down.
    """
    def __init__(self, img_size, in_ch, embed_dim, patch_size=2, num_heads=4, window_size=8,
                 prior_beta=1.0, learnable_prior=False,
                 prior_bias_mode="sum_log"):
        super().__init__()
        self.patch_embed = PatchEmbed2D(
            img_size=img_size, patch_size=patch_size, in_chans=in_ch, embed_dim=embed_dim
        )
        self.embed_dim = embed_dim
        self.patch_size = patch_size

        self.blocks = nn.ModuleList([
            SwinTransformerBlock2D(dim=embed_dim, num_heads=num_heads,
                                   window_size=window_size, shift_size=0,
                                   prior_beta=prior_beta, learnable_prior=learnable_prior,
                                   prior_bias_mode=prior_bias_mode),
            SwinTransformerBlock2D(dim=embed_dim, num_heads=num_heads,
                                   window_size=window_size, shift_size=window_size // 2,
                                   prior_beta=prior_beta, learnable_prior=learnable_prior,
                                   prior_bias_mode=prior_bias_mode),
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.back = nn.Conv2d(embed_dim, in_ch, 1)

    def forward(self, x, M=None):
        """
        x: (B,C,H,W)
        M: (B,1,H,W) aligned to x resolution (same H,W). If None -> no prior injection.
        """
        tokens = self.patch_embed(x)  # (B, L, E)
        H, W = self.patch_embed.patches_resolution

        # prepare M_map aligned to token grid size (H,W)
        if M is not None:
            M_tok = F.interpolate(M, size=(H, W), mode="bilinear", align_corners=False)  # (B,1,H,W)
            M_map = M_tok.permute(0, 2, 3, 1).contiguous()  # (B,H,W,1)
        else:
            M_map = None

        for blk in self.blocks:
            tokens = blk(tokens, H, W, M_map=M_map)

        tokens = self.norm(tokens)
        feat = tokens.transpose(1, 2).contiguous().view(-1, self.embed_dim, H, W)  # (B,E,H,W)
        feat = self.back(feat)  # (B,C,H,W)
        return feat


class CrossAttentionFuse(nn.Module):
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )
        self.ln = nn.LayerNorm(dim)

    def forward(self, t1, t2):
        a12, _ = self.mha(query=t1, key=t2, value=t2, need_weights=False)
        a21, _ = self.mha(query=t2, key=t1, value=t1, need_weights=False)
        z = a12 + a21
        z = self.ln(z + self.ffn(z))
        return z


class FocusCompetitionCrossFuse(nn.Module):
    """Shared bidirectional attention with optional source or residual gates.

    sigmoid_value reproduces the original independent quality gates. Softmax
    compares the two shared logits at each spatial token (temperature 1).
    Residual gates are applied after projection + LayerNorm, by source.
    """
    GATES = ("sigmoid_value", "softmax_value", "sigmoid_residual",
             "softmax_residual", "fixed_residual")

    def __init__(self, dim, num_heads=4, focus_mode="learned",
                 residual_mode="pure", focus_alpha=1.0, gate="sigmoid_value"):
        super().__init__()
        if gate not in self.GATES or (gate != "sigmoid_value" and focus_mode != "learned"):
            raise ValueError("Alternative competition gates require learned source logits")
        self.gate = gate
        if focus_mode not in ("energy", "learned", "hybrid"):
            raise ValueError(
                "focus_mode must be one of: 'energy', 'learned', 'hybrid'"
            )
        if residual_mode not in ("pure", "direct"):
            raise ValueError(
                "residual_mode must be one of: 'pure', 'direct'"
            )
        self.dim = dim
        self.focus_mode = focus_mode
        self.residual_mode = residual_mode
        self.focus_alpha = float(focus_alpha)

        # Shared multi-head cross-attention
        self.mha = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, batch_first=True
        )

        # Cross-complementary residual projections
        self.res_proj12 = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.res_proj21 = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )

        # Per-branch source-quality scorer (A2 — cross-branch contrastive input).
        # Residual scoring: q_base (single-branch, always reliable) + q_mod
        # (cross-branch contrast, strong at boundaries, weak in homogeneous regions).
        # When t-t_other ≈ 0 (inside uniform focus areas), q_mod ≈ 0 and the
        # scorer gracefully degrades to single-branch quality estimation.
        if focus_mode in ("learned", "hybrid") and gate != "fixed_residual":
            # single-branch baseline — always provides a reasonable quality signal
            self.quality_base = nn.Linear(dim, 1)
            # cross-branch contrast modulation — enhances decisions at boundaries
            self.quality_scorer = nn.Sequential(
                nn.Linear(dim * 2, dim // 4),
                nn.LayerNorm(dim // 4),
                nn.ReLU(inplace=True),
                nn.Linear(dim // 4, dim // 8),
                nn.LayerNorm(dim // 8),
                nn.ReLU(inplace=True),
                nn.Linear(dim // 8, 1),
            )
            # Zero-init the last layer so q_mod starts at 0 — training begins
            # with pure single-branch behaviour (v2-equivalent), then gradually
            # learns cross-branch modulation.
            nn.init.zeros_(self.quality_scorer[-1].weight)
            nn.init.zeros_(self.quality_scorer[-1].bias)
        else:
            self.quality_base = None
            self.quality_scorer = None

        # Post-fusion FFN
        self.fusion = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )
        self.ln = nn.LayerNorm(dim)
        self.last_quality_1 = None  # (B, L)  diagnostic
        self.last_quality_2 = None  # (B, L)  diagnostic

    @staticmethod
    def _feature_energy(t):
        """Per-token L2 norm, normalised per sample to [0,1]."""
        e = t.norm(dim=-1, keepdim=True)  # (B, L, 1)
        e_min = e.amin(dim=1, keepdim=True)
        e_max = e.amax(dim=1, keepdim=True)
        return (e - e_min) / (e_max - e_min + 1e-6)

    def _score(self, t, other):
        return self.quality_base(t) + self.quality_scorer(torch.cat([t, t - other], dim=-1))

    def _source_quality(self, t, t_other=None):
        if self.focus_mode == "energy":
            return self._feature_energy(t)
        q = torch.sigmoid(self._score(t, t_other))
        if self.focus_mode == "hybrid":
            return 0.5 * self._feature_energy(t) + 0.5 * q
        return q

    def _gates(self, t1, t2):
        if self.gate == "fixed_residual":
            return torch.full_like(t1[..., :1], .5), torch.full_like(t2[..., :1], .5)
        if self.gate.startswith("softmax"):
            logits = torch.cat([self._score(t1, t2), self._score(t2, t1)], dim=-1)
            return torch.softmax(logits.float(), dim=-1).split(1, dim=-1)
        return self._source_quality(t1, t2), self._source_quality(t2, t1)

    def forward(self, t1, t2):
        Q1, Q2 = self._gates(t1, t2)
        self.last_quality_1 = Q1.detach().squeeze(-1)
        self.last_quality_2 = Q2.detach().squeeze(-1)

        pre = self.gate.endswith("_value")
        V2 = t2 * Q2 if pre else t2
        V1 = t1 * Q1 if pre else t1
        a12, _ = self.mha(query=t1, key=t2, value=V2, need_weights=False)
        a21, _ = self.mha(query=t2, key=t1, value=V1, need_weights=False)

        # Subtract the query before projection in the pure residual variant.
        if self.residual_mode == "pure":
            r12 = self.res_proj12(a12 - t1)
            r21 = self.res_proj21(a21 - t2)
        else:
            r12 = self.res_proj12(a12)
            r21 = self.res_proj21(a21)

        if not pre:
            r12, r21 = Q2 * r12, Q1 * r21
        z = (t1 + t2) / 2.0 + self.focus_alpha * (r12 + r21)
        z = self.ln(z + self.fusion(z))
        return z


class HybridFusionNet(nn.Module):
    """
    Hybrid encoder + Swin token mixer + decoder mask
    + SemanticPriorM injected into Swin window attention at all stages.
    """
    def __init__(self, in_channels=3, base_channels=64, img_size=512,
                 use_semantic_prior=True,
                 prior_diff_mode="lap", prior_semantic_mode="edge",
                 prior_lam=2.0, prior_gamma=1.5,
                 prior_semantic_alpha=0.7, prior_semantic_mu=0.5,
                 prior_beta=1.0, learnable_prior=False,
                 prior_bias_mode="sum_log",
                 bottleneck_attn_mode="pseudo",
                 feature_attn_mode="baseline",
                 feature_attn_stages="all",
                 feature_attn_config=None,
                 mask_prior_mode="none",
                 mask_prior_alpha=1.0,
                 mask_refine_mode="none",
                 mask_refine_alpha=1.0,
                 boundary_attn_mode="none",
                 boundary_attn_alpha=1.0,
                 boundary_attn_beta=0.5,
                 boundary_attn_stages="dec1,dec2,dec3",
                 focus_competition_mode="learned",
                 focus_competition_alpha=1.0,
                 focus_competition_residual="pure",
                 use_deeplab=True, deeplab_ckpt_path=None,
                 deeplab_pretrained=True, focus_gate="sigmoid_value"):
        super().__init__()
        if bottleneck_attn_mode not in ("pseudo", "true_cross", "focus_competition"):
            raise ValueError(
                "bottleneck_attn_mode must be 'pseudo', 'true_cross', or 'focus_competition'"
            )
        self.bottleneck_attn_mode = bottleneck_attn_mode
        self.focus_competition_mode = focus_competition_mode
        self.focus_gate = focus_gate
        self.focus_competition_alpha = float(focus_competition_alpha)
        self.focus_competition_residual = focus_competition_residual
        if feature_attn_mode not in self._valid_feature_attn_modes():
            raise ValueError(
                "feature_attn_mode must be one of: "
                "'baseline', 'eca', 'spatial', 'eca_spatial', 'multiscale', 'eca_multiscale'"
            )
        self.feature_attn_mode = feature_attn_mode
        self.feature_attn_stages = self._parse_feature_attn_stages(feature_attn_stages)
        self.feature_attn_config = feature_attn_config
        self.feature_attn_stage_modes = self._resolve_feature_attn_stage_modes(
            feature_attn_mode=feature_attn_mode,
            feature_attn_stages=feature_attn_stages,
            feature_attn_config=feature_attn_config,
        )
        valid_mask_prior = ("none", "concat", "gate", "concat_gate")
        if mask_prior_mode not in valid_mask_prior:
            raise ValueError("mask_prior_mode must be one of: 'none', 'concat', 'gate', 'concat_gate'")
        self.mask_prior_mode = mask_prior_mode
        self.mask_prior_alpha = float(mask_prior_alpha)
        valid_mask_refine = ("none", "residual", "edge")
        if mask_refine_mode not in valid_mask_refine:
            raise ValueError("mask_refine_mode must be one of: 'none', 'residual', 'edge'")
        self.mask_refine_mode = mask_refine_mode
        self.mask_refine_alpha = float(mask_refine_alpha)
        valid_boundary_attn = ("none", "spatial_only", "channel_only", "full")
        if boundary_attn_mode not in valid_boundary_attn:
            raise ValueError(
                "boundary_attn_mode must be one of: "
                "'none', 'spatial_only', 'channel_only', 'full'"
            )
        self.boundary_attn_mode = boundary_attn_mode
        self.boundary_attn_alpha = float(boundary_attn_alpha)
        self.boundary_attn_beta = float(boundary_attn_beta)
        self.boundary_attn_stages = self._parse_boundary_attn_stages(boundary_attn_stages)
        self.last_prior = None
        self.last_focus_C1 = None  # populated when bottleneck is focus_competition
        self.last_quality_1 = None  # (B, L) source quality of img1 tokens (v2)
        self.last_quality_2 = None  # (B, L) source quality of img2 tokens (v2)
        self.img_size = img_size
        C = base_channels

        # semantic prior module
        self.use_semantic_prior = bool(use_semantic_prior)
        if self.use_semantic_prior:
            self.semantic_prior = SemanticPriorM(
                diff_mode=prior_diff_mode,
                semantic_mode=prior_semantic_mode,
                lam=prior_lam,
                gamma=prior_gamma,
                semantic_alpha=prior_semantic_alpha,
                semantic_mu=prior_semantic_mu,
                use_deeplab=use_deeplab,
                deeplab_ckpt_path=deeplab_ckpt_path,
                deeplab_pretrained=deeplab_pretrained
            )
        else:
            self.semantic_prior = None

        # stem
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, C, 3, padding=1, bias=False),
            nn.BatchNorm2d(C),
            nn.ReLU(inplace=True),
        )

        # CNN stages
        self.cnn_stage1 = nn.Sequential(DenseConvBlock(C, 32, 3), DenseConvBlock(C, 32, 3))
        self.cnn_stage2 = nn.Sequential(DenseConvBlock(C, 32, 3), DenseConvBlock(C, 32, 3))
        self.cnn_stage3 = nn.Sequential(DenseConvBlock(C, 32, 3), DenseConvBlock(C, 32, 3))
        self.cnn_stage4 = nn.Sequential(DenseConvBlock(C, 32, 3), DenseConvBlock(C, 32, 3))

        self.down = nn.Sequential(
            nn.Conv2d(C, C, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(C),
            nn.ReLU(inplace=True),
        )

        # Transformer mixers (concat features)
        # Note: tr1-tr4 are not strict img1 <-> img2 cross-attention.
        # The two feature streams are first concatenated on the channel axis, then
        # Swin window self-attention is applied to the joint feature tensor.
        # A stricter cross-attention design would keep f1/f2 as separate tokens:
        # q1 from f1, k2/v2 from f2; q2 from f2, k1/v1 from f1.
        self.tr1 = PatchTokenMixer(img_size=img_size,     in_ch=C * 2, embed_dim=96,
                                   patch_size=2, num_heads=4, window_size=8,
                                   prior_beta=prior_beta, learnable_prior=learnable_prior,
                                   prior_bias_mode=prior_bias_mode)
        self.tr2 = PatchTokenMixer(img_size=img_size//2,  in_ch=C * 2, embed_dim=128,
                                   patch_size=2, num_heads=4, window_size=8,
                                   prior_beta=prior_beta, learnable_prior=learnable_prior,
                                   prior_bias_mode=prior_bias_mode)
        self.tr3 = PatchTokenMixer(img_size=img_size//4,  in_ch=C * 2, embed_dim=160,
                                   patch_size=2, num_heads=5, window_size=8,
                                   prior_beta=prior_beta, learnable_prior=learnable_prior,
                                   prior_bias_mode=prior_bias_mode)
        self.tr4 = PatchTokenMixer(img_size=img_size//8,  in_ch=C * 2, embed_dim=192,
                                   patch_size=2, num_heads=6, window_size=8,
                                   prior_beta=prior_beta, learnable_prior=learnable_prior,
                                   prior_bias_mode=prior_bias_mode)

        self.tr_proj1 = nn.Conv2d(C * 2, C, 1)
        self.tr_proj2 = nn.Conv2d(C * 2, C, 1)
        self.tr_proj3 = nn.Conv2d(C * 2, C, 1)
        self.tr_proj4 = nn.Conv2d(C * 2, C, 1)

        self.em1 = self._build_stage_attention(C, "stage1")
        self.em2 = self._build_stage_attention(C, "stage2")
        self.em3 = self._build_stage_attention(C, "stage3")
        self.em4 = self._build_stage_attention(C, "stage4")

        # Bottleneck token interaction.
        # CrossAttentionFuse uses query/key/value attention internally, but both
        # token inputs below come from the same fused cat4 tensor. This is better
        # described as token-level asymmetric interaction / pseudo cross-attention,
        # not strict dual-image cross-attention.
        self.bottleneck_embed = nn.Conv2d(C * 2, 192, 1)
        if self.bottleneck_attn_mode in ("true_cross", "focus_competition"):
            self.bottleneck_proj1 = nn.Conv2d(C, 192, 1)
            self.bottleneck_proj2 = nn.Conv2d(C, 192, 1)
        else:
            self.bottleneck_proj1 = None
            self.bottleneck_proj2 = None
        self.cross_fuse = self._build_cross_fuse()
        self.bottleneck_back = nn.Conv2d(192, C, 1)

        self.up3 = nn.ConvTranspose2d(C, C, 2, stride=2)
        self.up2 = nn.ConvTranspose2d(C, C, 2, stride=2)
        self.up1 = nn.ConvTranspose2d(C, C, 2, stride=2)
        self.up0 = nn.ConvTranspose2d(C, C, 2, stride=2)

        self.dec3 = nn.Sequential(nn.Conv2d(C * 2, C, 3, padding=1), nn.ReLU(inplace=True))
        self.dec2 = nn.Sequential(nn.Conv2d(C * 2, C, 3, padding=1), nn.ReLU(inplace=True))
        self.dec1 = nn.Sequential(nn.Conv2d(C * 2, C, 3, padding=1), nn.ReLU(inplace=True))
        self.dec0 = nn.Sequential(nn.Conv2d(C * 2, C, 3, padding=1), nn.ReLU(inplace=True))

        # ---- boundary-guided decoder attention ----
        if self.boundary_attn_mode != "none":
            self.bga3 = BoundaryGuidedAttention(
                C, mode=self.boundary_attn_mode,
                alpha=self.boundary_attn_alpha, beta=self.boundary_attn_beta
            ) if "dec3" in self.boundary_attn_stages else nn.Identity()
            self.bga2 = BoundaryGuidedAttention(
                C, mode=self.boundary_attn_mode,
                alpha=self.boundary_attn_alpha, beta=self.boundary_attn_beta
            ) if "dec2" in self.boundary_attn_stages else nn.Identity()
            self.bga1 = BoundaryGuidedAttention(
                C, mode=self.boundary_attn_mode,
                alpha=self.boundary_attn_alpha, beta=self.boundary_attn_beta
            ) if "dec1" in self.boundary_attn_stages else nn.Identity()
        else:
            self.bga3 = nn.Identity()
            self.bga2 = nn.Identity()
            self.bga1 = nn.Identity()

        if self.mask_refine_mode == "residual":
            self.mask_refine = MaskRefineBlock(C)
        elif self.mask_refine_mode == "edge":
            self.mask_refine = EdgeGuidedMaskRefine(C)
        else:
            self.mask_refine = nn.Identity()

        mask_head_in_ch = C + 1 if self.mask_prior_mode in ("concat", "concat_gate") else C
        self.mask_head = nn.Sequential(
            nn.Conv2d(mask_head_in_ch, C, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(C, 1, 1)
        )

        # Do not traverse the frozen pretrained/custom segmentation model.
        for child in self.children():
            if child is not self.semantic_prior:
                child.apply(self._init_weights)
        self._reset_quality_modulation()

    def _reset_quality_modulation(self):
        scorer = getattr(self.cross_fuse, "quality_scorer", None)
        if scorer is not None:
            nn.init.zeros_(scorer[-1].weight)
            nn.init.zeros_(scorer[-1].bias)

    def init_paired(self, seed):
        """Name-stable initialization for ablations. Only call before training."""
        import hashlib
        with torch.random.fork_rng(devices=[]):
            for name, layer in self.named_modules():
                if name.startswith("semantic_prior"):
                    continue
                # These two FFNs have identical layers under different checkpoint names.
                init_name = name.replace("cross_fuse.ffn.", "cross_fuse.fusion.")
                key = hashlib.sha256(f"{seed}/{init_name}".encode()).digest()
                torch.random.default_generator.manual_seed(int.from_bytes(key[:8], "little"))
                if isinstance(layer, nn.MultiheadAttention):
                    layer._reset_parameters()
                elif isinstance(layer, nn.ConvTranspose2d):
                    layer.reset_parameters()
                else:
                    self._init_weights(layer)
                    if isinstance(layer, nn.Conv2d) and layer.bias is not None:
                        nn.init.zeros_(layer.bias)
                if hasattr(layer, "relative_position_bias_table"):
                    trunc_normal_(layer.relative_position_bias_table, std=.02)
        self._reset_quality_modulation()

    @staticmethod
    def _valid_feature_attn_modes():
        return ("baseline", "eca", "spatial", "eca_spatial", "multiscale", "eca_multiscale")

    @staticmethod
    def _parse_boundary_attn_stages(stages):
        if stages is None:
            return {"dec1", "dec2", "dec3"}
        if isinstance(stages, (list, tuple, set)):
            items = list(stages)
        else:
            items = [s.strip().lower() for s in str(stages).split(",") if s.strip()]

        aliases = {
            "all": {"dec1", "dec2", "dec3"},
            "none": set(),
            "dec1": {"dec1"},
            "dec2": {"dec2"},
            "dec3": {"dec3"},
        }
        parsed = set()
        for item in items:
            key = str(item).strip().lower()
            if key not in aliases:
                raise ValueError(
                    "boundary_attn_stages must use: all, none, dec1, dec2, dec3, "
                    "or comma-separated combinations (e.g. dec1,dec2,dec3)"
                )
            parsed.update(aliases[key])
        return parsed

    @staticmethod
    def _parse_feature_attn_stages(stages):
        if stages is None:
            return {"stage1", "stage2", "stage3", "stage4"}
        if isinstance(stages, (list, tuple, set)):
            items = list(stages)
        else:
            items = [s.strip().lower() for s in str(stages).split(",") if s.strip()]

        aliases = {
            "all": {"stage1", "stage2", "stage3", "stage4"},
            "none": set(),
            "stage1": {"stage1"},
            "s1": {"stage1"},
            "stage2": {"stage2"},
            "s2": {"stage2"},
            "stage3": {"stage3"},
            "s3": {"stage3"},
            "stage4": {"stage4"},
            "s4": {"stage4"},
            "stage23": {"stage2", "stage3"},
            "stage2-3": {"stage2", "stage3"},
            "s23": {"stage2", "stage3"},
        }
        parsed = set()
        for item in items:
            key = str(item).strip().lower()
            if key not in aliases:
                raise ValueError(
                    "feature_attn_stages must use: all, none, stage1, stage2, "
                    "stage3, stage4, stage23, or comma-separated combinations"
                )
            parsed.update(aliases[key])
        return parsed

    @classmethod
    def _parse_feature_attn_config(cls, config):
        if config is None or str(config).strip() == "":
            return None

        valid_stages = {"stage1", "stage2", "stage3", "stage4"}
        stage_aliases = {
            "stage1": "stage1", "s1": "stage1",
            "stage2": "stage2", "s2": "stage2",
            "stage3": "stage3", "s3": "stage3",
            "stage4": "stage4", "s4": "stage4",
        }
        parsed = {stage: "baseline" for stage in valid_stages}
        for item in str(config).split(","):
            item = item.strip()
            if not item:
                continue
            if ":" not in item:
                raise ValueError(
                    "feature_attn_config must use 'stage:mode' pairs, "
                    "for example 'stage1:spatial,stage2:eca_spatial'"
                )
            stage, mode = [part.strip().lower() for part in item.split(":", 1)]
            if stage not in stage_aliases:
                raise ValueError("feature_attn_config stage must be stage1, stage2, stage3, or stage4")
            if mode not in cls._valid_feature_attn_modes():
                raise ValueError(
                    "feature_attn_config mode must be one of: "
                    "'baseline', 'eca', 'spatial', 'eca_spatial', 'multiscale', 'eca_multiscale'"
                )
            parsed[stage_aliases[stage]] = mode
        return parsed

    @classmethod
    def _resolve_feature_attn_stage_modes(cls, feature_attn_mode, feature_attn_stages, feature_attn_config):
        config = cls._parse_feature_attn_config(feature_attn_config)
        if config is not None:
            return config

        enabled_stages = cls._parse_feature_attn_stages(feature_attn_stages)
        return {
            stage: feature_attn_mode if stage in enabled_stages else "baseline"
            for stage in ("stage1", "stage2", "stage3", "stage4")
        }

    def _build_stage_attention(self, channels, stage_name):
        mode = self.feature_attn_stage_modes.get(stage_name, "baseline")
        return StageAttentionEnhance(channels, mode=mode)

    def _build_cross_fuse(self):
        if self.bottleneck_attn_mode == "focus_competition":
            return FocusCompetitionCrossFuse(
                dim=192, num_heads=6,
                focus_mode=self.focus_competition_mode,
                gate=self.focus_gate,
                residual_mode=self.focus_competition_residual,
                focus_alpha=self.focus_competition_alpha,
            )
        return CrossAttentionFuse(dim=192, num_heads=6)

    def _apply_mask_prior(self, x, M_full):
        if self.mask_prior_mode == "none":
            return x

        if M_full is None:
            M_mask = torch.zeros(
                x.shape[0], 1, x.shape[2], x.shape[3],
                device=x.device, dtype=x.dtype
            )
        else:
            M_mask = F.interpolate(M_full, size=x.shape[-2:], mode="bilinear", align_corners=False)

        if self.mask_prior_mode in ("gate", "concat_gate"):
            x = x * (1.0 + self.mask_prior_alpha * M_mask)
        if self.mask_prior_mode in ("concat", "concat_gate"):
            x = torch.cat([x, M_mask], dim=1)
        return x

    @staticmethod
    def _image_grad_mag(gray):
        kx = torch.tensor([[-1, 0, 1],
                           [-2, 0, 2],
                           [-1, 0, 1]], dtype=gray.dtype, device=gray.device).view(1, 1, 3, 3)
        ky = torch.tensor([[-1, -2, -1],
                           [0, 0, 0],
                           [1, 2, 1]], dtype=gray.dtype, device=gray.device).view(1, 1, 3, 3)
        gx = F.conv2d(gray, kx, padding=1)
        gy = F.conv2d(gray, ky, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    @staticmethod
    def _normalize_map(m):
        m = m - m.amin(dim=(-2, -1), keepdim=True)
        return m / (m.amax(dim=(-2, -1), keepdim=True) + 1e-8)

    def _focus_boundary_hint(self, img1, img2, size):
        g1 = SemanticPriorM._to_gray(img1)
        g2 = SemanticPriorM._to_gray(img2)
        edge = (self._image_grad_mag(g1) - self._image_grad_mag(g2)).abs()
        edge = self._normalize_map(edge)
        return F.interpolate(edge, size=size, mode="bilinear", align_corners=False)

    def _apply_mask_refine(self, x, img1, img2):
        if self.mask_refine_mode == "none":
            return x
        if self.mask_refine_mode == "residual":
            return self.mask_refine(x)
        edge = self._focus_boundary_hint(img1, img2, x.shape[-2:])
        return self.mask_refine(x, edge, alpha=self.mask_refine_alpha)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def _stage(self, f1, f2, cnn_block, tr_mixer, tr_proj, em, M_stage=None):
        f1 = cnn_block(f1)
        f2 = cnn_block(f2)

        cat = torch.cat([f1, f2], dim=1)  # (B,2C,H,W)

        # Transformer on concat with semantic prior M_stage.
        # q/k/v are all generated from cat, so this is self-attention on
        # concatenated features instead of explicit img1-to-img2 cross-attention.
        tr = tr_mixer(cat, M=M_stage)     # (B,2C,H/2,W/2)   PatchTokenMixer--把特征图变成 token（下采样）


        tr = tr_proj(tr)                  # (B,C,H/2,W/2)
        tr = F.interpolate(tr, size=f1.shape[-2:], mode="bilinear", align_corners=False)

        guide = (f1 + f2 + tr) / 3.0
        guide = em(guide)

        f1 = f1 + guide
        f2 = f2 + guide
        return f1, f2, guide

    def forward(self, img1, img2):
        # ---- semantic prior (compute once at full-res) ----
        if self.use_semantic_prior and self.semantic_prior is not None:
            # ensure seg model on same device
            self.semantic_prior.seg = self.semantic_prior.seg.to(img1.device) if self.semantic_prior.seg is not None else None
            M_full = self.semantic_prior(img1, img2)  # (B,1,512,512)
        else:
            M_full = None
        self.last_prior = M_full.detach() if M_full is not None else None

        # ---- boundary prior (gradient difference, independent of M_full) ----
        if self.boundary_attn_mode != "none":
            B_full = self._focus_boundary_hint(img1, img2, img1.shape[-2:])
        else:
            B_full = None

        # ---- stem ----
        f1 = self.stem(img1)
        f2 = self.stem(img2)

        # stage1 (512)
        M1 = M_full
        s1_f1, s1_f2, s1_g = self._stage(f1, f2, self.cnn_stage1, self.tr1, self.tr_proj1, self.em1, M_stage=M1)

        # stage2 (256)
        d1_f1, d1_f2 = self.down(s1_f1), self.down(s1_f2)
        M2 = F.interpolate(M_full, size=d1_f1.shape[-2:], mode="bilinear", align_corners=False) if M_full is not None else None
        s2_f1, s2_f2, s2_g = self._stage(d1_f1, d1_f2, self.cnn_stage2, self.tr2, self.tr_proj2, self.em2, M_stage=M2)

        # stage3 (128)
        d2_f1, d2_f2 = self.down(s2_f1), self.down(s2_f2)
        M3 = F.interpolate(M_full, size=d2_f1.shape[-2:], mode="bilinear", align_corners=False) if M_full is not None else None
        s3_f1, s3_f2, s3_g = self._stage(d2_f1, d2_f2, self.cnn_stage3, self.tr3, self.tr_proj3, self.em3, M_stage=M3)

        # stage4 (64)
        d3_f1, d3_f2 = self.down(s3_f1), self.down(s3_f2)
        M4 = F.interpolate(M_full, size=d3_f1.shape[-2:], mode="bilinear", align_corners=False) if M_full is not None else None
        s4_f1, s4_f2, s4_g = self._stage(d3_f1, d3_f2, self.cnn_stage4, self.tr4, self.tr_proj4, self.em4, M_stage=M4)

        # ---- bottleneck interaction ----
        if self.bottleneck_attn_mode == "pseudo":
            cat4 = torch.cat([s4_f1, s4_f2], dim=1)
            b = self.bottleneck_embed(cat4)         # (B,192,64,64)
            B, Cb, H, W = b.shape
            t = b.flatten(2).transpose(1, 2)        # (B,L,C)

            t1 = t
            # t2 is the reversed order of the same fused token sequence, not a
            # token sequence independently generated from img2.
            t2 = torch.flip(t, dims=[1])
        else:
            b1 = self.bottleneck_proj1(s4_f1)
            b2 = self.bottleneck_proj2(s4_f2)
            B, Cb, H, W = b1.shape
            t1 = b1.flatten(2).transpose(1, 2)
            t2 = b2.flatten(2).transpose(1, 2)

        z = self.cross_fuse(t1, t2)
        self.last_focus_C1 = getattr(self.cross_fuse, "last_focus_C1", None)
        self.last_quality_1 = getattr(self.cross_fuse, "last_quality_1", None)
        self.last_quality_2 = getattr(self.cross_fuse, "last_quality_2", None)
        z = z.transpose(1, 2).contiguous().view(B, Cb, H, W)
        z = self.bottleneck_back(z)                 # (B,C,64,64)

        # ---- decoder ----
        x = z
        x = self.up3(x)                             # 128
        x = self.dec3(torch.cat([x, s3_g], dim=1))
        if B_full is not None and "dec3" in self.boundary_attn_stages:
            B3 = F.interpolate(B_full, size=x.shape[-2:], mode="bilinear", align_corners=False)
            x = self.bga3(x, B3)

        x = self.up2(x)                             # 256
        x = self.dec2(torch.cat([x, s2_g], dim=1))
        if B_full is not None and "dec2" in self.boundary_attn_stages:
            B2 = F.interpolate(B_full, size=x.shape[-2:], mode="bilinear", align_corners=False)
            x = self.bga2(x, B2)

        x = self.up1(x)
        x = self.dec1(torch.cat([x, s1_g], dim=1))
        if B_full is not None and "dec1" in self.boundary_attn_stages:
            B1 = F.interpolate(B_full, size=x.shape[-2:], mode="bilinear", align_corners=False)
            x = self.bga1(x, B1)

        x = self._apply_mask_refine(x, img1, img2)
        x = self._apply_mask_prior(x, M_full)
        mask_logits = self.mask_head(x)
        mask = torch.sigmoid(mask_logits)

        fused_image = mask * img1 + (1 - mask) * img2
        return fused_image, mask, mask_logits
