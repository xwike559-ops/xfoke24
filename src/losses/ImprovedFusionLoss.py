import torch
import torch.nn as nn
import torch.nn.functional as F


class ImprovedFusionLoss(nn.Module):
    """
    Unsupervised fusion loss for mask-driven multi-focus image fusion.

    L = w_detail * L_detail(LoG)
      + w_ssim   * (1 - SSIM(fused, target_soft))
      + w_struct * L_struct        [Phase A — mask-aligned gradient fidelity]
      + w_bin    * L_mask_bin
      + w_tv     * L_mask_tv

    Phase A — Image-Derived Focus-Weighted Gradient Fidelity (w_struct):
      w = |LoG(img1)| / (|LoG(img1)| + |LoG(img2)| + ε)   [focus measure, mask-independent]
      target_struct = w·img1 + (1-w)·img2
      L_struct = || ∇fused - ∇target_struct ||_1

    Phase B — Edge-Aware Mask TV (w_tv_edge):
      ω(p) = exp(-|∇img1(p) - ∇img2(p)| / σ)
      L_tv_edge = mean(ω · (|∇h M| + |∇w M|))

      At focus boundaries (|∇I1-∇I2| large)  → ω ≈ 0 → reduced TV penalty → sharp transitions allowed.
      At flat / uniform regions (|∇I1-∇I2| small) → ω ≈ 1 → full TV penalty → smooth mask.

    Compatible with existing training call:
        loss, l_detail, l_ssim, l_struct, l_tv_edge, l_bin, l_tv = criterion(...)
    """

    def __init__(
        self,
        w_detail: float = 1.0,
        w_ssim: float = 0.5,
        w_struct: float = 0.0,
        w_grad: float = 0.0,
        w_tv_edge: float = 0.0,
        w_mask_bin: float = 0.05,
        w_mask_tv: float = 0.1,
        # LoG
        gaussian_ksize: int = 5,
        gaussian_sigma: float = 1.0,
        # SSIM
        ssim_ksize: int = 11,
        ssim_sigma: float = 1.5,
        # Phase B edge-aware TV
        tv_edge_sigma: float = 0.15,
        data_range: float = 1.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.w_detail = w_detail
        self.w_ssim = w_ssim
        self.w_struct = w_struct
        self.w_grad = w_grad
        self.w_tv_edge = w_tv_edge
        self.w_mask_bin = w_mask_bin
        self.w_mask_tv = w_mask_tv
        self.tv_edge_sigma = tv_edge_sigma
        self.data_range = data_range
        self.eps = eps

        # Fixed Gaussian kernel (for LoG)
        gk = self._build_gaussian_kernel2d(gaussian_ksize, gaussian_sigma)
        self.register_buffer("gaussian_kernel", gk)

        # Fixed Laplacian kernel (3x3)
        lap = torch.tensor([[0, 1, 0],
                            [1, -4, 1],
                            [0, 1, 0]], dtype=torch.float32)
        self.register_buffer("laplacian_kernel", lap.view(1, 1, 3, 3))

        # Sobel kernels for gradient magnitude (Phase A)
        sobel_x = torch.tensor([[-1, 0, 1],
                                [-2, 0, 2],
                                [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1],
                                [0,  0,  0],
                                [1,  2,  1]], dtype=torch.float32)
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))

        # SSIM Gaussian window
        ssim_w = self._build_gaussian_kernel2d(ssim_ksize, ssim_sigma)
        self.register_buffer("ssim_window", ssim_w)

        # SSIM constants
        K1, K2 = 0.01, 0.03
        self.C1 = (K1 * data_range) ** 2
        self.C2 = (K2 * data_range) ** 2

    @staticmethod
    def _ensure_odd(k: int) -> int:
        k = int(k)
        if k < 3:
            k = 3
        if k % 2 == 0:
            k += 1
        return k

    def _build_gaussian_kernel2d(self, ksize: int, sigma: float) -> torch.Tensor:
        ksize = self._ensure_odd(ksize)
        ax = torch.arange(ksize, dtype=torch.float32) - (ksize - 1) / 2.0
        xx, yy = torch.meshgrid(ax, ax, indexing="ij")
        kernel = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
        kernel = kernel / (kernel.sum() + 1e-12)
        return kernel.view(1, 1, ksize, ksize)

    def _gaussian_blur(self, x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
        """
        x: (B,C,H,W)
        kernel: (1,1,k,k) -> 每通道独立卷积
        """
        B, C, H, W = x.shape
        k = kernel.shape[-1]
        pad = k // 2
        weight = kernel.repeat(C, 1, 1, 1)  # (C,1,k,k)
        return F.conv2d(x, weight, padding=pad, groups=C)

    def _laplacian(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B,C,H,W) -> 每通道独立拉普拉斯
        """
        B, C, H, W = x.shape
        weight = self.laplacian_kernel.repeat(C, 1, 1, 1)  # (C,1,3,3)
        return F.conv2d(x, weight, padding=1, groups=C)

    def _log_response(self, x: torch.Tensor) -> torch.Tensor:
        """
        LoG近似：GaussianBlur -> Laplacian
        """
        x_s = self._gaussian_blur(x, self.gaussian_kernel)
        return self._laplacian(x_s)

    def _ssim(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        计算 SSIM，返回每张图的平均 SSIM（标量）。
        x,y: (B,C,H,W), assumed in [0, data_range]
        """
        # 用高斯窗计算局部均值与方差（逐通道独立）
        mu_x = self._gaussian_blur(x, self.ssim_window)
        mu_y = self._gaussian_blur(y, self.ssim_window)

        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y

        sigma_x2 = self._gaussian_blur(x * x, self.ssim_window) - mu_x2
        sigma_y2 = self._gaussian_blur(y * y, self.ssim_window) - mu_y2
        sigma_xy = self._gaussian_blur(x * y, self.ssim_window) - mu_xy

        # SSIM map
        num = (2 * mu_xy + self.C1) * (2 * sigma_xy + self.C2)
        den = (mu_x2 + mu_y2 + self.C1) * (sigma_x2 + sigma_y2 + self.C2)
        ssim_map = num / (den + self.eps)

        # 先对通道、空间求均值，再对 batch 求均值
        return ssim_map.mean(dim=(1, 2, 3)).mean()

    def _tv_loss(self, m: torch.Tensor) -> torch.Tensor:
        """
        Total Variation: encouraging spatial smoothness.
        m: (B,1,H,W) or (B,C,H,W)
        """
        dh = torch.abs(m[:, :, 1:, :] - m[:, :, :-1, :]).mean()
        dw = torch.abs(m[:, :, :, 1:] - m[:, :, :, :-1]).mean()
        return dh + dw

    def _tv_edge_loss(self, m: torch.Tensor, edge_diff: torch.Tensor) -> torch.Tensor:
        """
        Edge-aware TV: ω(p) * (|∇h M| + |∇w M|).

        ω(p) = exp(-edge_diff(p) / σ) reduces TV penalty at focus boundaries
        where |∇img1 - ∇img2| is large, allowing sharp mask transitions.

        m: (B,1,H,W)  mask
        edge_diff: (B,1,H,W)  |∇img1 - ∇img2| gradient difference, in [0,1]
        """
        # edge weight: low at boundaries, high in smooth regions
        omega = torch.exp(-edge_diff / self.tv_edge_sigma)  # (B,1,H,W)

        dh = omega[:, :, 1:, :] * torch.abs(m[:, :, 1:, :] - m[:, :, :-1, :])
        dw = omega[:, :, :, 1:] * torch.abs(m[:, :, :, 1:] - m[:, :, :, :-1])
        return dh.mean() + dw.mean()

    def _grad_mag(self, x: torch.Tensor) -> torch.Tensor:
        """
        Per-pixel Sobel gradient magnitude, averaged over RGB channels.
        x: (B,3,H,W) → returns (B,1,H,W)
        """
        B, C, H, W = x.shape
        # apply sobel per channel
        kx = self.sobel_x.repeat(C, 1, 1, 1)  # (C,1,3,3)
        ky = self.sobel_y.repeat(C, 1, 1, 1)
        gx = F.conv2d(x, kx, padding=1, groups=C)
        gy = F.conv2d(x, ky, padding=1, groups=C)
        gm = torch.sqrt(gx * gx + gy * gy + self.eps)  # (B,C,H,W)
        return gm.mean(dim=1, keepdim=True)  # (B,1,H,W)

    def forward(self, img1: torch.Tensor, img2: torch.Tensor, fused: torch.Tensor, mask: torch.Tensor):
        """
        img1,img2,fused: (B,3,H,W) in [0,1]
        mask: (B,1,H,W) in (0,1)
        """

        # ---------- 1) LoG detail loss ----------
        log1 = self._log_response(img1)
        log2 = self._log_response(img2)
        logf = self._log_response(fused)

        # max(LoG) 用“幅值”更合理（虚焦时幅值明显变小）
        abs1 = torch.abs(log1)
        abs2 = torch.abs(log2)
        absf = torch.abs(logf)
        abs_max = torch.max(abs1, abs2)

        loss_detail = F.l1_loss(absf, abs_max)

        # ---------- 2) target_soft + SSIM loss ----------
        # 清晰度权重（像素级、逐通道）：w = abs1/(abs1+abs2)
        w = abs1 / (abs1 + abs2 + self.eps)
        target_soft = w * img1 + (1.0 - w) * img2

        ssim_val = self._ssim(fused, target_soft)  # 越大越好
        loss_ssim = 1.0 - ssim_val

        # ---------- 3) mask binarization regularizer ----------
        loss_mask_bin = torch.mean(mask * (1.0 - mask))

        # ---------- 4) mask TV smoothness ----------
        loss_mask_tv = self._tv_loss(mask)

        # ---------- 5) Phase A: image-derived focus-weighted gradient fidelity ----------
        if self.w_struct > 0.0:
            target_struct = w.detach() * img1 + (1.0 - w.detach()) * img2
            grad_f = self._grad_mag(fused)          # (B,1,H,W)
            grad_t = self._grad_mag(target_struct)  # (B,1,H,W)
            loss_struct = F.l1_loss(grad_f, grad_t)
        else:
            loss_struct = torch.tensor(0.0, device=fused.device)

        # ---------- 6) Phase C: multi-scale Sobel gradient fidelity ----------
        # Complements L_detail (2nd-order LoG) with 1st-order gradient at two scales.
        # Lytro textures manifest at different resolutions; single-scale LoG may miss
        # fine textures or over-emphasise coarse edges.
        if self.w_grad > 0.0:
            loss_grad = 0.0
            for scale in (1.0, 0.5):
                if scale < 1.0:
                    h = int(img1.shape[-2] * scale)
                    w = int(img1.shape[-1] * scale)
                    f_s = F.interpolate(fused, size=(h, w), mode="bilinear", align_corners=False)
                    i1_s = F.interpolate(img1, size=(h, w), mode="bilinear", align_corners=False)
                    i2_s = F.interpolate(img2, size=(h, w), mode="bilinear", align_corners=False)
                else:
                    f_s, i1_s, i2_s = fused, img1, img2
                gf = self._grad_mag(f_s)
                g1 = self._grad_mag(i1_s)
                g2 = self._grad_mag(i2_s)
                loss_grad = loss_grad + F.l1_loss(gf, torch.max(g1, g2))
            loss_grad = loss_grad / 2.0
        else:
            loss_grad = torch.tensor(0.0, device=fused.device)

        # ---------- 7) Phase B: edge-aware TV ----------
        # ω(p) = exp(-|∇img1 - ∇img2| / σ) reduces TV penalty at focus boundaries
        if self.w_tv_edge > 0.0:
            grad_1 = self._grad_mag(img1)  # (B,1,H,W)
            grad_2 = self._grad_mag(img2)  # (B,1,H,W)
            edge_diff = torch.abs(grad_1 - grad_2)
            loss_tv_edge = self._tv_edge_loss(mask, edge_diff)
        else:
            loss_tv_edge = torch.tensor(0.0, device=fused.device)

        total_loss = (
            self.w_detail * loss_detail
            + self.w_ssim * loss_ssim
            + self.w_struct * loss_struct
            + self.w_grad * loss_grad
            + self.w_tv_edge * loss_tv_edge
            + self.w_mask_bin * loss_mask_bin
            + self.w_mask_tv * loss_mask_tv
        )

        return total_loss, loss_detail, loss_ssim, loss_struct, loss_grad, loss_tv_edge, loss_mask_bin, loss_mask_tv
