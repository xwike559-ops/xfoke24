import csv
from pathlib import Path

import cv2
import numpy as np
import torch


def _mask_tv(mask_np):
    dh = np.abs(mask_np[1:, :] - mask_np[:-1, :]).mean()
    dw = np.abs(mask_np[:, 1:] - mask_np[:, :-1]).mean()
    return float(dh + dw)


def _safe_corr(a, b):
    a = a.reshape(-1).astype(np.float64)
    b = b.reshape(-1).astype(np.float64)
    if a.std() < 1e-8 or b.std() < 1e-8:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _mask_stats(mask_np, prior_np=None):
    stats = {
        "mask_mean": float(mask_np.mean()),
        "mask_std": float(mask_np.std()),
        "mask_min": float(mask_np.min()),
        "mask_max": float(mask_np.max()),
        "mask_binary_score": float((mask_np * (1.0 - mask_np)).mean()),
        "mask_tv": _mask_tv(mask_np),
    }
    if prior_np is not None:
        stats["prior_mean"] = float(prior_np.mean())
        stats["prior_std"] = float(prior_np.std())
        stats["prior_mask_corr"] = _safe_corr(mask_np, prior_np)
    else:
        stats["prior_mean"] = ""
        stats["prior_std"] = ""
        stats["prior_mask_corr"] = ""
    return stats


def test_model(model, test_loader, device, output_dir=None, max_save=10):
    model.eval()
    results = []
    samples_dir = Path(output_dir) if output_dir is not None else None
    if samples_dir is not None:
        samples_dir.mkdir(parents=True, exist_ok=True)
    stats_rows = []

    with torch.no_grad():
        for i, (img1, img2) in enumerate(test_loader):
            img1, img2 = img1.to(device), img2.to(device)
            fused_img, mask, _ = model(img1, img2)

            res_list = [img1, img2, fused_img]
            np_imgs = []
            for t in res_list:
                img = t.squeeze().cpu().permute(1, 2, 0).numpy()
                np_imgs.append((img * 255).astype(np.uint8))

            mask_float = mask.squeeze().cpu().numpy().astype(np.float32)
            mask_gray = (mask_float * 255).astype(np.uint8)
            mask_colormap = cv2.applyColorMap(mask_gray, cv2.COLORMAP_JET)

            prior = getattr(model, "last_prior", None)
            prior_float = None
            prior_gray = None
            if prior is not None:
                prior_float = prior.squeeze().detach().cpu().numpy().astype(np.float32)
                prior_gray = (np.clip(prior_float, 0.0, 1.0) * 255).astype(np.uint8)

            row = {"index": i}
            row.update(_mask_stats(mask_float, prior_float))
            stats_rows.append(row)

            results.append((np_imgs[0], np_imgs[1], np_imgs[2], mask_colormap))

            if samples_dir is not None and i < max_save:
                cv2.imwrite(
                    str(samples_dir / f"pair_{i:03d}_fused.png"),
                    cv2.cvtColor(np_imgs[2], cv2.COLOR_RGB2BGR),
                )
                cv2.imwrite(str(samples_dir / f"pair_{i:03d}_mask.png"), mask_colormap)
                cv2.imwrite(str(samples_dir / f"pair_{i:03d}_mask_gray.png"), mask_gray)
                if prior_gray is not None:
                    cv2.imwrite(str(samples_dir / f"pair_{i:03d}_prior.png"), prior_gray)

    if samples_dir is not None and stats_rows:
        stats_path = samples_dir / "mask_stats.csv"
        fieldnames = list(stats_rows[0].keys())
        with stats_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(stats_rows)

    return results


def visualize_results(results, output_dir=None, max_items=3, show=False):
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("matplotlib is required to save overview figures.") from exc

    figures_dir = Path(output_dir) if output_dir is not None else None
    if figures_dir is not None:
        figures_dir.mkdir(parents=True, exist_ok=True)

    for i, (img1, img2, fused, mask) in enumerate(results[:max_items]):
        plt.figure(figsize=(20, 5))

        plt.subplot(1, 4, 1)
        plt.imshow(img1)
        plt.title("Input 1")
        plt.axis("off")

        plt.subplot(1, 4, 2)
        plt.imshow(img2)
        plt.title("Input 2")
        plt.axis("off")

        plt.subplot(1, 4, 3)
        plt.imshow(fused)
        plt.title("Fused Result")
        plt.axis("off")

        plt.subplot(1, 4, 4)
        plt.imshow(mask)
        plt.title("Decision Mask (Attention)")
        plt.axis("off")

        plt.tight_layout()
        if figures_dir is not None:
            plt.savefig(figures_dir / f"pair_{i:03d}_overview.png")
        if show:
            plt.show()
        plt.close()
