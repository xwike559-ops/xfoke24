"""Feature mutual information metrics for image fusion.

This is a NumPy port of the FAST-FMI formulation by Haghighat and Razian.
For FMIpixel, raw intensities are evaluated in overlapping 3 x 3 windows.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fftpack import dctn
from scipy.ndimage import generic_gradient_magnitude, sobel


_EPS = np.finfo(np.float64).eps


def _extract_feature(image, feature, window_size):
    if feature == "none":
        return image
    if feature == "gradient":
        return generic_gradient_magnitude(image, sobel)
    if feature == "edge":
        return (sobel(image) > window_size).astype(np.float64)
    if feature == "dct":
        return dctn(image, type=2, norm="ortho")
    if feature == "wavelet":
        raise NotImplementedError("Wavelet feature extraction is not implemented.")
    raise ValueError(
        "feature must be one of: 'none', 'gradient', 'edge', 'dct', 'wavelet'"
    )


def _patch_pdf(patches):
    patch_min = patches.min(axis=1, keepdims=True)
    patch_max = patches.max(axis=1, keepdims=True)
    span = patch_max - patch_min
    normalized = np.divide(
        patches - patch_min,
        span,
        out=np.ones_like(patches),
        where=span > _EPS,
    )
    return normalized / np.maximum(normalized.sum(axis=1, keepdims=True), _EPS)


def _entropy(probabilities, axis):
    terms = np.zeros_like(probabilities)
    positive = probabilities > _EPS
    terms[positive] = -probabilities[positive] * np.log2(probabilities[positive])
    return terms.sum(axis=axis)


def _bound_pdf(source_cdf, fused_cdf, positive):
    source_grid = source_cdf[:, None, :]
    fused_grid = fused_cdf[:, :, None]
    if positive:
        bound_cdf = np.minimum(fused_grid, source_grid)
    else:
        bound_cdf = np.maximum(fused_grid + source_grid - 1.0, 0.0)

    padded = np.pad(bound_cdf, ((0, 0), (1, 0), (1, 0)), mode="constant")
    bound_pdf = np.diff(np.diff(padded, axis=1), axis=2)
    independent_cdf = fused_grid * source_grid
    return bound_pdf, np.sum(bound_cdf - independent_cdf, axis=(1, 2))


def _normalized_fmi(source_patches, fused_patches):
    scores = np.ones(source_patches.shape[0], dtype=np.float64)
    different = ~np.all(source_patches == fused_patches, axis=1)
    if not np.any(different):
        return scores

    source_pdf = _patch_pdf(source_patches[different])
    fused_pdf = _patch_pdf(fused_patches[different])
    source_cdf = np.cumsum(source_pdf, axis=1)
    fused_cdf = np.cumsum(fused_pdf, axis=1)

    source_centered = source_pdf - source_pdf.mean(axis=1, keepdims=True)
    fused_centered = fused_pdf - fused_pdf.mean(axis=1, keepdims=True)
    correlation_num = np.sum(source_centered * fused_centered, axis=1)
    correlation_den = np.sqrt(
        np.sum(source_centered**2, axis=1) * np.sum(fused_centered**2, axis=1)
    )
    correlation = np.divide(
        correlation_num,
        correlation_den,
        out=np.zeros_like(correlation_num),
        where=correlation_den > _EPS,
    )

    positions = np.arange(1, source_pdf.shape[1] + 1, dtype=np.float64)

    def population_sd(pdf):
        expected = np.sum(pdf * positions, axis=1)
        expected_sq = np.sum(pdf * positions**2, axis=1)
        return np.sqrt(np.maximum(expected_sq - expected**2, 0.0))

    source_sd = population_sd(source_pdf)
    fused_sd = population_sd(fused_pdf)
    sd_product = source_sd * fused_sd

    upper_pdf, upper_cov = _bound_pdf(source_cdf, fused_cdf, positive=True)
    lower_pdf, lower_cov = _bound_pdf(source_cdf, fused_cdf, positive=False)
    positive = correlation >= 0
    bound_pdf = np.where(positive[:, None, None], upper_pdf, lower_pdf)
    bound_cov = np.where(positive, upper_cov, lower_cov)
    bound_corr = np.divide(
        bound_cov,
        sd_product,
        out=np.zeros_like(bound_cov),
        where=sd_product > _EPS,
    )
    mixture = np.divide(
        correlation,
        bound_corr,
        out=np.zeros_like(correlation),
        where=np.abs(bound_corr) > _EPS,
    )
    mixture = np.clip(mixture, 0.0, 1.0)

    independent_pdf = fused_pdf[:, :, None] * source_pdf[:, None, :]
    joint_pdf = (
        mixture[:, None, None] * bound_pdf
        + (1.0 - mixture[:, None, None]) * independent_pdf
    )
    joint_pdf = np.maximum(joint_pdf, 0.0)
    joint_pdf /= np.maximum(joint_pdf.sum(axis=(1, 2), keepdims=True), _EPS)

    source_entropy = _entropy(source_pdf, axis=1)
    fused_entropy = _entropy(fused_pdf, axis=1)
    joint_entropy = _entropy(joint_pdf, axis=(1, 2))
    mutual_information = source_entropy + fused_entropy - joint_entropy
    entropy_sum = source_entropy + fused_entropy
    normalized = np.divide(
        2.0 * mutual_information,
        entropy_sum,
        out=np.zeros_like(mutual_information),
        where=entropy_sum > _EPS,
    )
    scores[different] = np.clip(normalized, 0.0, 1.0)
    return scores


def analysis_fmi(ima, imb, imf, feature="none", w=3, chunk_rows=16):
    """Return normalized FMI averaged across both source images.

    ``feature='none', w=3`` is the FMIpixel configuration from the authors'
    reference implementation. Row chunking bounds memory use for large images.
    """
    if w < 3 or w % 2 == 0:
        raise ValueError("w must be an odd integer greater than or equal to 3")
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")

    images = [np.asarray(image, dtype=np.float64) for image in (ima, imb, imf)]
    if any(image.ndim != 2 for image in images):
        raise ValueError("FMI expects three two-dimensional grayscale images")
    if images[0].shape != images[1].shape or images[0].shape != images[2].shape:
        raise ValueError("Source and fused images must have identical shapes")
    if min(images[0].shape) < w:
        raise ValueError("Image dimensions must be at least as large as w")

    source_a, source_b, fused = [
        _extract_feature(image, feature, w) for image in images
    ]
    windows_a = sliding_window_view(source_a, (w, w))
    windows_b = sliding_window_view(source_b, (w, w))
    windows_f = sliding_window_view(fused, (w, w))

    total = 0.0
    count = 0
    for start in range(0, windows_a.shape[0], chunk_rows):
        stop = min(start + chunk_rows, windows_a.shape[0])
        patches_a = windows_a[start:stop].reshape(-1, w * w)
        patches_b = windows_b[start:stop].reshape(-1, w * w)
        patches_f = windows_f[start:stop].reshape(-1, w * w)
        pair_score = 0.5 * (
            _normalized_fmi(patches_a, patches_f)
            + _normalized_fmi(patches_b, patches_f)
        )
        total += float(pair_score.sum())
        count += pair_score.size

    return total / count
