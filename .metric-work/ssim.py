"""Legacy metric interface. Inputs are unnormalized 8-bit luminance."""
import numpy as np
import torch
import pytorch_msssim as m


def _score(a, b, fn):
    def tensor(x):
        return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32)[None,None]
    with torch.inference_mode():
        return fn(tensor(a),tensor(b),data_range=255,size_average=True)


def ssim(a,b):
    return _score(a,b,m.ssim)


def ms_ssim(a,b):
    if min(a.shape)<=160:
        raise ValueError("Five-scale MS-SSIM needs sides >160 pixels")
    return _score(a,b,m.ms_ssim)
