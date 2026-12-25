"""Sobel-based image fusion scores for 2D luminance with 8-bit range.
Q: Xydeas/Petrovic, magnitude-weighted. N: Kumar modified artifact measure,
as defined by https://github.com/hli1221/imagefusion-rfn-nest/blob/master/analysis_matlab/analysis_nabf.m
"""
import cv2
import numpy as np
from scipy.special import expit


def _gradient(im):
    im = np.asarray(im, dtype=np.float64)
    if im.ndim != 2 or not np.isfinite(im).all():
        raise ValueError("Expected finite 2D luminance")
    dx = cv2.Sobel(im, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    dy = cv2.Sobel(im, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    return np.hypot(dx,dy), np.arctan2(dy,dx)


def edge_scores(a,b,f):
    if not np.shape(a)==np.shape(b)==np.shape(f):
        raise ValueError("Spatial sizes must agree")
    gf, af = _gradient(f)
    preserve = energy = artifacts = mass = 0.
    novel = np.ones_like(gf, dtype=bool)
    for image in (a,b):
        g, angle = _gradient(image)
        novel &= gf > g
        strength = np.minimum(g, gf) / np.maximum(np.maximum(g,gf), 1e-12)
        # Fold unoriented edge differences to [0, pi/2].
        orientation = np.abs((angle-af) % np.pi - np.pi/2) * (2/np.pi)
        q = (.9994 * expit(15*(strength-.5))) * (.9879 * expit(22*(orientation-.8)))
        preserve += np.sum(q*g)
        energy += g.sum()
        w = np.where(g >= 2, g**1.5, .001)
        retention = np.sqrt(.9999 * expit(19*(strength-.5)) * .9995 * expit(22*(orientation-.5)))
        artifacts += w*(1-retention)
        mass += w.sum()
    return float(preserve/energy) if energy else np.nan, float(artifacts[novel].sum()/mass)
