"""Visible-band vegetation indices.

All functions take an RGB uint8 array of shape (H, W, 3) and return either a
float array (value functions) or a boolean mask (mask functions).
"""
import numpy as np


def _rgb_float(rgb):
    x = np.asarray(rgb, dtype=np.float32)
    return x[..., 0], x[..., 1], x[..., 2]


def exg_value(rgb):
    """Excess Green: 2G - R - B."""
    r, g, b = _rgb_float(rgb)
    return 2.0 * g - r - b


def vari_value(rgb, eps=1e-6):
    """VARI: (G - R) / (G + R - B). Pixels with |denominator| <= eps get 0."""
    r, g, b = _rgb_float(rgb)
    den = g + r - b
    out = np.zeros_like(g)
    np.divide(g - r, den, out=out, where=np.abs(den) > eps)
    return out


def exg_mask(rgb, threshold):
    """Boolean vegetation mask: ExG > threshold."""
    return exg_value(rgb) > threshold


def vari_mask(rgb, threshold):
    """Boolean vegetation mask: VARI > threshold."""
    return vari_value(rgb) > threshold
