"""Geometric / photometric perturbations for the alignment ablation.

Eigenfaces assume the input is a well-registered, frontal face: every pixel
index means the same facial location across images. These helpers break that
assumption in controlled ways so we can measure how fast recognition degrades.

All functions take and return flat image vectors (``(n, D)`` or ``(D,)``) plus
the 2-D ``shape``; pixels revealed by a transform are filled with the image
edge value so no hard black border is introduced.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

_MODE = "nearest"  # edge-extend rather than zero-fill


def _as_batch(X: np.ndarray, shape: tuple[int, int]):
    X = np.asarray(X, dtype=np.float64)
    flat = X.ndim == 1
    B = X.reshape(1, -1) if flat else X
    imgs = B.reshape(-1, *shape)
    return imgs, flat


def _finish(imgs: np.ndarray, flat: bool) -> np.ndarray:
    out = imgs.reshape(imgs.shape[0], -1)
    return out[0] if flat else out


def translate(X, shape, dx=0.0, dy=0.0):
    """Shift by ``(dy, dx)`` pixels (sub-pixel via spline interpolation)."""
    imgs, flat = _as_batch(X, shape)
    out = np.stack([ndimage.shift(im, (dy, dx), order=1, mode=_MODE) for im in imgs])
    return _finish(out, flat)


def rotate(X, shape, degrees=0.0):
    """Rotate about the image centre."""
    imgs, flat = _as_batch(X, shape)
    out = np.stack([
        ndimage.rotate(im, degrees, reshape=False, order=1, mode=_MODE) for im in imgs
    ])
    return _finish(out, flat)


def rescale(X, shape, factor=1.0):
    """Zoom in/out about the centre, keeping the image size fixed."""
    imgs, flat = _as_batch(X, shape)
    h, w = shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    yy, xx = np.mgrid[0:h, 0:w]
    src_y = (yy - cy) / factor + cy
    src_x = (xx - cx) / factor + cx
    coords = np.array([src_y, src_x])
    out = np.stack([
        ndimage.map_coordinates(im, coords, order=1, mode=_MODE) for im in imgs
    ])
    return _finish(out, flat)


def occlude(X, shape, frac=0.0, where="center", value=0.0):
    """Zero out a square patch covering ``frac`` of the image area."""
    imgs, flat = _as_batch(X, shape)
    imgs = imgs.copy()
    h, w = shape
    side = int(round(np.sqrt(frac) * min(h, w)))
    if side > 0:
        if where == "center":
            y0, x0 = (h - side) // 2, (w - side) // 2
        elif where == "eyes":
            y0, x0 = h // 4, (w - side) // 2
        else:
            y0, x0 = 0, 0
        imgs[:, y0 : y0 + side, x0 : x0 + side] = value
    return _finish(imgs, flat)


def add_noise(X, shape, sigma=0.0, seed=0):
    """Additive Gaussian pixel noise (std in image units)."""
    imgs, flat = _as_batch(X, shape)
    rng = np.random.default_rng(seed)
    out = imgs + rng.normal(0.0, sigma, size=imgs.shape)
    return _finish(np.clip(out, 0.0, 1.0), flat)


PERTURBATIONS = {
    "translation": dict(fn=translate, kw="dx", values=[0, 1, 2, 3, 4, 6, 8], unit="px"),
    "rotation": dict(fn=rotate, kw="degrees", values=[0, 2, 5, 8, 12, 16, 20], unit="deg"),
    "scale": dict(fn=rescale, kw="factor",
                  values=[0.8, 0.9, 1.0, 1.1, 1.2, 1.3], unit="x"),
    "occlusion": dict(fn=occlude, kw="frac",
                      values=[0, 0.05, 0.1, 0.15, 0.25, 0.4], unit="area"),
}
