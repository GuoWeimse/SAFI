"""util.Convolution / util.Padding from ThunderSTORM v1.3, ported exactly.

The Java convolution is a true convolution (kernel flipped) evaluated on a
padded image with ``padsize = ceil(max(kw, kh) / 2)``; separable kernels are
applied as two independent passes, each with its own padding. The accumulators
are float64 like the original (``double sum``); images are float64 here rather
than Java's float32 storage, which only tightens precision.
"""
from __future__ import annotations

import numpy as np

PADDING_NONE = 0
PADDING_ZERO = 1
PADDING_DUPLICATE = 2
PADDING_CYCLIC = 3


def add_border(image, size: int, method: int = PADDING_DUPLICATE):
    """util.Padding.addBorder -- new padded copy of ``image``."""
    img = np.asarray(image, float)
    if size <= 0:
        return img.copy()
    if method == PADDING_ZERO:
        out = np.zeros((img.shape[0] + 2 * size, img.shape[1] + 2 * size))
        out[size:size + img.shape[0], size:size + img.shape[1]] = img
        return out
    if method == PADDING_DUPLICATE:
        out = np.pad(img, size, mode="edge")
        return out
    if method == PADDING_CYCLIC:
        return np.pad(img, size, mode="wrap")
    raise ValueError(f"unsupported padding method: {method}")


def convolve2d(image, kernel, padding: int = PADDING_DUPLICATE):
    """util.Convolution.convolve2D -- 2D convolution with a flipped kernel.

    Output pixel (x, y) = sum over (u, v) of
    ``image[x - u, y - v] * kernel[v + kh//2, u + kw//2]``, evaluated on the
    padded image at offset ``padsize = ceil(max(kw, kh) / 2)`` -- the exact
    index convention of the Java loop, including its even-kernel centre rule.
    """
    img = np.asarray(image, float)
    k = np.asarray(kernel, float)
    if k.ndim != 2:
        raise ValueError("convolve2d expects a 2D kernel")
    kh, kw = k.shape
    ih, iw = img.shape
    padsize = int(np.ceil(max(kw, kh) / 2.0))
    padded = add_border(img, padsize, padding)
    uc, vc = kw // 2, kh // 2
    out = np.zeros((ih, iw))
    i = 0
    for v in range(-vc, kh - vc):
        for u in range(-uc, kw - uc):
            weight = k.flat[i]
            i += 1
            if weight != 0.0:
                # padded[y - v, x - u] for the whole output window at once
                out += weight * padded[padsize - v:padsize - v + ih,
                                       padsize - u:padsize - u + iw]
    return out


def convolve1d(image, kernel, axis: int, padding: int = PADDING_DUPLICATE):
    """One pass of a separable kernel (Java convolves kernel_y then kernel_x).

    This is the 1D special case of the Java loop: the kernel taps run along
    ``axis`` only, with the same padsize and centre conventions.
    """
    img = np.asarray(image, float)
    k = np.asarray(kernel, float).ravel()
    n = k.shape[0]
    padsize = int(np.ceil(n / 2.0))
    c = n // 2
    padded = add_border(img, padsize, padding)
    h, w = img.shape
    out = np.zeros_like(img)
    for u in range(-c, n - c):
        weight = k[u + c]
        if weight == 0.0:
            continue
        span = slice(padsize - u, padsize - u + (h if axis == 0 else w))
        other = slice(padsize, padsize + (w if axis == 0 else h))
        window = padded[span, other] if axis == 0 else padded[other, span]
        out += weight * window
    return out


def convolve_separable(image, kernel_y, kernel_x,
                       padding: int = PADDING_DUPLICATE):
    """ConvolutionFilter's two-pass separable convolution (y first, then x)."""
    return convolve1d(convolve1d(image, kernel_y, 0, padding),
                      kernel_x, 1, padding)
