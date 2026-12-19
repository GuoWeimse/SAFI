"""filters.* from ThunderSTORM v1.3: the full Run-Analysis filter family.

Every filter follows the Java contract: ``filter_image(image)`` returns the
filtered image, ``export_variables()`` returns the named planes the threshold
formulas can reference (``I``, ``F``, ``F1``, ``F2``, ``G1`` ...). Defaults
are the v1.3 UI defaults (e.g. the compound wavelet UI builds its sample count
as ``2*ceil(order*scale/2)-1``, which for order 3 / scale 2 is 5).
"""
from __future__ import annotations

import numpy as np

from .convolution import (PADDING_DUPLICATE, PADDING_ZERO, convolve_separable)


# ------------------------------------------------------------------ B-splines
def bspline_blender(order: int, scale: float, samples):
    """util.BSplines.bSplineBlender: cardinal B-spline, centred and normalised.

    ``N(k, t/s + k/2)`` normalised to sum 1, with the exact Java recursion
    (Haar basis at order <= 1, otherwise the Cox-de Boor step over integers).
    """
    def N(k, t):
        if k <= 1:
            return 1.0 if 0.0 <= t < 1.0 else 0.0
        return (t / (k - 1) * N(k - 1, t)
                + (k - t) / (k - 1) * N(k - 1, t - 1))

    samples = np.asarray(samples, float)
    values = np.array([N(int(order), t / float(scale) + order / 2.0)
                       for t in samples])
    total = values.sum()
    return values / total if total != 0 else values


def wavelet_kernel(plane: int, order: int, scale: float, n_samples: int):
    """filters.WaveletFilter.getKernel: the separable B-spline wavelet kernel.

    Plane 1 is the plain spline; higher planes upsample it by ``2**(plane-1)``
    (zeros between the taps).
    """
    samples = np.arange(n_samples) - n_samples // 2
    spline = bspline_blender(order, scale, samples)
    if plane == 1:
        return spline
    step = int(2 ** (plane - 1))
    kernel = np.zeros(step * (n_samples - 1) + 1)
    kernel[::step] = spline
    return kernel


# ------------------------------------------------------------------- kernels
def gaussian_kernel(size: int, sigma: float):
    """GaussianFilter.getKernel: gauss(x, sigma, normalized) samples."""
    centre = size // 2
    x = np.arange(size) - centre
    return np.exp(-0.5 * (x / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


def uniform_kernel(size: int, value: float):
    return np.full(size, float(value))


# ------------------------------------------------------------------- filters
def exported_names(filt):
    """The threshold-variable names this filter exports, without a frame.

    ``export_variables()`` returns planes stored by ``filter_image`` and so
    only exists after one frame has been filtered; callers that rewrite a
    threshold formula *before* the first frame (safi_run's chunk prelude)
    need the names alone. Each class declares them in ``VARIABLES``; the
    fallback keeps unknown third-party filters working like the base class.
    """
    names = getattr(type(filt), "VARIABLES", None)
    return tuple(names) if names else ("I", "F")


class EmptyFilter:
    """No filter: the image passes through untouched."""

    VARIABLES = ("I", "F")

    def filter_image(self, image):
        self.input = np.asarray(image, float)
        return self.input

    def export_variables(self):
        return {"I": self.input, "F": self.input}


class _SeparableConvolutionFilter:
    VARIABLES = ("I", "F")

    def __init__(self, kernel, padding=PADDING_DUPLICATE):
        self.kernel = np.asarray(kernel, float).ravel()
        self.padding = padding

    @property
    def kernel_size(self):
        return self.kernel.shape[0]

    def filter_image(self, image):
        self.input = np.asarray(image, float)
        self.result = convolve_separable(self.input, self.kernel, self.kernel,
                                         self.padding)
        return self.result

    def export_variables(self):
        return {"I": self.input, "F": self.result}


class GaussianFilter(_SeparableConvolutionFilter):
    def __init__(self, size=11, sigma=1.6, padding=PADDING_DUPLICATE):
        super().__init__(gaussian_kernel(int(size), float(sigma)), padding)
        self.size, self.sigma = int(size), float(sigma)

    def export_variables(self):
        return {"I": self.input, "F": self.result}


class UniformFilter(_SeparableConvolutionFilter):
    def __init__(self, size, value, padding=PADDING_DUPLICATE):
        super().__init__(uniform_kernel(int(size), value), padding)
        self.size, self.value = int(size), float(value)


class BoxFilter(UniformFilter):
    """BoxFilter = uniform kernel with value 1/size (not 1/size**2)."""

    def __init__(self, size=3, padding=PADDING_DUPLICATE):
        super().__init__(int(size), 1.0 / int(size), padding)


class LoweredGaussianFilter:
    """Gaussian minus a uniform filter at the kernel's mean height."""

    VARIABLES = ("I", "F")

    def __init__(self, size=11, sigma=1.6, padding=PADDING_DUPLICATE):
        self.g = GaussianFilter(size, sigma, padding)
        self.u = UniformFilter(size, float(np.mean(self.g.kernel)), padding)

    def filter_image(self, image):
        self.input = np.asarray(image, float)
        self.result = self.g.filter_image(self.input) - self.u.filter_image(
            self.input)
        return self.result

    def export_variables(self):
        return {"I": self.input, "F": self.result}


class DifferenceOfGaussiansFilter:
    VARIABLES = ("I", "F", "G1", "G2")

    def __init__(self, size=11, sigma_g1=1.6, sigma_g2=1.0,
                 padding=PADDING_DUPLICATE):
        self.g1 = GaussianFilter(size, sigma_g1, padding)
        self.g2 = GaussianFilter(size, sigma_g2, padding)

    def filter_image(self, image):
        self.input = np.asarray(image, float)
        self.result_g1 = self.g1.filter_image(self.input)
        self.result_g2 = self.g2.filter_image(self.input)
        self.result = self.result_g1 - self.result_g2
        return self.result

    def export_variables(self):
        return {"I": self.input, "F": self.result,
                "G1": self.result_g1, "G2": self.result_g2}


class DifferenceOfBoxFilters:
    VARIABLES = ("I", "F", "B1", "B2")

    def __init__(self, size1=3, size2=6, padding=PADDING_DUPLICATE):
        self.box1 = BoxFilter(size1, padding)
        self.box2 = BoxFilter(size2, padding)

    def filter_image(self, image):
        self.input = np.asarray(image, float)
        self.result_b1 = self.box1.filter_image(self.input)
        self.result_b2 = self.box2.filter_image(self.input)
        self.result = self.result_b1 - self.result_b2
        return self.result

    def export_variables(self):
        return {"I": self.input, "F": self.result,
                "B1": self.result_b1, "B2": self.result_b2}


class MedianFilter:
    """Median in a box or cross neighbourhood, Matlab's even-count averaging."""

    VARIABLES = ("I", "F")

    BOX = 8
    CROSS = 4

    def __init__(self, pattern=BOX, size=3):
        if pattern not in (self.BOX, self.CROSS):
            raise ValueError("pattern must be MedianFilter.BOX or .CROSS")
        self.pattern, self.size = int(pattern), int(size)

    def filter_image(self, image):
        img = np.asarray(image, float)
        self.input = img
        h, w = img.shape
        out = np.zeros((h, w))
        half = self.size // 2
        for y in range(h):
            for x in range(w):
                if self.pattern == self.BOX:
                    x0, x1 = max(0, x - half), min(w, x - half + self.size)
                    y0, y1 = max(0, y - half), min(h, y - half + self.size)
                    items = img[y0:y1, x0:x1].ravel()
                else:
                    # cross = horizontal arm + vertical arm without the centre
                    x0, x1 = max(0, x - half), min(w, x - half + self.size)
                    row = img[y, x0:x1]
                    y0, y1 = max(0, y - half), min(h, y - half + self.size)
                    col = img[y0:y1, x]
                    if y0 <= y < y1:
                        col = np.delete(col, y - y0)
                    items = np.concatenate([row, col])
                items = np.sort(items)
                n = items.shape[0]
                out[y, x] = (items[n // 2] if n % 2 == 1
                             else 0.5 * (items[(n - 1) // 2] + items[n // 2]))
        self.result = out
        return out

    def export_variables(self):
        return {"I": self.input, "F": self.result}


class WaveletFilter(_SeparableConvolutionFilter):
    """One plane of the undecimated B-spline wavelet transform."""

    def __init__(self, plane=1, order=3, scale=2.0, n_samples=5,
                 padding=PADDING_DUPLICATE):
        if plane not in (1, 2, 3):
            raise IndexError("wavelet plane must be 1, 2 or 3")
        super().__init__(wavelet_kernel(plane, order, scale, n_samples),
                         padding)


class CompoundWaveletFilter:
    """filters.CompoundWaveletFilter -- Izeddin-style compound wavelet.

    The input is padded (duplicate) by the plane-2 margin, convolved with the
    plane-1 and plane-2 kernels (zero padding inside, like conv2 in Matlab),
    and the exported planes are::

        F  = V1 - V2        (the detection image, cropped back)
        F1 = I  - V1        (high frequencies -- the threshold image)
        F2 = I  - V2        (low frequencies)
    """

    VARIABLES = ("I", "F", "F1", "F2")


    def __init__(self, order=3, scale=2.0, n_samples=5):
        self.w1 = WaveletFilter(1, order, scale, n_samples, PADDING_ZERO)
        self.w2 = WaveletFilter(2, order, scale, n_samples, PADDING_ZERO)
        self.margin = self.w2.kernel_size // 2
        self.order, self.scale, self.n_samples = int(order), float(scale), int(n_samples)

    def filter_image(self, image):
        img = np.asarray(image, float)
        self.input = img
        h, w = img.shape
        padded = np.pad(img, self.margin, mode="edge")
        v1 = self.w1.filter_image(padded)
        v2 = self.w2.filter_image(v1)
        m = self.margin
        self.result = v1[m:m + h, m:m + w] - v2[m:m + h, m:m + w]
        self.result_f1 = img - v1[m:m + h, m:m + w]
        self.result_f2 = img - v2[m:m + h, m:m + w]
        return self.result

    def export_variables(self):
        return {"I": self.input, "F": self.result, "F1": self.result_f1,
                "F2": self.result_f2}


def ui_compound_wavelet(order=3, scale=2.0):
    """CompoundWaveletFilterUI's construction: n = 2*ceil(order*scale/2) - 1."""
    return CompoundWaveletFilter(order, scale,
                                 2 * int(np.ceil(order * scale / 2.0)) - 1)
