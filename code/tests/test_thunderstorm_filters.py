"""Filters ported from ThunderSTORM v1.3: numeric contracts, not just shapes.

Cross-checks the port against independent implementations (scipy convolution,
box-convolution B-splines) and against the structural identities the Java
code guarantees (F1 = I - V1, constant images filter to zero, kernel sums).
"""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy import signal

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from safi_thunderstorm import filters as tf  # noqa: E402
from safi_thunderstorm.convolution import (  # noqa: E402
    PADDING_DUPLICATE, PADDING_ZERO, convolve1d, convolve2d,
    convolve_separable)

count = 0


def check(label, condition, detail=""):
    global count
    count += 1
    if not condition:
        raise AssertionError(label + (f": {detail}" if detail else ""))
    print("  ok  " + label)


rng = np.random.default_rng(42)
image = rng.normal(100, 5, (40, 48))

print("卷积与填充（对照 scipy 与 Java 语义）")
# zero padding: the Java loop is an ordinary flipped-kernel convolution
k = np.array([[0.0, 1.0, 0.0], [1.0, 2.0, 1.0], [0.0, 1.0, 0.0]])
ours = convolve2d(image, k, PADDING_ZERO)
ref = signal.convolve2d(image, k, mode="same", boundary="fill")
check("2D zero-pad equals scipy same/fill", np.allclose(ours, ref, atol=1e-9),
      f"max {np.abs(ours - ref).max():.3g}")

# duplicate padding (Java replicates the edge value; scipy has no replicate
# boundary, so pre-pad with edge and crop the same-centre window)
ours = convolve2d(image, k, PADDING_DUPLICATE)
ps = int(np.ceil(max(k.shape) / 2.0))
ref = signal.convolve2d(np.pad(image, ps, mode="edge"), k, mode="same")[ps:ps + 40, ps:ps + 48]
check("2D duplicate-pad equals pad-edge + scipy same", np.allclose(ours, ref, atol=1e-9))

# cyclic padding
ours = convolve2d(image, k, 3)
ref = signal.convolve2d(image, k, mode="same", boundary="wrap")
check("2D cyclic-pad equals scipy same/wrap", np.allclose(ours, ref, atol=1e-9))

# separable = full 2D convolution with the outer product (same padding rule)
kf = rng.normal(size=7)
sep = convolve_separable(image, kf, kf, PADDING_DUPLICATE)
ps = 4      # ceil(7/2), the Java padsize for this kernel
padded = np.pad(image, ps, mode="edge")
full = signal.convolve2d(signal.convolve2d(
    padded, kf[:, None], mode="same"), kf[None, :], mode="same")
check("separable two-pass equals outer-product convolution",
      np.allclose(sep, full[ps:ps + 40, ps:ps + 48], atol=1e-9))

# even-length kernel: scipy's same-mode centre differs by half a pixel from
# the Java loop, so the reference here is the Java loop itself, transcribed
ke = np.array([1.0, 2.0, 3.0, 4.0])
even = convolve1d(image, ke, 1, PADDING_ZERO)
padded2 = np.pad(image, 2, mode="constant")      # ceil(4/2) = 2, uc = 2
ref_even = np.zeros_like(image)
for y in range(40):
    for x in range(48):
        acc = 0.0
        for u in range(-2, 2):
            acc += padded2[y + 2, x + 2 - u] * ke[u + 2]
        ref_even[y, x] = acc
check("even-length kernel keeps the Java centre convention",
      np.allclose(even, ref_even, atol=1e-12),
      f"max {np.abs(even - ref_even).max():.3g}")

print("B 样条小波核")
def box_convolved_bspline(order, points, resolution=2000):
    """Independent construction: B_k = Haar box convolved with itself k times.

    The unit-interval indicator is sampled on a fine grid and convolved
    discretely k times; the result is linearly interpolated at ``points``.
    """
    span = order + 2.0
    grid = np.linspace(-span, span, int(2 * span * resolution) + 1)
    step = grid[1] - grid[0]
    indicator = ((grid >= 0.0) & (grid < 1.0)).astype(float)
    values = indicator.copy()
    for _ in range(order - 1):
        values = np.convolve(values, indicator)[::1]
        # np.convolve shrinks the grid alignment: keep centres aligned by
        # trimming symmetrically back to the original grid length
        left = (values.shape[0] - grid.shape[0]) // 2
        values = values[left:left + grid.shape[0]] * 1.0
    # discrete convolution of indicators has amplitude step^-1 per factor
    values = values * step ** (order - 1)
    return np.interp(points, grid, values)


for order in (2, 3, 4):
    for scale in (1.0, 2.0):
        n = 2 * int(np.ceil(order * scale / 2)) - 1
        samples = np.arange(n) - n // 2
        ours = tf.bspline_blender(order, scale, samples)
        raw = box_convolved_bspline(order, samples / scale + order / 2.0)
        manual = raw / raw.sum()
        check(f"B-spline order {order} scale {scale:g} equals boxes convolved",
              np.allclose(ours, manual, atol=5e-4),
              f"max {np.abs(ours - manual).max():.3g}")
        check(f"B-spline order {order} scale {scale:g} sums to 1",
              abs(ours.sum() - 1.0) < 1e-12)

# plane-2 kernel is the plane-1 kernel upsampled by 2
k1 = tf.wavelet_kernel(1, 3, 2.0, 5)
k2 = tf.wavelet_kernel(2, 3, 2.0, 5)
check("plane-2 kernel upsamples plane-1 by 2",
      k2.shape == (9,) and np.allclose(k2[::2], k1) and np.allclose(k2[1::2], 0))

print("复合小波滤波器")
cwf = tf.ui_compound_wavelet()          # UI construction: order 3, scale 2 -> 5
consts = np.full((30, 30), 77.7)
result = cwf.filter_image(consts)
# interior: V1 == V2 == const exactly; the border ring keeps MATLAB conv2
# semantics (the zero padding of the wavelet passes leaks margin pixels),
# which the Java implementation also has -- do not "fix" it
inner = result[8:-8, 8:-8]
check("constant image filters to ~0 in the interior (V1 == V2)",
      np.abs(inner).max() < 1e-9, f"max {np.abs(inner).max():.3g}")
check("exported planes exist",
      set(cwf.export_variables()) == {"I", "F", "F1", "F2"})
cwf.filter_image(image)
var = cwf.export_variables()
check("F = F2 - F1 identity (V1-V2 = (I-V1) - (I-V2))",
      np.allclose(var["F"], var["F2"] - var["F1"], atol=1e-9))
check("margin matches the plane-2 kernel half-width",
      cwf.margin == 4 and cwf.w2.kernel_size == 9)

print("高斯 / 均值 / DoG / DoB / LoweredGaussian / Median / Empty")
gk = tf.gaussian_kernel(11, 1.6)
check("gaussian kernel matches the normalized formula",
      np.allclose(gk, np.exp(-0.5 * ((np.arange(11) - 5) / 1.6) ** 2)
                  / (1.6 * np.sqrt(2 * np.pi))))
check("gaussian kernel is symmetric", np.allclose(gk, gk[::-1]))

gf = tf.GaussianFilter(11, 1.6)
res = gf.filter_image(consts)
# the Java kernel is the continuous Gaussian sampled and NOT renormalised,
# and the separable filter applies it twice, so a constant maps to
# const * sum(kernel)**2 -- the same truncation the Java filter has
total = gf.kernel.sum()
check("gaussian filter maps constants to const * sum(kernel)^2",
      np.abs(res - 77.7 * total ** 2).max() < 1e-9)
check("gaussian kernel sum is within 1e-3 of 1",
      abs(total - 1.0) < 1e-3, f"sum {total:.6f}")

dog = tf.DifferenceOfGaussiansFilter(11, 1.6, 1.0)
res = dog.filter_image(image)
check("DoG = G1 - G2", np.allclose(
    res, dog.result_g1 - dog.result_g2))

dob = tf.DifferenceOfBoxFilters(3, 6)
res = dob.filter_image(consts)
# BoxFilter kernel value is 1/size per pass -> box sum / size^2
check("DoB of a constant is zero (box normalisation 1/size per axis)",
      np.abs(res).max() < 1e-9)

low = tf.LoweredGaussianFilter(11, 1.6)
res = low.filter_image(consts)
check("LoweredGaussian of a constant is ~0",
      abs(res).max() < 1e-6, f"max {np.abs(res).max():.3g}")

med = tf.MedianFilter(tf.MedianFilter.BOX, 3)
salt = image.copy()
salt[10, 10] = 1e6                      # a single spike must vanish
res = med.filter_image(salt)
check("box median removes a single-pixel spike",
      res[10, 10] < 200 and abs(res[10, 10] - np.median(image[9:12, 9:12])) < 1e-12)
# size-2 cross = horizontal arm of 2 (centre included) + vertical arm of 1:
# three items, odd count -> plain median
med_res = tf.MedianFilter(tf.MedianFilter.CROSS, 2).filter_image(image)
items = np.sort([image[10, 9], image[10, 10], image[9, 10]])
check("cross median of the size-2 cross is the middle of three",
      abs(med_res[10, 10] - items[1]) < 1e-12)
# even count: the size-2 BOX at an interior pixel sees a 2x2 window
box_res = tf.MedianFilter(tf.MedianFilter.BOX, 2).filter_image(image)
window = np.sort(image[9:11, 9:11].ravel())
check("box median with even count averages the middle pair",
      abs(box_res[10, 10] - 0.5 * (window[1] + window[2])) < 1e-12)

emp = tf.EmptyFilter()
check("empty filter is the identity", np.array_equal(
    emp.filter_image(image), image))

print(f"\nall {count} thunderstorm filter checks passed")
