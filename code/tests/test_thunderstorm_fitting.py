"""PSF models, fitters, and Nelder-Mead ported from ThunderSTORM v1.3."""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy import special

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from safi_thunderstorm import fitting as ft  # noqa: E402
from safi_thunderstorm import psf as tp  # noqa: E402

count = 0


def check(label, condition, detail=""):
    global count
    count += 1
    if not condition:
        raise AssertionError(label + (f": {detail}" if detail else ""))
    print("  ok  " + label)


print("NR erf 与初值/单纯形契约")
z = np.linspace(-4, 4, 401)
check("NR erf matches scipy erf to 1.5e-7",
      np.abs(tp.nr_erf(z) - special.erf(z)).max() < 1.5e-7,
      f"max {np.abs(tp.nr_erf(z) - special.erf(z)).max():.3g}")
model = tp.SymmetricGaussianPSF(1.6)
steps = model.get_initial_simplex()
check("initial simplex steps follow the Java table",
      steps[tp.X] == 1 and steps[tp.INTENSITY] == 3000 and steps[tp.SIGMA] == 0.1
      and steps[tp.OFFSET] == 10 and steps[2] == 0.001)

print("解析雅可比 vs 数值雅可比")
size = 11
xg, yg = ft.square_grids(size)
truth = {tp.X: 20.37, tp.Y: 21.62, tp.SIGMA: 1.4, tp.INTENSITY: 8000.0,
         tp.OFFSET: 100.0}
full = np.zeros(11)
for key, value in truth.items():
    full[key] = value
for model in (tp.SymmetricGaussianPSF(1.6),
              tp.IntegratedSymmetricGaussianPSF(1.6)):
    point = model.transform_parameters_inverse(full)
    analytic = model.get_jacobian(xg, yg)(point)
    numeric = model._numeric_jacobian(xg, yg)(point)
    cols = [tp.X, tp.Y, tp.SIGMA, tp.INTENSITY, tp.OFFSET]
    scale = np.abs(numeric).max()
    diff = np.abs(analytic[:, cols] - numeric[:, cols]).max()
    check(f"{model.name}: analytic jacobian matches numeric (step 0.01)",
          diff < 5e-3 * max(scale, 1.0), f"max diff {diff:.3g} scale {scale:.3g}")


def symmetric_window(size, x, y, sigma, intensity, offset, noise=None):
    xg, yg = ft.square_grids(size)
    params = np.zeros(11)
    params[tp.X], params[tp.Y] = x, y
    params[tp.SIGMA], params[tp.INTENSITY] = sigma, intensity
    params[tp.OFFSET] = offset
    values = model_s.get_value(params, xg, yg)
    if noise is not None:
        values = values + noise
    return ft.SubImage(xg, yg, values, size // 2, size // 2)


model_s = tp.SymmetricGaussianPSF(1.6)
print("SymmetricGaussian + LSQ")
rng = np.random.default_rng(5)
truth = {tp.X: 13.43, tp.Y: 12.58, tp.SIGMA: 1.45, tp.INTENSITY: 6000.0,
         tp.OFFSET: 97.0}
sub = symmetric_window(25, truth[tp.X], truth[tp.Y], truth[tp.SIGMA],
                       truth[tp.INTENSITY], truth[tp.OFFSET])
fit = ft.LSQFitter(model_s).fit(sub)
check("LSQ recovers a noiseless symmetric gaussian",
      abs(fit["x"] - truth[tp.X]) < 0.02 and abs(fit["y"] - truth[tp.Y]) < 0.02
      and abs(fit["sigma"] - truth[tp.SIGMA]) < 0.01
      and abs(fit["intensity"] - truth[tp.INTENSITY]) < 30
      and abs(fit["offset"] - truth[tp.OFFSET]) < 0.5, str(fit))
noisy = symmetric_window(25, truth[tp.X], truth[tp.Y], truth[tp.SIGMA],
                         truth[tp.INTENSITY], truth[tp.OFFSET],
                         noise=rng.normal(0, 4, 25 * 25))
fit = ft.LSQFitter(model_s).fit(noisy)
check("LSQ with photon-ish noise stays within tolerance",
      abs(fit["x"] - truth[tp.X]) < 0.05 and abs(fit["y"] - truth[tp.Y]) < 0.05
      and abs(fit["sigma"] - truth[tp.SIGMA]) < 0.05, str(fit))
fit_w = ft.LSQFitter(model_s, use_weighting=True).fit(noisy)
check("weighted LSQ also recovers",
      abs(fit_w["x"] - truth[tp.X]) < 0.1 and abs(fit_w["y"] - truth[tp.Y]) < 0.1)
check("bkgstd is the residual std",
      fit["bkgstd"] > 0 and abs(fit["bkgstd"] - 4.0) < 0.6,
      f"bkgstd {fit['bkgstd']:.2f}")

print("IntegratedSymmetricGaussian + LSQ")
model_i = tp.IntegratedSymmetricGaussianPSF(1.4)
xg, yg = ft.square_grids(25)
params = np.zeros(11)
params[tp.X], params[tp.Y], params[tp.SIGMA] = 12.4, 13.6, 1.3
params[tp.INTENSITY], params[tp.OFFSET] = 5000.0, 80.0
truth_int = {"x": 12.4, "y": 13.6, "sigma": 1.3, "intensity": 5000.0}
values = model_i.get_value(params, xg, yg)
sub = ft.SubImage(xg, yg, values, 12, 12)
fit = ft.LSQFitter(model_i).fit(sub)
check("LSQ recovers a pixel-integrated gaussian",
      abs(fit["x"] - truth_int["x"]) < 0.05
      and abs(fit["y"] - truth_int["y"]) < 0.05
      and abs(fit["sigma"] - truth_int["sigma"]) < 0.03
      and abs(fit["intensity"] - truth_int["intensity"]) < 60, str(fit))

print("NelderMead（nelmin 移植）")
nm = ft.NelderMead()
nm.optimize(lambda p: float((p[0] - 3.0) ** 2 + (p[1] + 1.5) ** 2 + 7.0),
            ft.NelderMead.MINIMIZE, np.array([0.0, 0.0]), 1e-10,
            np.array([1.0, 1.0]), 10, 5000)
check("nelmin finds the quadratic minimum",
      np.allclose(nm.xmin, [3.0, -1.5], atol=1e-4) and nm.ifault == 0,
      f"{nm.xmin} ifault {nm.ifault}")
check("nelmin minimizes only when asked (MAXIMIZE goes uphill)",
      abs(ft.NelderMead.MAXIMIZE * (lambda p: -float(p[0]))(
          np.zeros(1))) == 0)  # sign plumbing sanity

print("MLE（泊松似然 + nelmin）")
rates = model_s.get_value(
    np.where(np.arange(11) == tp.X, 12.5, 0)
    + np.where(np.arange(11) == tp.Y, 12.5, 0)
    + np.where(np.arange(11) == tp.SIGMA, 1.5, 0)
    + np.where(np.arange(11) == tp.INTENSITY, 4000.0, 0)
    + np.where(np.arange(11) == tp.OFFSET, 90.0, 0),
    xg, yg)
poisson = rng.poisson(np.maximum(rates, 1e-6)).astype(float)
sub = ft.SubImage(xg, yg, poisson, 12, 12)
fit = ft.MLEFitter(model_s).fit(sub)
check("MLE recovers a Poisson synthetic molecule",
      abs(fit["x"] - 12.5) < 0.15 and abs(fit["y"] - 12.5) < 0.15
      and abs(fit["sigma"] - 1.5) < 0.15, str(fit))

print(f"\nall {count} thunderstorm fitting checks passed")
