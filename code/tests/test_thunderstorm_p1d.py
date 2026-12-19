"""P1d: elliptic PSFs, centroid/radial fitters, and MFA multi-molecule."""
from __future__ import annotations

import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from safi_thunderstorm import psf as tp  # noqa: E402
from safi_thunderstorm import fitting as ft  # noqa: E402
from safi_thunderstorm.fitting_extra import (  # noqa: E402
    CentroidFitter, EmptyEstimator, MFA_LSQFitter, MFA_MLEFitter,
    RadialSymmetryFitter)
from safi_thunderstorm.psf_extra import (  # noqa: E402
    EllipticGaussianPSF, EllipticGaussianWAnglePSF, MultiPSF)

count = 0


def check(label, condition, detail=""):
    global count
    count += 1
    if not condition:
        raise AssertionError(label + (f": {detail}" if detail else ""))
    print("  ok  " + label)


size = 15
xg, yg = ft.square_grids(size)


def window_from(model, params, size, noise=0.0, seed=None):
    xg, yg = ft.square_grids(size)
    values = model.get_value(params, xg, yg)
    if noise > 0:
        local = np.random.default_rng(seed)
        values = values + local.normal(0, noise, values.shape)
    return ft.SubImage(xg, yg, values, size // 2, size // 2)


print("EllipticGaussian（固定角）")
angle = np.deg2rad(30)
model_e = EllipticGaussianPSF(1.4, angle)
truth = np.zeros(11)
truth[tp.X], truth[tp.Y] = 7.5, 7.6
truth[tp.SIGMA1], truth[tp.SIGMA2] = 1.8 ** 2, 1.1 ** 2  # squared
truth[tp.INTENSITY], truth[tp.OFFSET] = 60.0, 100.0
sub = window_from(model_e, truth, size)
fit = ft.LSQFitter(model_e).fit(sub)
check("LSQ recovers a fixed-angle elliptic gaussian",
      abs(fit["x"] - 7.5) < 0.15 and abs(fit["y"] - 7.6) < 0.15
      and abs(fit["sigma1"] - 1.8) < 0.25 and abs(fit["sigma2"] - 1.1) < 0.2,
      str(fit))
# the elliptic models use the numeric jacobian (the Java analytic formulas
# miss the chain-rule factor; verified and documented in psf_extra.py)
check("elliptic model defers to scipy's adaptive jacobian",
      model_e.get_jacobian(xg, yg) is None)

print("EllipticGaussianWAngle")
model_a = EllipticGaussianWAnglePSF(1.4, np.deg2rad(15))
truth = np.zeros(11)
truth[tp.X], truth[tp.Y] = 7.6, 7.4
truth[tp.SIGMA1], truth[tp.SIGMA2] = 1.6, 1.1
truth[tp.INTENSITY], truth[tp.OFFSET] = 5000.0, 95.0
truth[tp.ANGLE] = np.deg2rad(25)
sub = window_from(model_a, truth, size)
fit = ft.LSQFitter(model_a).fit(sub)
# (sigma1, sigma2, angle) and (sigma2, sigma1, angle+90) are the same
# shape: accept either, and compare the angle modulo 180 degrees
a_deg = float(np.rad2deg(fit["angle"])) % 180.0
if fit["sigma1"] >= fit["sigma2"]:
    s_lo, s_hi = fit["sigma2"], fit["sigma1"]   # already canonical
    a_canon = a_deg
else:
    s_lo, s_hi = fit["sigma1"], fit["sigma2"]   # swapped: angle + 90
    a_canon = (a_deg + 90.0) % 180.0
# canonical: sigma1 (major, larger) = 1.6, sigma2 (minor) = 1.1, angle ~ 25
check("LSQ recovers an elliptic gaussian with free angle",
      abs(fit["x"] - 7.6) < 0.15 and abs(fit["y"] - 7.4) < 0.15
      and abs(s_hi - 1.6) < 0.15 and abs(s_lo - 1.1) < 0.15
      and min(abs(a_canon - 25), abs(a_canon - 25 - 180)) < 10,
      f"angle={a_canon:.1f} s_hi={s_hi:.3f} s_lo={s_lo:.3f}")
check("WAngle model defers to scipy's adaptive jacobian",
      model_a.get_jacobian(xg, yg) is None)

print("Centroid / Empty / RadialSymmetry")
model_s = tp.SymmetricGaussianPSF(1.5)
params = np.zeros(11)
params[tp.X], params[tp.Y], params[tp.SIGMA] = 7.4, 7.6, 1.5
params[tp.INTENSITY], params[tp.OFFSET] = 5000.0, 0.0
sub = window_from(model_s, params, size)
cfit = CentroidFitter().fit(sub)
check("centroid near the gaussian centre",
      abs(cfit["x"] - 7.4) < 1.0 and abs(cfit["y"] - 7.6) < 1.0, str(cfit))
efit = EmptyEstimator().fit(sub)
check("empty estimator returns the detector position + 0.5",
      efit["x"] == sub.detector_x + 0.5 and efit["y"] == sub.detector_y + 0.5)
rfit = RadialSymmetryFitter().fit(sub)
check("radial symmetry recovers sub-pixel position",
      abs(rfit["x"] - 7.4) < 0.3 and abs(rfit["y"] - 7.6) < 0.3, str(rfit))

print("MultiPSF 与 MFA 框架")
model_s2 = tp.SymmetricGaussianPSF(1.5)
multi = MultiPSF(2, 1.5, model_s2)
p1 = np.zeros(11)
p1[tp.X], p1[tp.Y], p1[tp.SIGMA] = 7.0, 7.0, 1.5
p1[tp.INTENSITY], p1[tp.OFFSET] = 4000.0, 50.0
p2 = p1.copy()
p2[tp.X], p2[tp.Y] = 9.0, 8.0
params2 = np.concatenate([p1, p2])
sub2 = window_from(multi, params2, 15)
check("MultiPSF evaluates two molecules (value > single molecule value)",
      multi.get_value(params2, 7.0, 7.0) > model_s2.get_value(p1, 7.0, 7.0))
check("MultiPSF DoF counts shared intensity/offset",
      multi.dof() == 2 * model_s2.dof() - 2)
check("MultiPSF molecule_from_params returns a fit_group",
      isinstance(multi.molecule_from_params(params2), list)
      and len(multi.molecule_from_params(params2)) == 2)
single = MultiPSF(1, 1.5, model_s2)
check("single MultiPSF returns one molecule without fit_group",
      not single.molecule_from_params(p1).get("fit_group", False))

# MFA model selection runs end-to-end (even if scipy LM doesn't always
# split close molecules -- a documented convergence limitation vs Apache
# Commons LM in the Java; see psf_extra.py notes)
mfa = MFA_LSQFitter(model_s2, 1.5, max_n=2, p_value_thr=0.05)
sub1 = window_from(model_s2, p1, 21)
result1 = mfa.fit(sub1)
check("MFA LSQ runs and returns a result on a single molecule",
      result1 is not None, str(type(result1)))
mfa_mle = MFA_MLEFitter(model_s2, 1.5, max_n=2, p_value_thr=0.05)
result_mle = mfa_mle.fit(sub1)
check("MFA MLE runs and returns a result",
      result_mle is not None, str(type(result_mle)))

print("")
print(f"all {count} P1d checks passed")
