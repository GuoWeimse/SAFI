"""MATLAB-compatible defaults, fitter and renderer."""
from __future__ import annotations

import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_config as cfg  # noqa: E402
import safi_fit  # noqa: E402
import safi_recon  # noqa: E402


checks = []


def check(name, condition):
    checks.append((name, bool(condition)))


check("default detector uses MATLAB b-c", cfg.get("mode") == "b-c")
check("default threshold is segmented", cfg.get("use_seg") is True)
check("Python-only ring filter is opt-in", cfg.get("use_ring") is False)
check("MATLAB-disabled ellipticity filter is opt-in", cfg.get("use_ellip") is False)
check("default fitter is MATLAB-compatible", cfg.get("fit_method") == "matlab")
check("default renderer is MATLAB-compatible", cfg.get("recon_mode") == "matlab")

rng = np.random.default_rng(4)
mask_sz = 13
yy, xx = np.mgrid[:mask_sz, :mask_sz]
x0, y0, sx, sy = 6.35, 5.65, 1.25, 1.55
window = 30 + 500 * np.exp(-0.5 * (((xx - x0) / sx) ** 2
                                    + ((yy - y0) / sy) ** 2))
window += rng.normal(0, 1.0, window.shape)
p, cost, ok = safi_fit.fit_batch_method(
    window[None, :, :], np.array([[20, 30]]), mask_sz, method="matlab")
check("MATLAB fitter accepts synthetic spot", ok.tolist() == [True])
check("MATLAB fitter recovers sub-pixel centre",
      abs(p[0, safi_fit.P_X0] - (30 - 6 + x0)) < 0.08
      and abs(p[0, safi_fit.P_Y0] - (20 - 6 + y0)) < 0.08)
check("MATLAB fitter recovers widths",
      abs(p[0, safi_fit.P_SX] - sx) < 0.10
      and abs(p[0, safi_fit.P_SY] - sy) < 0.10)

# Frozen from R2022b running the repository's original
# iQ_autoGaussianSurfML.m on the same noiseless surface (2026-09-16).
clean = 30 + 500 * np.exp(-0.5 * (((xx - x0) / sx) ** 2
                                  + ((yy - y0) / sy) ** 2))
mp, mcost, mok = safi_fit.fit_batch_matlab(
    clean[None, :, :], np.array([[20, 30]]), mask_sz)
matlab_expected = np.array([500.0, 30.0, 30.35, 19.65, 1.25, 1.55])
check("MATLAB R2022b frozen synthetic parameters",
      mok[0] and np.allclose(mp[0], matlab_expected, rtol=0, atol=1e-7)
      and mcost[0] < 1e-12)

batch_rng = np.random.default_rng(2)
# This asymmetric sub-pixel centre caught an incorrectly FFT-ordered kernel:
# the noiseless centre happened to pass while almost every noisy spot diverged.
batch_clean = 30 + 500 * np.exp(-0.5 * (((xx - 6.2) / 1.3) ** 2
                                        + ((yy - 5.8) / 1.5) ** 2))
batch = batch_clean[None, :, :] + batch_rng.normal(0, 2.0,
                                                   (64, mask_sz, mask_sz))
centres = np.tile([20, 30], (len(batch), 1))
bp, _bcost, bok = safi_fit.fit_batch_matlab(batch, centres, mask_sz)
check("MATLAB fitter remains stable for a noisy batch",
      bok.sum() >= 60
      and abs(np.median(bp[bok, safi_fit.P_X0]) - 30.2) < 0.05
      and abs(np.median(bp[bok, safi_fit.P_Y0]) - 19.8) < 0.05)

# std_b is the residual on the window's own grid. With the fitted centre 0.8 px
# right of and 0.7 px above the peak pixel the window was cut around, the old
# round(x0)-centred model sat one pixel off the data: on this noiseless spot it
# reported a std_b of 39.5 counts instead of ~0 (rz50, real events: +11 %).
off = 30 + 500 * np.exp(-0.5 * (((xx - 6.8) / 1.3) ** 2
                                + ((yy - 5.3) / 1.5) ** 2))
op, ocost, ook = safi_fit.fit_batch_matlab(off[None, :, :],
                                           np.array([[20, 30]]), mask_sz)
od = safi_fit.derived(op, ocost, off[None, :, :], mask_sz, 106.4,
                      np.array([[20, 30]]))
check("fit 0.8 px off the peak pixel: centre recovered",
      ook[0] and abs(op[0, safi_fit.P_X0] - 30.8) < 1e-6
      and abs(op[0, safi_fit.P_Y0] - 19.3) < 1e-6)
check("std_b uses the window's grid (noiseless spot: ~0, not 39.5)",
      od["std_b"][0] < 1e-6)
check("intensity is the model summed over the window",
      abs(od["intensity"][0] - (off - 30).sum()) < 1e-3)

x = np.array([100.0, 200.0, 300.0])
y = np.array([100.0, 200.0, 300.0])
extent = (0.0, 0.0, 500.0, 500.0)
one, info = safi_recon.reconstruct(
    x, y, np.array([10.0, 20.0, 30.0]), px_nm=10.0,
    mode="matlab", extent=extent)
two, _ = safi_recon.reconstruct(
    x, y, np.array([100.0, 200.0, 300.0]), px_nm=10.0,
    mode="matlab", extent=extent)
check("MATLAB renderer uses fixed rather than per-event width",
      np.array_equal(one, two))
check("MATLAB renderer reports its mode", info["mode"] == "matlab")

bad = sum(not ok for _, ok in checks)
for name, ok in checks:
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
print(f"\n{len(checks) - bad}/{len(checks)} passed")
sys.exit(1 if bad else 0)
