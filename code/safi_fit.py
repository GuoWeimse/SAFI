"""Batched 2D Gaussian fitting.

Both the MATLAB-compatible matched-filter initialisation and the original
lighter Python initialisation share one batched Levenberg-Marquardt refinement.
Every spot in a frame has the same model and window size, so each iteration is
a batched 6x6 solve instead of one scipy optimiser invocation per spot.

Model, matching iQ_autoGaussianSurfML: z = amp*exp(-((x-x0)^2/2sx^2 +
(y-y0)^2/2sy^2)) + offset. Axis-aligned, six free parameters, no rotation.
"""

from __future__ import annotations

import numpy as np

from safi_lazy import lazy

ndimage = lazy("scipy.ndimage")       # imported on first use (D-071)

import safi_config as cfg

P_AMP, P_OFF, P_X0, P_Y0, P_SX, P_SY = range(6)


def _model_and_jac(p, x, y):
    """Model and Jacobian for a batch of spots. p (N,6), x/y (N,M)."""
    amp = p[:, P_AMP, None]
    off = p[:, P_OFF, None]
    dx = x - p[:, P_X0, None]
    dy = y - p[:, P_Y0, None]
    sx = p[:, P_SX, None]
    sy = p[:, P_SY, None]

    e = np.exp(-0.5 * ((dx / sx) ** 2 + (dy / sy) ** 2))
    model = amp * e + off
    ae = amp * e

    jac = np.empty(x.shape + (6,))
    jac[:, :, P_AMP] = e
    jac[:, :, P_OFF] = 1.0
    jac[:, :, P_X0] = ae * dx / sx ** 2
    jac[:, :, P_Y0] = ae * dy / sy ** 2
    jac[:, :, P_SX] = ae * dx ** 2 / sx ** 3
    jac[:, :, P_SY] = ae * dy ** 2 / sy ** 3
    return model, jac


def _refine(windows, x, y, p, lo, hi, max_iter, tol):
    """Shared bounded batched least-squares refinement."""
    n = len(windows)
    z = windows.reshape(n, -1).astype(np.float64)
    model, _ = _model_and_jac(p, x, y)
    cost = np.sum((model - z) ** 2, axis=1)
    lam = np.full(n, 1e-3)
    eye = np.eye(6)
    alive = np.ones(n, bool)

    for _ in range(max_iter):
        if not alive.any():
            break
        idx = np.flatnonzero(alive)
        pi, xi, yi, zi = p[idx], x[idx], y[idx], z[idx]
        model, jac = _model_and_jac(pi, xi, yi)
        resid = zi - model

        jtj = np.einsum("nmi,nmj->nij", jac, jac)
        jtr = np.einsum("nmi,nm->ni", jac, resid)
        diag = np.diagonal(jtj, axis1=1, axis2=2)[:, :, None]
        damped = jtj + lam[idx, None, None] * (eye * diag + 1e-12 * eye)
        try:
            step = np.linalg.solve(damped, jtr[..., None])[..., 0]
        except np.linalg.LinAlgError:
            step = np.zeros_like(pi)

        trial = np.clip(pi + step, lo[idx], hi[idx])
        tmodel, _ = _model_and_jac(trial, xi, yi)
        tcost = np.sum((tmodel - zi) ** 2, axis=1)

        better = tcost < cost[idx]
        gi = idx[better]
        converged = np.zeros(len(idx), bool)
        converged[better] = ((cost[gi] - tcost[better])
                             <= tol * np.maximum(cost[gi], 1e-12))
        p[gi] = trial[better]
        cost[gi] = tcost[better]
        lam[gi] = np.maximum(lam[gi] * 0.3, 1e-9)
        rejected = idx[~better]
        lam[rejected] = np.minimum(lam[rejected] * 8.0, 1e8)

        alive[gi[converged[better]]] = False
        alive[rejected[lam[rejected] >= 1e8]] = False

    ok = (np.isfinite(cost) & np.isfinite(p).all(axis=1)
          & (p[:, P_AMP] > 0)
          & (p[:, P_SX] > lo[:, P_SX] * 1.01) & (p[:, P_SX] < hi[:, P_SX] * 0.99)
          & (p[:, P_SY] > lo[:, P_SY] * 1.01) & (p[:, P_SY] < hi[:, P_SY] * 0.99))
    return p, cost, ok


def _coordinates(centres, mask_sz):
    half = mask_sz // 2
    gy, gx = np.mgrid[-half:half + 1, -half:half + 1]
    x = gx.ravel()[None, :] + centres[:, 1, None].astype(float)
    y = gy.ravel()[None, :] + centres[:, 0, None].astype(float)
    return x, y


def fit_batch(windows: np.ndarray, centres: np.ndarray, mask_sz: int,
              max_iter: int = 15, tol: float = 1e-7):
    # 15 rather than 40: on real spots the extra iterations move the fitted
    # centre by a median 0.003 px (~0.9 nm), against a localisation uncertainty
    # of ~45 nm, while costing 1.8x the time. Raise it if you need bit-identical
    # agreement with a fully converged run.
    """Fit one Gaussian per window.

    ``windows`` is (N, mask_sz, mask_sz); ``centres`` is (N, 2) integer (row, col)
    giving where each window sits in the image. Returns (params, cost, ok) with
    params in absolute image pixel coordinates.
    """
    n = len(windows)
    if n == 0:
        return np.empty((0, 6)), np.empty(0), np.zeros(0, bool)

    half = mask_sz // 2
    x, y = _coordinates(centres, mask_sz)
    z = windows.reshape(n, -1).astype(np.float64)

    off0 = np.median(z, axis=1)
    amp0 = z.max(axis=1) - off0
    p = np.empty((n, 6))
    p[:, P_AMP] = np.maximum(amp0, 1e-3)
    p[:, P_OFF] = off0
    p[:, P_X0] = centres[:, 1]
    p[:, P_Y0] = centres[:, 0]
    p[:, P_SX] = p[:, P_SY] = 1.0

    lo = np.empty_like(p)
    hi = np.empty_like(p)
    lo[:, P_AMP], hi[:, P_AMP] = 0.0, np.inf
    lo[:, P_OFF], hi[:, P_OFF] = -np.inf, np.inf
    lo[:, P_X0], hi[:, P_X0] = centres[:, 1] - half, centres[:, 1] + half
    lo[:, P_Y0], hi[:, P_Y0] = centres[:, 0] - half, centres[:, 0] + half
    lo[:, P_SX], hi[:, P_SX] = 0.15, float(mask_sz)
    lo[:, P_SY], hi[:, P_SY] = 0.15, float(mask_sz)

    return _refine(windows, x, y, p, lo, hi, max_iter, tol)


def _matlab_reflectconv(a, f, axis):
    """``reflectconv`` from iQ_autoGaussianSurfML.m, transcribed.

    MATLAB mirrors the signal on both sides, zero-pads the FFT-order kernel to
    the same length and multiplies in the frequency domain::

        A = ifft(fft([A(end:-1:1,:);A;A(end:-1:1,:)])
                 .* fft([f(1:floor(end/2)); zeros(2*n,1); f(floor(end/2)+1:end)]))
        A = A(n+1 : 2*n, :)

    Written out with an explicit FFT rather than a spatial convolution because
    the interesting part is *where* the kernel's taps land: the array carries
    g(6) at offset -7 as well as -6 and nothing at +6, so it is not a centred
    kernel. Reproducing that through convolve1d's origin conventions would be
    a guess; here it is the source.

    Note that the mirrored copies either side then contribute back, and for a
    centred feature the response comes out symmetric after all -- which is why
    switching kernels changes no measurable result. See
    tests/test_matlab_detect_compat.py.
    """
    n = a.shape[axis]
    rev = np.flip(a, axis=axis)
    padded = np.concatenate([rev, a, rev], axis=axis)
    kern = np.concatenate([f[:n // 2], np.zeros(2 * n), f[n // 2:]])
    shape = [1] * padded.ndim
    shape[axis] = 3 * n
    # fft of the kernel too -- MATLAB multiplies two spectra, not a spectrum
    # by a spatial kernel
    spec = np.fft.fft(padded, axis=axis) * np.fft.fft(kern).reshape(shape)
    out = np.fft.ifft(spec, axis=axis).real
    return np.take(out, np.arange(n, 2 * n), axis=axis)


def fit_batch_matlab(windows: np.ndarray, centres: np.ndarray, mask_sz: int,
                     max_iter: int = None, tol: float = None, kernel=None,
                     sigma_step: float = None, sigma_range: float = None):
    """Python equivalent of ``iQ_autoGaussianSurfML``.

    It uses the MATLAB routine's exhaustive isotropic-sigma/matched-filter
    initialisation, linear amplitude/background solve and bounded six-parameter
    Gaussian refinement.  Refinement stays batched so the compatibility path
    does not give up the Python port's main speed advantage.

    ``kernel`` selects the matched filter that seeds each fit: "symmetric"
    (a centred Gaussian, what this port has always used) or "matlab"
    (reflectconv, transcribed). None reads ``fit_kernel`` from the config,
    which ships as "symmetric". Measured on 99 real frames the two give the
    same events and the same fit statistics, so this is a strictness knob
    rather than a correction.

    ``max_iter`` / ``tol`` / ``sigma_step`` / ``sigma_range`` are the MATLAB
    routine's underlying constants (optimset MaxIter, the refinement
    tolerance, the log-spaced sigma scan step and a multiplier on MATLAB's
    min/max sigma bounds). None reads them from the config; the defaults are
    the MATLAB source's own values, so untouched settings change nothing.
    """
    n = len(windows)
    if n == 0:
        return np.empty((0, 6)), np.empty(0), np.zeros(0, bool)
    if windows.shape[1:] != (mask_sz, mask_sz):
        raise ValueError("windows must match mask_sz")
    if max_iter is None:
        max_iter = int(cfg.get("fit_max_iter", 100))
    if tol is None:
        tol = float(cfg.get("fit_tol", 1e-7))
    if sigma_step is None:
        sigma_step = float(cfg.get("fit_sigma_step", 0.3))
    if sigma_range is None:
        sigma_range = float(cfg.get("fit_sigma_range", 1.0))

    half = mask_sz // 2
    z = windows.astype(np.float64)
    flat = z.reshape(n, -1)
    rg = float(mask_sz - 1)
    min_sigma = rg / np.sqrt(mask_sz * mask_sz) / 5.0 * sigma_range
    max_sigma = rg * sigma_range
    sigmas = np.exp(np.arange(np.log(min_sigma),
                              np.log(max_sigma) + 1e-12, sigma_step))
    if kernel is None:
        kernel = cfg.get("fit_kernel")
    # ``reflectconv`` receives the kernel in FFT order in MATLAB, then rebuilds
    # a filter that is asymmetric by one sample (see _matlab_reflectconv).
    # scipy's spatial convolution needs the conventional centred order, which
    # is also the correct filter; passing FFT order to it would shift the peak
    # for some sub-pixel centres and can send the refinement to an image edge.
    kernel_axis = np.arange(-half, half + 1, dtype=float)
    # rgx = [0:sz/2, -ceil(sz/2)+1:-1] -- the FFT-order axis MATLAB builds
    fft_axis = np.concatenate([np.arange(0, mask_sz // 2 + 1, dtype=float),
                               np.arange(-(mask_sz // 2), 0, dtype=float)])
    gy, gx = np.mgrid[-half:half + 1, -half:half + 1]
    sum_z = flat.sum(axis=1)
    best_cost = np.full(n, np.inf)
    best = np.zeros((n, 6), float)

    for sigma in sigmas:
        # The denominator deliberately follows the MATLAB source exactly:
        # exp(-r^2 / (2*sigma)), not exp(-r^2 / (2*sigma^2)).
        if kernel == "matlab":
            filt = np.exp(-(fft_axis ** 2) / (2.0 * sigma))
            response = _matlab_reflectconv(z, filt, axis=1)
            response = _matlab_reflectconv(response, filt, axis=2)
        else:
            filt = np.exp(-(kernel_axis ** 2) / (2.0 * sigma))
            response = ndimage.convolve1d(z, filt, axis=1, mode="reflect")
            response = ndimage.convolve1d(response, filt, axis=2,
                                          mode="reflect")
        pos = response.reshape(n, -1).argmax(axis=1)
        row, col = np.divmod(pos, mask_sz)
        dx = gx[None, :, :] - (col - half)[:, None, None]
        dy = gy[None, :, :] - (row - half)[:, None, None]
        g = np.exp(-0.5 * (dx * dx + dy * dy) / (sigma * sigma)).reshape(n, -1)
        sum_g = g.sum(axis=1)
        sum_g2 = np.sum(g * g, axis=1)
        sum_gz = np.sum(g * flat, axis=1)
        denom = mask_sz * mask_sz * sum_g2 - sum_g * sum_g
        amp = np.divide(mask_sz * mask_sz * sum_gz - sum_g * sum_z, denom,
                        out=np.zeros(n), where=np.abs(denom) > 1e-15)
        off = (sum_z - amp * sum_g) / (mask_sz * mask_sz)
        cost = np.sum((flat - amp[:, None] * g - off[:, None]) ** 2, axis=1)
        take = cost < best_cost
        best_cost[take] = cost[take]
        best[take, P_AMP] = amp[take]
        best[take, P_OFF] = off[take]
        best[take, P_X0] = centres[take, 1] + col[take] - half
        best[take, P_Y0] = centres[take, 0] + row[take] - half
        best[take, P_SX] = sigma
        best[take, P_SY] = sigma

    lo = np.empty_like(best)
    hi = np.empty_like(best)
    lo[:, P_AMP], hi[:, P_AMP] = -np.inf, np.inf
    lo[:, P_OFF], hi[:, P_OFF] = -np.inf, np.inf
    lo[:, P_X0], hi[:, P_X0] = centres[:, 1] - half, centres[:, 1] + half
    lo[:, P_Y0], hi[:, P_Y0] = centres[:, 0] - half, centres[:, 0] + half
    lo[:, P_SX] = lo[:, P_SY] = min_sigma / 100.0
    hi[:, P_SX] = hi[:, P_SY] = max_sigma + 1.0
    x, y = _coordinates(centres, mask_sz)
    return _refine(windows, x, y, best, lo, hi, max_iter, tol)


def fit_batch_method(windows, centres, mask_sz, method="matlab", kernel=None,
                     max_iter=None, tol=None, sigma_step=None,
                     sigma_range=None):
    """Select the MATLAB-compatible or original fast fitter."""
    if method == "matlab":
        return fit_batch_matlab(windows, centres, mask_sz, kernel=kernel,
                                max_iter=max_iter, tol=tol,
                                sigma_step=sigma_step,
                                sigma_range=sigma_range)
    if method == "fast":
        return fit_batch(windows, centres, mask_sz)
    raise ValueError(f"unknown fit method: {method}")


def derived(p, cost, windows, mask_sz, pixel_nm, centres):
    """Turn fit parameters into the reported quantities.

    ``centres`` is the (row, col) pixel each window is cut around -- the same
    array the fit was given. The model is evaluated on that grid, as
    iQ_autoGaussianSurfML evaluates G on the window's own xi/yi. It used to
    be placed around round(x0) instead, which is a different pixel whenever
    the fitted centre sits 0.5 px or more from the peak pixel: the model then
    lay one pixel off the data, the residual was overstated, and std_b -- and
    every localisation error computed from it -- came out high (rz50, real
    events: +11 % for fits 0.5-1 px off the peak, +7.5 % beyond; exact below).
    The intensity, the model summed over the window, moved with it: centred,
    the spot lost less of its tail to the window edge than it really does, so
    those fits read brighter (rz50: 30,626 of 1,509,777 detections, the
    lowest 1 % by a third); they are closer to s1's now too.
    """
    n = len(p)
    z = windows.reshape(n, -1).astype(np.float64)
    half = mask_sz // 2
    gy, gx = np.mgrid[-half:half + 1, -half:half + 1]

    centres = np.asarray(centres, float).reshape(n, 2)
    dx = gx.ravel()[None, :]
    dy = gy.ravel()[None, :]
    xc = (p[:, P_X0] - centres[:, 1])[:, None]
    yc = (p[:, P_Y0] - centres[:, 0])[:, None]
    e = np.exp(-0.5 * (((dx - xc) / p[:, P_SX, None]) ** 2
                       + ((dy - yc) / p[:, P_SY, None]) ** 2))
    intensity = np.sum(p[:, P_AMP, None] * e, axis=1)

    model = p[:, P_AMP, None] * e + p[:, P_OFF, None]
    resid = (z - model).reshape(n, mask_sz, mask_sz)
    std_b = resid.std(axis=1, ddof=1).mean(axis=1)

    ss_tot = np.sum((z - z.mean(axis=1, keepdims=True)) ** 2, axis=1)
    r2 = np.where(ss_tot > 0, 1 - cost / np.maximum(ss_tot, 1e-12), np.nan)

    sx, sy = p[:, P_SX], p[:, P_SY]
    return {
        "row": p[:, P_Y0], "col": p[:, P_X0],
        "x_nm": p[:, P_X0] * pixel_nm, "y_nm": p[:, P_Y0] * pixel_nm,
        "amp": p[:, P_AMP], "offset": p[:, P_OFF],
        "sigma_x_px": sx, "sigma_y_px": sy,
        "sigma_x_nm": sx * pixel_nm, "sigma_y_nm": sy * pixel_nm,
        "ellipticity": 2 * np.abs(sx - sy) / (sx + sy),
        "intensity": intensity, "std_b": std_b, "r2": r2,
    }
