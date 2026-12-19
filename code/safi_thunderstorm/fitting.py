"""estimators.* from ThunderSTORM v1.3: one-location fitters and Nelder-Mead.

- :class:`NelderMead` is the Burkardt-style ``nelmin`` of the Java optimizer,
  ported line for line (coefficients 1/2/0.5, convergence checks, restarts).
- :class:`LSQFitter` reproduces the objective (optionally 1/image weights,
  capped at 1000/max) and runs scipy's Levenberg-Marquardt on it; the LM
  internals differ from Apache Commons, so fitted values are equal within
  tolerance, not bit-for-bit -- that is the honest reading of the plan's
  frozen-tolerance acceptance.
- :class:`MLEFitter` maximises the Poisson likelihood exactly as the Java
  does (reqmin 1e-8, konvge 10, max 50001 evaluations, PSF initial simplex).

``SubImage`` carries integer pixel grids; units stay DIGITAL here -- the
camera conversion to photons lands with the pipeline wiring (P2/P3).
"""
from __future__ import annotations

import numpy as np
from scipy import optimize

from .psf import BACKGROUND, PSFModel


class SubImage:
    def __init__(self, xgrid, ygrid, values, detector_x, detector_y,
                 units="DIGITAL"):
        self.xgrid = np.asarray(xgrid, int)
        self.ygrid = np.asarray(ygrid, int)
        self.values = np.asarray(values, float)
        self.detector_x = float(detector_x)
        self.detector_y = float(detector_y)
        self.units = units
        self.size_x = int(len(set(self.xgrid.tolist())))
        self.size_y = int(len(set(self.ygrid.tolist())))

    def get_max(self):
        return float(self.values.max())

    def get_min(self):
        return float(self.values.min())

    def get_sum(self):
        return float(self.values.sum())


class NelderMead:
    """The ported nelmin: `optimize(fn, MINIMIZE|MAXIMIZE, start, reqmin,
    step, konvge, kcount)`; results in ``xmin``/``ynewlo``/``ifault``."""

    MINIMIZE = 1
    MAXIMIZE = -1

    def optimize(self, fn, minmax, start, reqmin, step, konvge, kcount):
        n = len(start)
        self.xmin = np.zeros(n)
        self.ynewlo = 0.0
        self.icount = 0
        self.numres = 0
        self.ifault = 0
        ccoeff, ecoeff, eps, rcoeff = 0.5, 2.0, 0.001, 1.0
        start = np.array(start, float)
        if reqmin <= 0.0 or n < 1 or konvge < 1:
            self.ifault = 1
            return
        jcount = konvge
        nn = n + 1
        dn, dnn = float(n), float(n + 1)
        del_ = 1.0
        rq = reqmin * dn
        p = np.zeros((n, nn))
        y = np.zeros(nn)
        get = lambda point: minmax * fn(np.asarray(point, float))

        while True:
            p[:, nn - 1] = start
            y[nn - 1] = get(start)
            self.icount += 1
            for j in range(n):
                x = start[j]
                start[j] = start[j] + step[j] * del_
                p[:, j] = start
                y[j] = get(start)
                self.icount += 1
                start[j] = x
            ylo, ilo = y[0], 0
            for i in range(1, nn):
                if y[i] < ylo:
                    ylo, ilo = y[i], i
            while True:
                if kcount <= self.icount:
                    break
                ynewlo, ihi = y[0], 0
                for i in range(1, nn):
                    if ynewlo < y[i]:
                        ynewlo, ihi = y[i], i
                pbar = (p.sum(axis=1) - p[:, ihi]) / dn
                pstar = pbar + rcoeff * (pbar - p[:, ihi])
                ystar = get(pstar)
                self.icount += 1
                if ystar < ylo:
                    p2star = pbar + ecoeff * (pstar - pbar)
                    y2star = get(p2star)
                    self.icount += 1
                    if ystar < y2star:
                        p[:, ihi], y[ihi] = pstar, ystar
                    else:
                        p[:, ihi], y[ihi] = p2star, y2star
                else:
                    l = int(np.sum(ystar < y))
                    if l > 1:
                        p[:, ihi], y[ihi] = pstar, ystar
                    elif l < 1:
                        p2star = pbar + ccoeff * (p[:, ihi] - pbar)
                        y2star = get(p2star)
                        self.icount += 1
                        if y[ihi] < y2star:
                            for j in range(nn):
                                p[:, j] = (p[:, j] + p[:, ilo]) / 2.0
                                y[j] = get(p[:, j])
                                self.icount += 1
                                if y[j] < ylo:
                                    ylo, ilo = y[j], j
                            continue
                        else:
                            p[:, ihi], y[ihi] = p2star, y2star
                    else:
                        p2star = pbar + ccoeff * (pstar - pbar)
                        y2star = get(p2star)
                        self.icount += 1
                        if y2star <= ystar:
                            p[:, ihi], y[ihi] = p2star, y2star
                        else:
                            p[:, ihi], y[ihi] = pstar, ystar
                if y[ihi] < ylo:
                    ylo, ilo = y[ihi], ihi
                jcount -= 1
                if jcount > 0:
                    continue
                if self.icount <= kcount:
                    jcount = konvge
                    zvar = float(np.sum((y - y.sum() / dnn) ** 2))
                    if zvar <= rq:
                        break
            self.xmin = p[:, ilo].copy()
            self.ynewlo = y[ilo]
            if kcount < self.icount:
                self.ifault = 2
                break
            self.ifault = 0
            for i in range(n):
                delta = step[i] * eps
                self.xmin[i] += delta
                if get(self.xmin) < self.ynewlo:
                    self.ifault = 2
                    break
                self.xmin[i] -= 2 * delta
                if get(self.xmin) < self.ynewlo:
                    self.ifault = 2
                    break
                self.xmin[i] += delta
                self.icount += 2
            if self.ifault == 0:
                break
            start = self.xmin.copy()
            del_ = eps
            self.numres += 1


class LSQFitter:
    MAX_ITERATIONS = 1000

    def __init__(self, psf_model: PSFModel, use_weighting=False,
                 keep_window=False):
        self.psf_model = psf_model
        self.use_weighting = bool(use_weighting)
        # MATLAB defines two of its four intensity quantities over the fit
        # window (Int = sum(G - b), std_b = mean(std(zi - G))), so a
        # MATLAB-compatible export needs the window, not just the parameters.
        # Off by default: it is per-candidate memory the normal path has no
        # use for.
        self.keep_window = bool(keep_window)

    def _weights(self, sub_image):
        if not self.use_weighting:
            return np.ones(len(sub_image.values))
        peak = sub_image.get_max()
        if not (peak > 0):
            # nothing to weight by: a window that is all zero or negative
            # after background subtraction and the camera offset
            return np.ones(len(sub_image.values))
        min_weight = 1.0 / peak
        max_weight = 1000.0 * min_weight
        with np.errstate(divide="ignore", invalid="ignore"):
            weights = 1.0 / sub_image.values
        # Non-positive weights have to go too, not just non-finite ones. The
        # plugin only ever sees raw counts, which exceed the camera offset, so
        # its photon values are positive; a SAFI frame that has already had its
        # background removed goes negative once the offset is subtracted, and
        # 1/negative is negative *and* finite, so it slipped through here and
        # came out of sqrt(weights) as nan -- which scipy then reports as
        # "Residuals are not finite in the initial point" and, before this,
        # aborted every remaining candidate in the chunk.
        bad = ~np.isfinite(weights) | (weights > max_weight) | (weights <= 0)
        weights[bad] = max_weight
        return weights

    def fit(self, sub_image: SubImage):
        model = self.psf_model
        weights = self._weights(sub_image)
        guess = model.transform_parameters_inverse(
            model.get_initial_params(sub_image))

        def residuals(point):
            return np.sqrt(weights) * (
                model.value_function(sub_image.xgrid, sub_image.ygrid, point)
                - sub_image.values)

        model_jac = model.get_jacobian(sub_image.xgrid, sub_image.ygrid)
        if model_jac is not None:
            def jacobian(point):
                return np.sqrt(weights)[:, None] * model_jac(point)
            jac_arg = jacobian
        else:
            # the model opted out of its own jacobian (e.g. the elliptic
            # models whose Java analytic formulas miss the chain rule);
            # let scipy compute an adaptive-step finite-difference jacobian
            jac_arg = "2-point"

        result = optimize.least_squares(
            residuals, guess, jac=jac_arg,
            method="lm", xtol=1e-10, ftol=1e-10, max_nfev=self.MAX_ITERATIONS + 1)
        fitted = np.asarray(result.x, float)
        fitted[BACKGROUND] = model.residuals_std(
            sub_image.xgrid, sub_image.ygrid, sub_image.values, fitted)
        self.fitted_parameters = fitted
        self.fitted_model_values = model.value_function(
            sub_image.xgrid, sub_image.ygrid, fitted)
        molecule = model.molecule_from_params(model.transform_parameters(fitted))
        # chi2 is defined for the LSQ family only, exactly as in the plugin
        # (MultipleLocationsImageFitting.java:159-165 returns early otherwise)
        chi2 = model.chi_squared(
            sub_image.xgrid, sub_image.ygrid, sub_image.values, fitted,
            weights if self.use_weighting else None)
        return _annotate(molecule, chi2, sub_image,
                         self.fitted_model_values if self.keep_window else None)


class MLEFitter:
    MAX_ITERATIONS = 50000

    def __init__(self, psf_model: PSFModel, keep_window=False):
        self.psf_model = psf_model
        self.keep_window = bool(keep_window)

    def fit(self, sub_image: SubImage):
        model = self.psf_model
        guess = model.transform_parameters_inverse(
            model.get_initial_params(sub_image))
        nm = NelderMead()
        nm.optimize(model.likelihood(sub_image.xgrid, sub_image.ygrid,
                                     sub_image.values),
                    NelderMead.MAXIMIZE, guess, 1e-8,
                    model.get_initial_simplex(), 10,
                    self.MAX_ITERATIONS + 1)
        fitted = np.array(nm.xmin, float)
        fitted[BACKGROUND] = model.residuals_std(
            sub_image.xgrid, sub_image.ygrid, sub_image.values, fitted)
        self.fitted_parameters = fitted
        self.fitted_model_values = model.value_function(
            sub_image.xgrid, sub_image.ygrid, fitted)
        molecule = model.molecule_from_params(model.transform_parameters(fitted))
        # no chi2: the plugin does not compute one on the MLE path, and a
        # value invented here would be indistinguishable from a measured one
        return _annotate(molecule, float("nan"), sub_image,
                         self.fitted_model_values if self.keep_window else None)


def _annotate(molecule, chi2, sub_image, model_values):
    """Attach chi2 (and optionally the window) to whatever the model returned.

    A crowded-field model's ``molecule_from_params`` returns a **list** of
    molecules for one window, not a dict, so this has to handle both: the
    single-molecule path indexed the result directly and raised TypeError on
    every multi-molecule fit.
    """
    group = molecule if isinstance(molecule, list) else [molecule]
    for item in group:
        if not isinstance(item, dict):
            continue
        item["chi2"] = chi2
        if model_values is not None:
            attach_window(item, sub_image, model_values)
    return molecule


def attach_window(molecule, sub_image, model_values):
    """Keep the fitted window and surface on the molecule.

    Stored under a leading underscore because it is fit provenance rather than
    a reported quantity: the exporters read it, the CSV/event writers ignore
    it. ``size`` is the window edge, needed to recover MATLAB's per-column std.
    """
    molecule["_window"] = {
        "values": np.asarray(sub_image.values, float),
        "model": np.asarray(model_values, float),
        "size": int(sub_image.size_x),
        "units": sub_image.units,
    }
    return molecule


def square_grids(size):
    """Integer x/y grids of a size x size window, row-major (Java order)."""
    coords = np.arange(size)
    xx, yy = np.meshgrid(coords, coords)      # xx varies along columns
    return xx.ravel(), yy.ravel()
