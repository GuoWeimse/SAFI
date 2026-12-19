"""Remaining ThunderSTORM v1.3 fitters: centroid, radial symmetry, MFA.

Appended as a separate module to keep fitting.py readable.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from .fitting import LSQFitter, MLEFitter
from .psf_extra import MultiPSF


class CentroidFitter:
    """Intensity-weighted centroid -- the Java CentroidFitter."""

    def fit(self, sub_image):
        total = float(sub_image.values.sum())
        if total == 0:
            return {"model": "centroid", "x": sub_image.detector_x,
                    "y": sub_image.detector_y}
        x = float(np.sum(sub_image.values * sub_image.xgrid) / total)
        y = float(np.sum(sub_image.values * sub_image.ygrid) / total)
        return {"model": "centroid", "x": x, "y": y}


class EmptyEstimator:
    """Peak positions pass through unchanged (the Java 'No estimator')."""

    def fit(self, sub_image):
        return {"model": "empty", "x": sub_image.detector_x + 0.5,
                "y": sub_image.detector_y + 0.5}


class RadialSymmetryFitter:
    """Parthasarathy radial-centre fit, ported from the Java source."""

    def fit(self, sub_image):
        n = sub_image.size_x
        img = sub_image.values.reshape(n, n)
        dIdu = img[:-1, 1:] - img[1:, :-1]       # anti-diagonal differences
        dIdv = img[:-1, :-1] - img[1:, 1:]       # main-diagonal differences
        # smooth both gradients with [1/3,1/3,1/3] along each axis
        kernel = np.array([1.0 / 3.0] * 3)
        for grad in (dIdu, dIdv):
            grad[:] = np.apply_along_axis(
                lambda r: np.convolve(r, kernel, mode="same"), 1, grad)
            grad[:] = np.apply_along_axis(
                lambda c: np.convolve(c, kernel, mode="same"), 0, grad)
        # slope of the gradient line at each mid-pixel
        with np.errstate(divide="ignore", invalid="ignore"):
            m = -(dIdu + dIdv) / (dIdu - dIdv)
        m = np.where(np.isnan(m), 0.0, m)
        m = np.where(np.isinf(m), np.finfo(np.float32).max / 1e5, m)
        # centred half-pixel mesh
        small = (n - 1) // 2
        coords = -small + 0.5 + np.arange(n - 1)
        xm, ym = np.meshgrid(coords, coords)      # xm varies along columns
        x_mesh, y_mesh = xm.ravel(), ym.ravel()
        m_flat = m.ravel()
        b = y_mesh - m_flat * x_mesh
        # weights: gradient magnitude / distance to the gradient centroid
        magnitude = (dIdu ** 2 + dIdv ** 2).ravel()
        total = magnitude.sum()
        if total == 0:
            return {"model": "radial-symmetry", "x": sub_image.detector_x,
                    "y": sub_image.detector_y}
        xc = float((x_mesh * magnitude).sum() / total)
        yc = float((y_mesh * magnitude).sum() / total)
        distance = np.sqrt((x_mesh - xc) ** 2 + (y_mesh - yc) ** 2)
        distance[distance == 0] = np.inf
        weights = magnitude / distance
        # weighted LS intersection of the gradient lines
        w = weights / (m_flat ** 2 + 1.0)
        sw = w.sum()
        smw = (w * m_flat).sum()
        smmw = (w * m_flat ** 2).sum()
        smbw = (w * m_flat * b).sum()
        sbw = (w * b).sum()
        det = smw * smw - smmw * sw
        if det == 0:
            return {"model": "radial-symmetry", "x": sub_image.detector_x,
                    "y": sub_image.detector_y}
        xc_rel = (smbw * sw - smw * sbw) / det
        yc_rel = (smbw * smw - smmw * sbw) / det
        return {"model": "radial-symmetry",
                "x": sub_image.detector_x + xc_rel,
                "y": sub_image.detector_y + yc_rel}


def _eliminate_bad_fits(result, max_x, max_y):
    """Drop multi-molecule fits whose positions left the fitting region."""
    if isinstance(result, list):
        kept = [m for m in result
                if abs(m["x"]) <= max_x or abs(m["y"]) <= max_y]
        return kept if kept else result
    return result


class MFA_LSQFitter:
    """Multi-molecule LSQ: F-test model selection over 1..maxN molecules."""

    MODEL_SELECTION_ITERATIONS = 50

    def __init__(self, base_psf_model, default_sigma, max_n=2,
                 p_value_thr=0.05, same_i=True, expected_intensity=None):
        self.base_psf = base_psf_model
        self.default_sigma = float(default_sigma)
        self.max_n = int(max_n)
        self.p_value_thr = float(p_value_thr)
        self.sameI = bool(same_i)
        self.expected_intensity = expected_intensity

    def fit(self, sub_image):
        fitted_params = None
        model_best = None
        chi2_best = 0.0
        for n in range(1, self.max_n + 1):
            model = MultiPSF(n, self.default_sigma, self.base_psf,
                             fitted_params)
            model.set_intensity_range(self.expected_intensity)
            model.set_fixed_intensities(self.sameI)
            fitter = LSQFitter(model)
            fitter.MAX_ITERATIONS = self.MODEL_SELECTION_ITERATIONS
            fitter.fit(sub_image)
            fitted_params = fitter.fitted_parameters
            chi2 = float(np.sum((
                sub_image.values - model.value_function(
                    sub_image.xgrid, sub_image.ygrid, fitted_params)) ** 2))
            if n > 1:
                f_dof = model.dof() - model_best.dof()
                resid_dof = len(sub_image.values) - model.dof()
                if f_dof <= 0 or resid_dof <= 0:
                    break
                f_stat = ((chi2_best - chi2) / f_dof) / (chi2 / resid_dof)
                p_value = 1.0 - stats.f.cdf(f_stat, f_dof, resid_dof)
                if np.isfinite(p_value) and p_value < self.p_value_thr:
                    model_best = model
                    chi2_best = chi2
            else:
                model_best = model
                chi2_best = chi2
        result = LSQFitter(model_best).fit(sub_image)
        return _eliminate_bad_fits(
            result, sub_image.size_x / 2.0 - self.default_sigma / 2.0,
            sub_image.size_y / 2.0 - self.default_sigma / 2.0)


class MFA_MLEFitter:
    """Multi-molecule MLE: chi2 likelihood-ratio model selection."""

    MODEL_SELECTION_ITERATIONS = 5000

    def __init__(self, base_psf_model, default_sigma, max_n=2,
                 p_value_thr=0.05, same_i=True, expected_intensity=None):
        self.base_psf = base_psf_model
        self.default_sigma = float(default_sigma)
        self.max_n = int(max_n)
        self.p_value_thr = float(p_value_thr)
        self.sameI = bool(same_i)
        self.expected_intensity = expected_intensity

    def fit(self, sub_image):
        fitted_params = None
        model_best = None
        log_lik_best = 0.0
        for n in range(1, self.max_n + 1):
            model = MultiPSF(n, self.default_sigma, self.base_psf,
                             fitted_params)
            model.set_intensity_range(self.expected_intensity)
            model.set_fixed_intensities(self.sameI)
            fitter = MLEFitter(model)
            fitter.MAX_ITERATIONS = self.MODEL_SELECTION_ITERATIONS
            fitter.fit(sub_image)
            fitted_params = fitter.fitted_parameters
            log_lik = model.likelihood(sub_image.xgrid, sub_image.ygrid,
                                       sub_image.values)(fitted_params)
            if n > 1:
                delta_dof = model.dof() - model_best.dof()
                if delta_dof <= 0:
                    break
                lr = -2.0 * (log_lik_best - log_lik)
                p_value = 1.0 - stats.chi2.cdf(lr, delta_dof)
                if np.isfinite(p_value) and p_value < self.p_value_thr:
                    log_lik_best = log_lik
                    model_best = model
            else:
                log_lik_best = log_lik
                model_best = model
        result = MLEFitter(model_best).fit(sub_image)
        return _eliminate_bad_fits(
            result, sub_image.size_x / 2.0 - self.default_sigma / 2.0,
            sub_image.size_y / 2.0 - self.default_sigma / 2.0)
