"""estimators.PSF.* from ThunderSTORM v1.3: PSF models and their machinery.

Parameter layout, transforms (squared parameters keep the optimizers positive),
analytic Jacobians, initial guesses/simplex steps and the Poisson likelihood
follow the Java sources line for line. The integrated Gaussian keeps the
Numerical-Recipes erf polynomial of the original rather than scipy's erf so
model values agree to the last meaningful digit.
"""
from __future__ import annotations

import numpy as np

X, Y, Z, SIGMA, INTENSITY, OFFSET, BACKGROUND, ANGLE, SIGMA1, SIGMA2, Z_REL \
    = range(11)
PARAM_NAMES = ["x", "y", "z", "sigma", "intensity", "offset", "bkgstd",
               "angle", "sigma1", "sigma2", "z_rel"]


def nr_erf(z):
    """The Numerical-Recipes erf polynomial used by IntegratedSymmetricGaussian."""
    z = np.asarray(z, float)
    t = 1.0 / (1.0 + 0.5 * np.abs(z))
    poly = (1.00002368
            + t * (0.37409196
                   + t * (0.09678418
                          + t * (-0.18628806
                                 + t * (0.27886807
                                        + t * (-1.13520398
                                               + t * (1.48851587
                                                      + t * (-0.82215223
                                                             + t * 0.17087277))))))))
    ans = 1.0 - t * np.exp(-z * z - 1.26551223 + t * poly)
    return np.where(z >= 0, ans, -ans)


class PSFModel:
    name = "psf"

    # -- overridables ----------------------------------------------------
    def get_value(self, params, x, y):
        raise NotImplementedError

    def transform_parameters(self, params):
        return np.array(params, float)

    def transform_parameters_inverse(self, params):
        return np.array(params, float)

    def get_jacobian(self, xgrid, ygrid):
        """Numeric Jacobian of the Java base class: forward diff, step 0.01."""
        return self._numeric_jacobian(xgrid, ygrid)

    def get_initial_simplex(self):
        raise NotImplementedError

    def get_initial_params(self, sub_image):
        raise NotImplementedError

    def dof(self):
        raise NotImplementedError

    # -- shared machinery --------------------------------------------------
    def value_function(self, xgrid, ygrid, params):
        transformed = self.transform_parameters(params)
        xg = np.asarray(xgrid, float)
        yg = np.asarray(ygrid, float)
        return self.get_value(transformed, xg, yg)

    def _numeric_jacobian(self, xgrid, ygrid):
        def value_at(point):
            return self.value_function(xgrid, ygrid, point)

        def jacobian(point):
            point = np.asarray(point, float)
            base = value_at(point)
            jac = np.empty((len(base), len(point)))
            for i in range(len(point)):
                shifted = point.copy()
                shifted[i] += 0.01
                jac[:, i] = (value_at(shifted) - base) / 0.01
            return jac
        return jacobian

    def likelihood(self, xgrid, ygrid, image_values):
        """Poisson log-likelihood with the Java log floor at -1e6."""
        values = np.asarray(image_values, float)

        def objective(point):
            expected = self.value_function(xgrid, ygrid, point)
            log = np.log(np.maximum(expected, np.exp(-1e6)))
            log[expected <= 0] = -1e6
            return float(np.sum(values * log - expected))
        return objective

    def residuals_std(self, xgrid, ygrid, image_values, point):
        expected = self.value_function(xgrid, ygrid, point)
        return float(np.std(np.asarray(image_values, float) - expected))

    def chi_squared(self, xgrid, ygrid, image_values, point, weights=None):
        """``PSFModel.java:262-280`` -- the plugin's goodness of fit.

        Weighted with ``1/value`` clamped to ``1000/max(value)`` when the
        fitter weights, unweighted otherwise, and **not** divided by the
        degrees of freedom: the Java returns the raw sum, so the exported
        ``chi2`` column is that sum and dividing here would silently rescale
        a column other tools compare against the plugin's.
        """
        values = np.asarray(image_values, float)
        expected = self.value_function(xgrid, ygrid, point)
        if weights is None:
            weight = np.ones_like(values)
        else:
            peak = values.max() if values.size else 0.0
            max_weight = 1000.0 / peak if peak > 0 else np.inf
            with np.errstate(divide="ignore", invalid="ignore"):
                weight = 1.0 / values
            bad = ~np.isfinite(weight) | (weight > max_weight)
            weight = np.where(bad, max_weight, weight)
        return float(np.sum((values - expected) ** 2 * weight))


class SymmetricGaussianPSF(PSFModel):
    name = "symmetric-gaussian"

    def __init__(self, default_sigma=1.6):
        self.default_sigma = float(default_sigma)

    def get_value(self, params, x, y):
        two_sigma_sq = params[SIGMA] * params[SIGMA] * 2.0
        r_sq = (x - params[X]) ** 2 + (y - params[Y]) ** 2
        return (params[OFFSET] + params[INTENSITY] / (two_sigma_sq * np.pi)
                * np.exp(-r_sq / two_sigma_sq))

    def transform_parameters(self, params):
        out = np.array(params, float)
        out[INTENSITY] = params[INTENSITY] * params[INTENSITY]
        out[SIGMA] = params[SIGMA] * params[SIGMA]
        out[OFFSET] = params[OFFSET] * params[OFFSET]
        return out

    def transform_parameters_inverse(self, params):
        out = np.array(params, float)
        out[INTENSITY] = np.sqrt(abs(params[INTENSITY]))
        out[SIGMA] = np.sqrt(abs(params[SIGMA]))
        out[OFFSET] = np.sqrt(abs(params[OFFSET]))
        return out

    def get_jacobian(self, xgrid, ygrid):
        def jacobian(point):
            point = np.asarray(point, float)
            transformed = self.transform_parameters(point)
            sigma = transformed[SIGMA]
            sigma_sq = sigma * sigma
            xd = np.asarray(xgrid, float) - transformed[X]
            yd = np.asarray(ygrid, float) - transformed[Y]
            exp_val = np.exp(-(xd * xd + yd * yd) / (2 * sigma_sq))
            div_pi = exp_val / (sigma_sq * np.pi)
            div_pi_sq = div_pi / sigma_sq
            jac = np.zeros((len(xd), len(point)))
            jac[:, INTENSITY] = point[INTENSITY] * div_pi
            jac[:, X] = transformed[INTENSITY] * xd * div_pi_sq * 0.5
            jac[:, Y] = transformed[INTENSITY] * yd * div_pi_sq * 0.5
            jac[:, SIGMA] = (transformed[INTENSITY] * div_pi_sq
                             / point[SIGMA]
                             * (xd * xd + yd * yd - 2 * sigma_sq))
            jac[:, OFFSET] = 2 * point[OFFSET]
            return jac
        return jacobian

    def get_initial_simplex(self):
        steps = np.full(11, 0.001)
        steps[X], steps[Y] = 1.0, 1.0
        steps[INTENSITY], steps[SIGMA], steps[OFFSET] = 3000.0, 0.1, 10.0
        return steps

    def get_initial_params(self, sub_image):
        guess = np.zeros(11)
        guess[X] = sub_image.detector_x
        guess[Y] = sub_image.detector_y
        guess[INTENSITY] = ((sub_image.get_max() - sub_image.get_min())
                            * 2 * np.pi * self.default_sigma ** 2)
        guess[SIGMA] = self.default_sigma
        guess[OFFSET] = sub_image.get_min()
        return guess

    def dof(self):
        return 5

    def molecule_from_params(self, params):
        return {"model": self.name, "x": params[X], "y": params[Y],
                "sigma": params[SIGMA], "intensity": params[INTENSITY],
                "offset": params[OFFSET], "bkgstd": params[BACKGROUND]}


class IntegratedSymmetricGaussianPSF(PSFModel):
    name = "int-symmetric-gaussian"

    def __init__(self, default_sigma=1.6):
        self.default_sigma = float(default_sigma)

    def get_value(self, params, x, y):
        sqrt2s = np.sqrt(2.0) * params[SIGMA]
        dx = x - params[X]
        dy = y - params[Y]
        errdifx = nr_erf((dx + 0.5) / sqrt2s) - nr_erf((dx - 0.5) / sqrt2s)
        errdify = nr_erf((dy + 0.5) / sqrt2s) - nr_erf((dy - 0.5) / sqrt2s)
        return params[OFFSET] + 0.25 * params[INTENSITY] * errdifx * errdify

    def transform_parameters(self, params):
        out = np.array(params, float)
        out[INTENSITY] = params[INTENSITY] * params[INTENSITY]
        out[OFFSET] = params[OFFSET] * params[OFFSET]
        return out

    def transform_parameters_inverse(self, params):
        out = np.array(params, float)
        out[INTENSITY] = np.sqrt(abs(params[INTENSITY]))
        out[OFFSET] = np.sqrt(abs(params[OFFSET]))
        return out

    def get_jacobian(self, xgrid, ygrid):
        xgrid = np.asarray(xgrid, int)
        ygrid = np.asarray(ygrid, int)
        edge = int(np.sqrt(len(xgrid)))
        if edge * edge != len(xgrid):
            raise ValueError("integrated PSF 雅可比需要方形规则网格")

        def jacobian(point):
            point = np.asarray(point, float)
            transformed = self.transform_parameters(point)
            sigma = transformed[SIGMA]
            sigma_sq = sigma * sigma
            sqrt2s = np.sqrt(2.0) * sigma
            jac = np.zeros((len(xgrid), len(point)))
            # per-axis factors, exactly the Java loops (i over y rows, j over x)
            err_x = np.empty(edge)
            exp_sx = np.empty(edge)
            exp_x = np.empty(edge)
            for j in range(edge):
                dx = xgrid[j] - transformed[X]
                plus, minus = dx + 0.5, dx - 0.5
                err_x[j] = (nr_erf(plus / sqrt2s) - nr_erf(minus / sqrt2s))
                eplus = np.exp(-(plus ** 2) / (2 * sigma_sq)) * np.sqrt(2 / np.pi)
                eminus = np.exp(-(minus ** 2) / (2 * sigma_sq)) * np.sqrt(2 / np.pi)
                exp_sx[j] = (eminus * minus - eplus * plus) / sigma_sq
                exp_x[j] = (eminus - eplus) / sigma
            idx = 0
            for i in range(edge):
                dy = ygrid[i * edge] - transformed[Y]
                plus, minus = dy + 0.5, dy - 0.5
                err_y = nr_erf(plus / sqrt2s) - nr_erf(minus / sqrt2s)
                eplus = np.exp(-(plus ** 2) / (2 * sigma_sq)) * np.sqrt(2 / np.pi)
                eminus = np.exp(-(minus ** 2) / (2 * sigma_sq)) * np.sqrt(2 / np.pi)
                exp_sy = (eminus * minus - eplus * plus) / sigma_sq
                exp_y = (eminus - eplus) / sigma
                for j in range(edge):
                    jac[idx, INTENSITY] = 0.5 * point[INTENSITY] * err_x[j] * err_y
                    jac[idx, SIGMA] = 0.25 * transformed[INTENSITY] * (
                        err_x[j] * exp_sy + err_y * exp_sx[j])
                    jac[idx, X] = 0.25 * transformed[INTENSITY] * err_y * exp_x[j]
                    jac[idx, Y] = 0.25 * transformed[INTENSITY] * err_x[j] * exp_y
                    jac[idx, OFFSET] = 2 * point[OFFSET]
                    idx += 1
            return jac
        return jacobian

    def get_initial_simplex(self):
        steps = np.full(11, 0.001)
        steps[X], steps[Y] = 1.0, 1.0
        steps[INTENSITY], steps[SIGMA], steps[OFFSET] = 3000.0, 0.1, 10.0
        return steps

    def get_initial_params(self, sub_image):
        guess = np.zeros(11)
        guess[X] = sub_image.detector_x
        guess[Y] = sub_image.detector_y
        guess[INTENSITY] = ((sub_image.get_max() - sub_image.get_min())
                            * 2 * np.pi * self.default_sigma ** 2)
        guess[SIGMA] = self.default_sigma
        guess[OFFSET] = sub_image.get_min()
        return guess

    def dof(self):
        return 5

    def molecule_from_params(self, params):
        return {"model": self.name, "x": params[X], "y": params[Y],
                "sigma": abs(params[SIGMA]), "intensity": params[INTENSITY],
                "offset": params[OFFSET], "bkgstd": params[BACKGROUND]}

