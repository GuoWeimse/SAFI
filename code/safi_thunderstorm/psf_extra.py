"""Elliptic and multi-molecule PSF models (ThunderSTORM v1.3 estimators.PSF).

Appended as a separate module to keep psf.py readable; import both.
"""
from __future__ import annotations

import numpy as np

from .psf import (ANGLE, BACKGROUND, INTENSITY, OFFSET, PSFModel, SIGMA1,
                  SIGMA2, X, Y, Z)


class EllipticGaussianPSF(PSFModel):
    """Fixed-angle elliptic Gaussian; the 3D calibration variant is excluded."""

    name = "elliptic-gaussian"

    def __init__(self, default_sigma=1.6, angle=0.0):
        self.default_sigma = float(default_sigma)
        self.fi = float(angle)
        self.sinfi = np.sin(self.fi)
        self.cosfi = np.cos(self.fi)

    def get_value(self, params, x, y):
        dx = (x - params[X]) * self.cosfi - (y - params[Y]) * self.sinfi
        dy = (x - params[X]) * self.sinfi + (y - params[Y]) * self.cosfi
        return (params[INTENSITY]
                * np.exp(-0.5 * (dx * dx / params[SIGMA1]
                                 + dy * dy / params[SIGMA2]))
                + params[OFFSET])

    def transform_parameters(self, params):
        out = np.array(params, float)
        out[SIGMA1] = params[SIGMA1] * params[SIGMA1]
        out[SIGMA2] = params[SIGMA2] * params[SIGMA2]
        out[INTENSITY] = params[INTENSITY] * params[INTENSITY]
        out[OFFSET] = params[OFFSET] * params[OFFSET]
        return out

    def transform_parameters_inverse(self, params):
        out = np.array(params, float)
        out[SIGMA1] = np.sqrt(np.abs(params[SIGMA1]))
        out[SIGMA2] = np.sqrt(np.abs(params[SIGMA2]))
        out[INTENSITY] = np.sqrt(np.abs(params[INTENSITY]))
        out[OFFSET] = np.sqrt(np.abs(params[OFFSET]))
        return out

    # The Java analytic jacobian for the squared-parameter elliptic models
    # misses the chain-rule factor for the sigma transform (verified by
    # numeric comparison). Returning None tells the fitter to let scipy
    # compute its own adaptive-step jacobian, which converges correctly.
    def get_jacobian(self, xgrid, ygrid):
        return None

    def get_initial_simplex(self):
        steps = np.full(11, 0.001)
        steps[X], steps[Y], steps[Z] = 1.0, 1.0, 100.0
        steps[INTENSITY] = 3000.0
        steps[SIGMA1] = steps[SIGMA2] = 0.1
        steps[OFFSET] = 10.0
        return steps

    def get_initial_params(self, sub_image):
        guess = np.zeros(11)
        guess[X] = sub_image.detector_x
        guess[Y] = sub_image.detector_y
        guess[Z] = 0.0
        guess[INTENSITY] = sub_image.get_max() - sub_image.get_min()
        guess[SIGMA1] = self.default_sigma ** 2
        guess[SIGMA2] = self.default_sigma ** 2
        guess[OFFSET] = sub_image.get_min()
        return guess

    def dof(self):
        return 6

    def molecule_from_params(self, params):
        return {"model": self.name, "x": params[X], "y": params[Y],
                "sigma1": np.sqrt(abs(params[SIGMA1])),
                "sigma2": np.sqrt(abs(params[SIGMA2])),
                "intensity": params[INTENSITY], "offset": params[OFFSET],
                "bkgstd": params[BACKGROUND]}


class EllipticGaussianWAnglePSF(PSFModel):
    """Elliptic Gaussian with the angle as a free parameter (7 DoF)."""

    name = "elliptic-gaussian-angle"

    def __init__(self, default_sigma=1.6, default_angle=0.0):
        self.default_sigma = float(default_sigma)
        self.default_fi = float(default_angle)

    def get_value(self, params, x, y):
        sinfi = np.sin(params[ANGLE])
        cosfi = np.cos(params[ANGLE])
        dx = (x - params[X]) * cosfi - (y - params[Y]) * sinfi
        dy = (x - params[X]) * sinfi + (y - params[Y]) * cosfi
        return (params[INTENSITY]
                / (2 * np.pi * params[SIGMA1] * params[SIGMA2])
                * np.exp(-0.5 * ((dx / params[SIGMA1]) ** 2
                                 + (dy / params[SIGMA2]) ** 2))
                + params[OFFSET])

    def transform_parameters(self, params):
        out = np.array(params, float)
        out[INTENSITY] = params[INTENSITY] * params[INTENSITY]
        out[SIGMA1] = params[SIGMA1] * params[SIGMA1]
        out[SIGMA2] = params[SIGMA2] * params[SIGMA2]
        out[OFFSET] = params[OFFSET] * params[OFFSET]
        return out

    def transform_parameters_inverse(self, params):
        out = np.array(params, float)
        out[INTENSITY] = np.sqrt(np.abs(params[INTENSITY]))
        out[SIGMA1] = np.sqrt(np.abs(params[SIGMA1]))
        out[SIGMA2] = np.sqrt(np.abs(params[SIGMA2]))
        out[OFFSET] = np.sqrt(np.abs(params[OFFSET]))
        return out

    # The Java EllipticGaussianPSF and EllipticGaussianWAnglePSF override
    # getJacobianFunction with analytic formulas that miss the chain-rule
    # factor for the squared sigma/intensity/offset transforms (verified by
    # numeric comparison). The fitting still converges in Java (LM tolerates
    # jacobian errors), but the port uses scipy's adaptive-step jacobian
    # instead of reproducing the error.
    def get_jacobian(self, xgrid, ygrid):
        return None

    def get_initial_simplex(self):
        steps = np.full(11, 0.001)
        steps[X], steps[Y] = 1.0, 1.0
        steps[INTENSITY] = 3000.0
        steps[SIGMA1] = steps[SIGMA2] = 0.1
        steps[OFFSET] = 10.0
        steps[ANGLE] = 0.1
        return steps

    def get_initial_params(self, sub_image):
        guess = np.zeros(11)
        guess[X] = sub_image.detector_x
        guess[Y] = sub_image.detector_y
        guess[INTENSITY] = ((sub_image.get_max() - sub_image.get_min())
                            * 2 * np.pi * self.default_sigma ** 2)
        guess[SIGMA1] = guess[SIGMA2] = self.default_sigma
        guess[OFFSET] = sub_image.get_min()
        guess[ANGLE] = self.default_fi
        return guess

    def dof(self):
        return 7

    def molecule_from_params(self, params):
        return {"model": self.name, "x": params[X], "y": params[Y],
                "sigma1": params[SIGMA1], "sigma2": params[SIGMA2],
                "angle": params[ANGLE], "intensity": params[INTENSITY],
                "offset": params[OFFSET], "bkgstd": params[BACKGROUND]}


class MultiPSF(PSFModel):
    """nmol copies of a base PSF sharing intensity and offset.

    The parameter vector is nmol x PARAMS_LENGTH long. ``fix_params`` copies
    the intensity (optionally) and offset of the first molecule onto every
    copy, exactly like the Java. How many molecules to keep is decided by the
    MFA fitters through F-test / likelihood-ratio model selection.
    """

    name = "multi"

    def __init__(self, nmol, default_sigma, base_psf, n_1_params=None):
        self.nmol = int(nmol)
        self.default_sigma = float(default_sigma)
        self.psf = base_psf
        self.n_1_params = n_1_params
        self.expI = None          # (lo, hi) clamp on transformed intensity
        self.sameI = True

    def set_intensity_range(self, lo_hi):
        self.expI = lo_hi

    def set_fixed_intensities(self, same):
        self.sameI = bool(same)

    def _fix_params(self, params):
        intensity = params[INTENSITY]
        offset = params[OFFSET]
        for base in range(0, len(params), 11):
            if self.sameI:
                params[base + INTENSITY] = intensity
            params[base + OFFSET] = offset
        return params

    def _clamp(self, block):
        if self.expI is not None:
            block[INTENSITY] = np.clip(block[INTENSITY], *self.expI)
        return block

    def get_value(self, params, x, y):
        params = self._fix_params(np.array(params, float))
        value = 0.0
        for i in range(self.nmol):
            value = value + self.psf.get_value(
                params[i * 11:(i + 1) * 11], x, y)
        return value

    def transform_parameters(self, params):
        params = self._fix_params(np.array(params, float))
        out = np.zeros_like(params)
        for i in range(self.nmol):
            block = self.psf.transform_parameters(
                params[i * 11:(i + 1) * 11])
            out[i * 11:(i + 1) * 11] = self._clamp(block)
        return out

    def transform_parameters_inverse(self, params):
        out = np.zeros_like(params)
        for i in range(self.nmol):
            block = np.array(params[i * 11:(i + 1) * 11], float)
            block = self._clamp(block)
            out[i * 11:(i + 1) * 11] = \
                self.psf.transform_parameters_inverse(block)
        return out

    def get_jacobian(self, xgrid, ygrid):
        def jacobian(point):
            point = self._fix_params(np.asarray(point, float).copy())
            return self._numeric_jacobian(xgrid, ygrid)(point)
        return jacobian

    def get_initial_simplex(self):
        return np.tile(self.psf.get_initial_simplex(), self.nmol)

    def get_initial_params(self, sub_image):
        guess = self.psf.get_initial_params(sub_image)
        if self.n_1_params is not None and self.nmol > 1:
            extra = guess.copy()
            extra[X] += self.default_sigma
            return np.concatenate([np.array(self.n_1_params, float), extra])
        return guess.copy() if self.nmol == 1 else np.tile(guess, self.nmol)

    def dof(self):
        return self.nmol * self.psf.dof() - 2 * (self.nmol - 1)

    def molecule_from_params(self, params):
        params = self._fix_params(np.array(params, float))
        molecules = []
        for i in range(self.nmol):
            mol = self.psf.molecule_from_params(params[i * 11:(i + 1) * 11])
            mol["fit_group"] = self.nmol > 1
            molecules.append(mol)
        if self.nmol == 1:
            return molecules[0]
        return molecules
