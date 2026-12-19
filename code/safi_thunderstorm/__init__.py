"""Python port of the ThunderSTORM v1.3 analysis modules for the SAFI pipeline.

Ported from the locked reference git tag v1.3 (commit
00e65735aad13b3868ea34e754c66d2894d61923, cz.cuni.lf1.lge.ThunderSTORM,
license GPL-3.0). The port is a derivative work: it keeps the numerics of the
original (padding, kernel flips, threshold formulas, PSF models, fitters) and
is for internal research use; redistribution must honour GPL-3.0.

Layout mirrors the Java packages:
    convolution.py  -- util.Convolution / util.Padding
    filters.py      -- filters.* (wavelet family, DoG/DoB, gaussian, median...)
    detectors.py    -- detectors.* + thresholding (planned)
    psf.py          -- estimators.PSF.* (planned)
    fitting.py      -- estimators.* fitters + optimizers.NelderMead (planned)
"""
