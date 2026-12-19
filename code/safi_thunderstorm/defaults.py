"""ThunderSTORM v1.3 ImageJ plugin default parameters — exact mirror.

Every value below was extracted from the Java source code of the locked
reference (commit 00e6573), specifically from the ParameterTracker
`createXxxField(name, validator, defaultValue)` calls in each module's UI
class. When the GUI opens with factory settings, these are what the user
sees and what the plugin uses.

These defaults are the *authoritative* starting point for the Python port;
any deviation must be justified in the code and documented here.
"""

# ---------------------------------------------------------------- Camera
CAMERA = {
    "pixel_size_nm": 80.0,     # CameraSetupPlugIn.java: pixelSize
    "photons_2_adu": 3.6,      # CameraSetupPlugIn.java: photons2ADU
    "offset": 414.0,           # CameraSetupPlugIn.java: offset
    "is_em_gain": False,       # CameraSetupPlugIn.java: isEmGain
    "gain_em": 100.0,          # only used when is_em_gain is True
}

# ---------------------------------------------------------------- Filters
FILTERS = {
    "compound_wavelet": {
        "label": "Compound wavelet filter",
        "order": 3,             # CompoundWaveletFilterUI.java
        "scale": 2.0,           # CompoundWaveletFilterUI.java
        # sample count auto-computed as 2*ceil(order*scale/2) - 1 = 5
    },
    "gaussian": {
        "label": "Gaussian filter",
        "sigma": 1.6,           # GaussianFilterUI.java
    },
    "median": {
        "label": "Median filter",
        "pattern": "box",       # MedianFilterUI.java (box | cross)
        "size": 3,              # MedianFilterUI.java
    },
    "lowered_gaussian": {
        "label": "Lowered Gaussian filter",
        "sigma": 1.6,           # LoweredGaussianFilterUI.java
    },
    "difference_of_gaussians": {
        "label": "Difference of Gaussians",
        "sigma_g1": 1.0,        # DifferenceOfGaussiansFilterUI.java: sigma1
        "sigma_g2": 1.6,        # DifferenceOfGaussiansFilterUI.java: sigma2
    },
    "difference_of_box": {
        "label": "Difference of box filters",
        "size1": 3,             # DifferenceOfBoxFiltersUI.java
        "size2": 5,             # DifferenceOfBoxFiltersUI.java
    },
    "box": {
        "label": "Box filter",
        "size": 3,              # BoxFilterUI.java
    },
    "empty": {
        "label": "No filter",
    },
    # (WaveletFilter is a single-plane variant, not directly in the GUI
    #  dropdown; CompoundWaveletFilter is the default)
}

# -------------------------------------------------------------- Detectors
DETECTORS = {
    "local_maximum": {
        "label": "Local maximum",
        "connectivity": 8,              # LocalMaximaDetector.java: con8
        "threshold": "std(Wave.F1)",   # LocalMaximaDetector.java
    },
    "non_max_suppression": {
        "label": "Non-maximum suppression",
        "radius": 1,                    # NonMaxSuppressionDetector.java
        "threshold": "std(Wave.F1)",   # NonMaxSuppressionDetector.java
    },
    "centroid_connected_components": {
        "label": "Centroid of connected components",
        "threshold": "std(Wave.F1)",   # CentroidOfConnectedComponentsDetector.java
        "watershed": False,            # CentroidOfConnectedComponentsDetector.java
    },
}

# -------------------------------------------------------------- Estimators
ESTIMATORS = {
    "symmetric_gaussian": {
        "label": "PSF: Gaussian",
        "fitting_radius": 3,            # SymmetricGaussianEstimatorUI.java: FITRAD
        "method": "Weighted Least squares",  # SymmetricGaussianEstimatorUI.java: METHOD
        "sigma": 1.6,                   # SymmetricGaussianEstimatorUI.java: SIGMA
        "full_image_fitting": False,    # SymmetricGaussianEstimatorUI.java
    },
    "integrated_symmetric_gaussian": {
        "label": "PSF: Integrated Gaussian",
        # inherits all fields from symmetric_gaussian (Java: extends SymmetricGaussianEstimatorUI)
        "fitting_radius": 3,
        "method": "Weighted Least squares",
        "sigma": 1.6,
        "full_image_fitting": False,
    },
    "center_of_mass": {
        "label": "Center of mass",
        "fitting_radius": 3,            # CenterOfMassEstimatorUI.java
    },
    "radial_symmetry": {
        "label": "Radial symmetry",
        "fitting_radius": 5,            # RadialSymmetryEstimatorUI.java
    },
    "elliptic_gaussian": {
        "label": "PSF: Elliptical Gaussian",
        # EllipticGaussianEstimatorUI uses a calibration file, no direct sigma
        "fitting_radius": 3,            # inherited from SymmetricGaussian
        "method": "Weighted Least squares",
    },
}

# --------------------------------------------------- CrowdedField (MFA)
CROWDED_FIELD = {
    "enabled": False,               # CrowdedFieldEstimatorUI.java: mfaenabled
    "max_molecules": 5,             # CrowdedFieldEstimatorUI.java: nmax
    "p_value": 1e-6,                # CrowdedFieldEstimatorUI.java: pvalue
    "keep_same_intensity": True,    # CrowdedFieldEstimatorUI.java
    "fixed_intensity": False,       # CrowdedFieldEstimatorUI.java
    # expected_intensity is a range string like "1000 to 5000"; no default
}

# --------------------------------------------------------- Analysis defaults
ANALYSIS = {
    # the Run Analysis dialog defaults (from AnalysisPlugIn.java + module UIs)
    "filter": "compound_wavelet",
    "detector": "local_maximum",
    "estimator": "integrated_symmetric_gaussian",  # the plugin default
    "fitting_radius": 3,
    "threshold_formula": "std(Wave.F1)",
}


def get_filter_defaults():
    d = FILTERS[ANALYSIS["filter"]].copy()
    d.pop("label", None)
    return d


def get_detector_defaults():
    d = DETECTORS[ANALYSIS["detector"]].copy()
    d.pop("label", None)
    return d


def get_estimator_defaults():
    d = ESTIMATORS[ANALYSIS["estimator"]].copy()
    d.pop("label", None)
    return d
