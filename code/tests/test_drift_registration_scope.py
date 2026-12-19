"""Regression checks for drift-stable registration and all-dataset spot QC."""
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

import step5_paired as s5  # noqa: E402
import step6_montage as s6  # noqa: E402
import safi_store as store  # noqa: E402


def check(name, condition):
    if not condition:
        raise AssertionError(name)
    print("ok ", name)


def registration_ignores_independent_drift():
    rr, cc = np.indices((96, 104))
    base = np.zeros((96, 104), float)
    for row, col, amp, sigma in ((20, 25, 4, 2.0), (53, 76, 6, 3.0),
                                 (75, 39, 5, 2.5)):
        base += amp * np.exp(-((rr-row)**2 + (cc-col)**2) / (2*sigma**2))
    displacement = np.array([2.25, -3.40])
    ref_drift = np.column_stack((np.linspace(0, 2.2, 15),
                                 np.linspace(0, -1.1, 15)))
    mov_drift = np.column_stack((np.linspace(0, -1.6, 15),
                                 np.linspace(0, 2.8, 15)))
    reference = np.stack([ndimage.shift(base, d, order=1, mode="nearest",
                                         prefilter=False) for d in ref_drift])
    moving_base = ndimage.shift(base, displacement, order=1,
                                mode="nearest", prefilter=False)
    moving = np.stack([ndimage.shift(moving_base, d, order=1, mode="nearest",
                                      prefilter=False) for d in mov_drift])
    ref_projection = s5.stabilised_projection(reference, ref_drift)
    mov_projection = s5.stabilised_projection(moving, mov_drift)
    align, corr = s5.registration_from_images(ref_projection, mov_projection)
    check("independent per-dataset drift does not bias registration",
          np.allclose(align, -displacement, atol=0.18))
    check("stabilised structural projections remain correlated", corr > 0.98)


def registration_ignores_broad_illumination_changes():
    rr, cc = np.indices((128, 128))
    structure = np.zeros((128, 128), float)
    for row, col, amp in ((25, 31, 5), (44, 92, 7), (77, 53, 4),
                          (103, 105, 6), (90, 20, 3)):
        structure += amp * np.exp(-((rr-row)**2 + (cc-col)**2) / (2*3.5**2))
    displacement = np.array([2.4, -5.7])
    moved_structure = ndimage.shift(structure, displacement, order=1,
                                    mode="nearest", prefilter=False)
    reference = structure + 40*(0.7*rr/128 + 0.3*np.sin(cc/30))
    moving = moved_structure + 40*(0.6*cc/128 + 0.4*np.cos(rr/24))
    align, corr = s5.registration_from_images(reference, moving)
    check("broad illumination changes do not bias registration",
          np.allclose(align, -displacement, atol=0.4))
    check("illumination-normalised registration passes quality gate", corr > 0.5)


def step6_visits_every_dataset():
    old_datasets, old_one = s6.DATASETS, s6.montage_dataset
    seen = []
    try:
        s6.DATASETS = ["10nM", "50nM", "100nM", "PBS_2"]
        s6.montage_dataset = seen.append
        s6.main()
    finally:
        s6.DATASETS, s6.montage_dataset = old_datasets, old_one
    check("step6 validates every configured dataset",
          seen == ["10nM", "50nM", "100nM", "PBS_2"])


def step5_fingerprint_no_longer_depends_on_raw_surveys():
    old_movie = store.movie_id
    try:
        store.movie_id = lambda ds, _cfg=None: {
            "kind": "tiff", "n_frames": 2,
            "first_sha": ds + "-first", "last_sha": ds + "-last",
        }
        manual = store.step5_manual({"datasets": ["10nM", "50nM"]})
    finally:
        store.movie_id = old_movie
    check("step5 manual fingerprint keeps every movie",
          set(manual) == {"movie_10nM", "movie_50nM",
                          "events_10nM", "events_50nM"})


def regional_closure_follows_drift_stable_step3_registration():
    config = {"datasets": ["10nM", "50nM"],
              "dataset_structure": "multi", "control_state": "with_control"}
    check("regional reconstruction no longer requires step1 surveys",
          not store.regional_needs_step1(config))


if __name__ == "__main__":
    registration_ignores_independent_drift()
    registration_ignores_broad_illumination_changes()
    step6_visits_every_dataset()
    step5_fingerprint_no_longer_depends_on_raw_surveys()
    regional_closure_follows_drift_stable_step3_registration()
    print("\n7/7 passed")
