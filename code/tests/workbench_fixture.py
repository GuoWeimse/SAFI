"""A small synthetic experiment for the workbench tests and screenshots (D-065).

One dataset: a 96 x 128 movie of 90 frames in which spots blink on three
rods drawn in a bright-field-like mask, plus broad blobs (too wide for the
sigma window) and dim specks (too faint), so every range control has events
on both sides of its bounds. 1a is run on it for real, at the thresholds
asked for; nothing outside the temporary folder is touched.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE not in sys.path:
    sys.path.insert(0, CODE)

import safi_config as cfg  # noqa: E402

DATASET = "Rz_100nM"
SHAPE = (96, 128)
FRAMES = 90
#: the rods, as (row0, col0, row1, col1) in pixels
RODS = ((20.0, 14.0, 34.0, 70.0), (58.0, 30.0, 74.0, 108.0), (16.0, 92.0, 46.0, 118.0))


def _on_rods(rng, n):
    out = []
    for i in range(n):
        r0, c0, r1, c1 = RODS[i % len(RODS)]
        t = rng.uniform(0.05, 0.95)
        out.append((r0 + t * (r1 - r0) + rng.normal(0, 0.8),
                    c0 + t * (c1 - c0) + rng.normal(0, 0.8)))
    return out


def mask_image():
    """Light field, dark rods: what a bright-field reference looks like."""
    yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]]
    image = np.full(SHAPE, 205.0)
    for r0, c0, r1, c1 in RODS:
        length = np.hypot(r1 - r0, c1 - c0)
        t = np.clip(((yy - r0) * (r1 - r0) + (xx - c0) * (c1 - c0)) / length ** 2, 0, 1)
        d = np.hypot(yy - (r0 + t * (r1 - r0)), xx - (c0 + t * (c1 - c0)))
        image -= 140.0 * np.exp(-0.5 * (d / 1.6) ** 2)
    image += 6.0 * np.sin(xx / 17.0)            # slow shading
    return np.clip(image, 0, 255).astype(np.uint8)


def write_movie(folder, seed=7):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]]
    sites = _on_rods(rng, 24)
    broad = [(rng.uniform(8, 88), rng.uniform(8, 120)) for _ in range(6)]
    dim = [(rng.uniform(8, 88), rng.uniform(8, 120)) for _ in range(8)]

    def spot(rc, amp, sigma):
        return amp * np.exp(-0.5 * (((xx - rc[1]) / sigma) ** 2 + ((yy - rc[0]) / sigma) ** 2))

    for frame in range(FRAMES):
        image = rng.normal(100, 3, SHAPE)
        for rc in sites:
            if rng.random() < 0.18:
                image += spot((rc[0] + rng.normal(0, 0.3), rc[1] + rng.normal(0, 0.3)),
                              rng.uniform(900, 3200), rng.uniform(1.05, 1.5))
        for rc in broad:
            if rng.random() < 0.25:
                image += spot(rc, rng.uniform(600, 1100), rng.uniform(3.2, 4.2))
        for rc in dim:
            if rng.random() < 0.3:
                image += spot(rc, rng.uniform(40, 70), 1.2)
        Image.fromarray(np.maximum(image, 0).astype(np.uint16)).save(
            os.path.join(folder, f"{frame:04d}.tif"))
    Image.fromarray(mask_image()).save(os.path.join(folder, "mask.tif"))


def settings_for(root):
    settings = dict(cfg.DEFAULTS)
    settings.update(
        src=root, out=os.path.join(root, "output"), datasets=[DATASET],
        dataset_paths=f"{DATASET}={DATASET}", signal=DATASET, control="",
        fluorophores=["Rz"], active_fluorophore="Rz", concentrations=[100.0],
        start=1, stop=FRAMES, bkg_back=1, bkg_fwd=1, use_drift=False, workers=1,
        chunk_auto=False, chunk=30, k=4.0, show_figs=False, log_frames=False,
        engine="matlab", auto_matlab_fig=False, use_recon=False, err_min=0.0)
    return settings


def build(root, thresholds=(4.0,)):
    """The movie and mask under ``root``, and 1a run at each threshold.
    Returns (settings, [(k, returncode, output tail)])."""
    folder = os.path.join(root, DATASET)
    os.makedirs(folder, exist_ok=True)
    write_movie(folder)
    settings = settings_for(root)
    runs = []
    for k in thresholds:
        config = os.path.join(root, f"config_{k:g}.json")
        with open(config, "w", encoding="utf-8") as stream:
            json.dump(dict(settings, k=k), stream)
        env = dict(os.environ, SAFI_CONFIG=config, PYTHONIOENCODING="utf-8")
        run = subprocess.run([sys.executable, "step3a_detect.py"], cwd=CODE, env=env,
                             capture_output=True, text=True, encoding="utf-8",
                             errors="replace", timeout=600, check=False)
        runs.append((k, run.returncode, (run.stdout + run.stderr)[-800:]))
    return settings, runs


def filter_values(settings, **extra):
    """The values a 1c request carries, whole field unless ``extra`` says."""
    import safi_step3_sweep  # noqa: F401  (keeps the import order of the panel)
    keys = (*cfg.FILTER_INPUTS, *cfg.SAMPLE_INPUTS, "fit_max", "fig2_marker_size",
            "fig2_mask_brightness", "fig2_mask_contrast", "delta_nm", "step_size1",
            "step_pixel_size")
    values = {key: settings[key] for key in keys}
    values.update({"mask_whole_im": True, "analysis_rois_by_dataset": {},
                   "analysis_roi_index": 0, "par_frame_select": [0, 0]})
    values.update(extra)
    return values
