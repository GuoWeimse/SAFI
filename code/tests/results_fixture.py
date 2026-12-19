"""A small multi-concentration experiment run through to step 5a, for the
results page's tests and screenshots (D-067).

Four movies of one field of view -- Rz 50 / 100 / 200 nM and a PBS control
-- in which the same sites on the three rods of ``workbench_fixture`` blink
more often as the concentration goes up. A fixed background texture (the
rods, faintly) is in every movie, the way a real field shows its sample, so
step 3 can register the movies. The real scripts run on it: 1a, 1c,
配准与固定颗粒（3）, 颗粒动力学（4）and 浓度拟合（5a）; nothing outside the
temporary folder is touched.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for path in (CODE, os.path.join(CODE, "tests")):
    if path not in sys.path:
        sys.path.insert(0, path)

import workbench_fixture as wf  # noqa: E402

#: name, concentration (nM), blink probability per frame, seed
DATASETS = (("Rz_50nM", 50.0, 0.10, 21), ("Rz_100nM", 100.0, 0.18, 22),
            ("Rz_200nM", 200.0, 0.26, 23), ("PBS", 0.0, 0.015, 24))
FRAMES = 120
SITES_SEED = 5
STEPS = ("step3a_detect.py", "step3c_filter.py", "step5_paired.py", "step4_kinetics.py",
         "step8_concentration.py")


def write_movie(folder, blink, seed):
    """The shared sites, blinking with probability ``blink`` per frame."""
    shape = wf.SHAPE
    sites = wf._on_rods(np.random.default_rng(SITES_SEED), 24)
    texture = 200.0 - wf.mask_image().astype(float)       # rods faintly bright
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:shape[0], :shape[1]]

    def spot(rc, amp, sigma):
        return amp * np.exp(-0.5 * (((xx - rc[1]) / sigma) ** 2 + ((yy - rc[0]) / sigma) ** 2))

    for frame in range(FRAMES):
        image = rng.normal(100, 3, shape) + 0.35 * texture
        for rc in sites:
            if rng.random() < blink:
                image += spot((rc[0] + rng.normal(0, 0.3), rc[1] + rng.normal(0, 0.3)),
                              rng.uniform(900, 3200), rng.uniform(1.05, 1.5))
        Image.fromarray(np.maximum(image, 0).astype(np.uint16)).save(
            os.path.join(folder, f"{frame:04d}.tif"))
    Image.fromarray(wf.mask_image()).save(os.path.join(folder, "mask.tif"))


def settings_for(root):
    names = [name for name, *_ in DATASETS]
    settings = dict(wf.settings_for(root))
    settings.update(
        datasets=names, dataset_paths=";".join(f"{n}={n}" for n in names),
        signal="Rz_100nM", control="PBS", reference_dataset="Rz_100nM",
        fluorophores=["Rz"] * len(names), active_fluorophore="Rz",
        concentrations=[conc for _n, conc, *_ in DATASETS],
        dataset_structure="multi", control_state="with_control",
        stop=FRAMES, enrich_draws=20, n_particles=60,
        particle_pick_percentile=60.0, particle_min_sep_px=4)
    return settings


def build(root, steps=STEPS):
    """The movies under ``root`` and ``steps`` run in order. Returns
    (settings, [(script, returncode, output tail)])."""
    for name, _conc, blink, seed in DATASETS:
        folder = os.path.join(root, name)
        os.makedirs(folder, exist_ok=True)
        write_movie(folder, blink, seed)
    settings = settings_for(root)
    config = os.path.join(root, "config.json")
    with open(config, "w", encoding="utf-8") as stream:
        json.dump(settings, stream)
    env = dict(os.environ, SAFI_CONFIG=config, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
    runs = []
    for script in steps:
        run = subprocess.run([sys.executable, script], cwd=CODE, env=env,
                             capture_output=True, text=True, encoding="utf-8",
                             errors="replace", timeout=900, check=False)
        runs.append((script, run.returncode, (run.stdout + run.stderr)[-1200:]))
        if run.returncode != 0:
            break
    return settings, runs


if __name__ == "__main__":
    import tempfile
    import time
    with tempfile.TemporaryDirectory() as tmp:
        start = time.time()
        _settings, done = build(os.path.join(tmp, "Pd@Pt_Rz"))
        for script, code, tail in done:
            print(script, code)
            if code:
                print(tail)
        print(f"{time.time() - start:.0f} s")
