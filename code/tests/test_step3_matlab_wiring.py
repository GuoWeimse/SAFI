"""Step 3 emits MATLAB sidecars on a tiny synthetic TIFF dataset."""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
from scipy.io import loadmat

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
import safi_config as cfg  # noqa: E402


with tempfile.TemporaryDirectory() as tmp:
    source = os.path.join(tmp, "Cy5_1nM")
    os.makedirs(source)
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[:64, :64]
    spot = 1800 * np.exp(-.5 * (((xx - 32.3) / 1.2) ** 2
                                 + ((yy - 31.7) / 1.4) ** 2))
    for frame in range(12):
        image = rng.normal(100, 3, (64, 64))
        if frame in (4, 5):
            image += spot
        Image.fromarray(np.maximum(image, 0).astype(np.uint16)).save(
            os.path.join(source, f"{frame:04d}.tif"))
    settings = dict(cfg.DEFAULTS)
    settings.update(src=tmp, out=os.path.join(tmp, "output"),
                    datasets=["Cy5_1nM"],
                    dataset_paths="Cy5_1nM=Cy5_1nM",
                    signal="Cy5_1nM", control="", fluorophores=["Cy5"],
                    active_fluorophore="Cy5", concentrations=[1.0],
                    start=1, stop=11, bkg_back=1, bkg_fwd=1,
                    use_drift=False, workers=1, chunk_auto=False, chunk=10,
                    mem_budget_mb=1024, k=4.0, show_figs=False,
                    log_frames=False)
    config_path = os.path.join(tmp, "config.json")
    Image.new("L", (64, 64), color=80).save(os.path.join(source, "mask.tif"))
    with open(config_path, "w", encoding="utf-8") as stream:
        json.dump(settings, stream)
    env = dict(os.environ, SAFI_CONFIG=config_path)
    result = subprocess.run([sys.executable, "step3a_detect.py"], cwd=CODE,
                            env=env, capture_output=True, text=True,
                            encoding="utf-8", errors="replace",
                            timeout=300, check=False)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    # stage 2 products live beside the frames now (MATLAB s1 saves into the
    # movie folder), so "output" holds the later stages only
    fit_files = glob.glob(os.path.join(source, "fitted_*.mat"))
    assert len(fit_files) == 1
    fit_stamp = os.stat(fit_files[0]).st_mtime_ns
    for limit in (500.0, 450.0):
        settings["sigma_max"] = limit
        with open(config_path, "w", encoding="utf-8") as stream:
            json.dump(settings, stream)
        result = subprocess.run([sys.executable, "step3c_filter.py"], cwd=CODE,
                                env=env, capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=300)
        assert result.returncode == 0, result.stdout + "\n" + result.stderr
        assert "不重新检测" in result.stdout
    assert os.stat(fit_files[0]).st_mtime_ns == fit_stamp
    npz = glob.glob(os.path.join(source, "events_Cy5_1nM_th4.mat"))
    assert len(npz) == 1, npz
    assert not glob.glob(os.path.join(tmp, "**", "*.npz"), recursive=True)
    matlab = os.path.dirname(npz[0])
    assert os.path.isfile(os.path.join(matlab, "XYZ_count_combo.mat"))
    data = loadmat(os.path.join(matlab, "XYZ_count_combo.mat"))
    assert data["XYZ_count_combo"].shape == (1, 1)
    assert data["XYZ_count_combo"][0, 0].shape[1] == 22
    assert data["XYZ_count_combo"][0, 0].shape[0] > 0
    print("3A once → 3B twice (plain-name overwrite), unchanged fitted MAT, no new NPZ: ok")

# 2a with analysis ROIs (mask_whole_im=0) on a TIFF folder. Only a .npy movie
# identity carries the frame shape, so this crashed before the first frame
# with "'NoneType' object is not subscriptable" (rz400, 2026-10-08).
with tempfile.TemporaryDirectory() as tmp:
    source = os.path.join(tmp, "Cy5_1nM")
    os.makedirs(source)
    rng = np.random.default_rng(7)
    for frame in range(12):
        image = rng.normal(100, 3, (64, 64))
        if frame in (4, 5):
            image += spot
        Image.fromarray(np.maximum(image, 0).astype(np.uint16)).save(
            os.path.join(source, f"{frame:04d}.tif"))
    settings.update(src=tmp, out=os.path.join(tmp, "output"),
                    sigma_max=500.0, mask_whole_im=False, par_frame_select=[0, 0],
                    analysis_rois_by_dataset={"Cy5_1nM": [
                        {"id": 1, "name": "A", "center": [32.0, 32.0],
                         "width_px": 20, "height_px": 20, "angle_deg": 0.0}]})
    config_path = os.path.join(tmp, "config.json")
    with open(config_path, "w", encoding="utf-8") as stream:
        json.dump(settings, stream)
    env = dict(os.environ, SAFI_CONFIG=config_path)
    result = subprocess.run([sys.executable, "step3a_detect.py"], cwd=CODE,
                            env=env, capture_output=True, text=True,
                            encoding="utf-8", errors="replace",
                            timeout=300, check=False)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    assert "分析区域：1 个 ROI" in result.stdout, result.stdout
    # a ROI run writes into its ROI<n>_<hex> sub-folder (D-028), so the
    # whole-field products beside the frames are not overwritten
    fitted = glob.glob(os.path.join(source, "ROI-A_*", "fitted_*.mat"))
    assert len(fitted) == 1, glob.glob(os.path.join(source, "**"), recursive=True)
    assert not glob.glob(os.path.join(source, "fitted_*.mat"))
    print("2a on a TIFF folder with analysis ROIs: ok")
