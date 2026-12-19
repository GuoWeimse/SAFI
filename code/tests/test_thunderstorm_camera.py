"""P2d: camera digital↔photon conversion."""
from __future__ import annotations

import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from safi_thunderstorm.camera import Camera  # noqa: E402
from safi_thunderstorm import fitting as ft  # noqa: E402
from safi_thunderstorm import psf as tp  # noqa: E402

count = 0


def check(label, condition, detail=""):
    global count
    count += 1
    if not condition:
        raise AssertionError(label + (f": {detail}" if detail else ""))
    print("  ok  " + label)


print("Camera 转换")
camera = Camera(offset=100.0, gain=4.56)
check("to_photons subtracts offset and divides gain",
      abs(camera.to_photons(np.array([104.56]))[0] - 1.0) < 1e-12)
check("to_digital inverts to_photons",
      abs(camera.to_digital(camera.to_photons(np.array([550.3])))[0]
          - 550.3) < 1e-9)
check("negative photons when below offset",
      camera.to_photons(np.array([50.0]))[0] < 0)
try:
    Camera(gain=0)
except ValueError:
    print("  ok  zero gain rejected")
else:
    raise AssertionError("gain=0 should be rejected")

print("Camera.from_config")
camera2 = Camera.from_config({"cam_gain": 300.0, "cam_sens": 67.12,
                              "cam_qe": 0.97})
expected_gain = 300.0 / (67.12 * 0.97)
check("effective gain = cam_gain / (sens * qe)",
      abs(camera2.gain - expected_gain) < 1e-6,
      f"{camera2.gain} vs {expected_gain}")

print("MLE with camera conversion")
model = tp.SymmetricGaussianPSF(1.5)
size = 15
xg, yg = ft.square_grids(size)
# synthesize a molecule in photon space, then convert to ADU
truth = np.zeros(11)
truth[tp.X], truth[tp.Y], truth[tp.SIGMA] = 7.4, 7.6, 1.5
truth[tp.INTENSITY], truth[tp.OFFSET] = 4000.0, 20.0
values_photon = model.get_value(truth, xg, yg)
values_adu = camera.to_digital(values_photon)
sub = ft.SubImage(xg, yg, values_adu, size // 2, size // 2)
check("sub_image starts in DIGITAL units", sub.units == "DIGITAL")
camera.convert_subimage(sub, "PHOTON")
check("sub_image converted to PHOTON", sub.units == "PHOTON")
check("photon values match the original synthesis",
      np.abs(sub.values - values_photon).max() < 0.01)

# MLE fit on photon-converted data should recover the molecule
from safi_thunderstorm.fitting import MLEFitter
fit = MLEFitter(model).fit(sub)
check("MLE on photon-converted data recovers position",
      abs(fit["x"] - 7.4) < 0.1 and abs(fit["y"] - 7.6) < 0.1, str(fit))

print("molecule unit conversion")
mol = {"x": 7.4, "y": 7.6, "intensity": 4000.0, "offset": 20.0,
       "bkgstd": 5.0}
camera.convert_molecule_units(mol, "PHOTON", "DIGITAL")
check("intensity converted to digital",
      abs(mol["intensity"] - (4000.0 * 4.56)) < 1.0)
check("offset converted with camera offset",
      abs(mol["offset"] - (20.0 * 4.56 + 100.0)) < 1.0)
camera.convert_molecule_units(mol, "DIGITAL", "PHOTON")
check("round-trip back to photon values",
      abs(mol["intensity"] - 4000.0) < 1.0
      and abs(mol["offset"] - 20.0) < 1.0)

print(f"\nall {count} camera checks passed")
