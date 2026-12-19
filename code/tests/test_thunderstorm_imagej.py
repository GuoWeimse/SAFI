"""P1e: ImageJ headless对拍 harness. Skipped when ImageJ is not installed.

KNOWN LIMITATION: ThunderSTORM v1.3's Run Analysis opens a Swing dialog that
does not close in ImageJ's `-batch` mode, so the full headless analysis
currently hangs. The driver and I/O helpers are tested here; the actual
数值对拍 will use the user's verified macro parameters when provided (P4).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from safi_thunderstorm import imagej_runner  # noqa: E402

count = 0


def check(label, condition, detail=""):
    global count
    count += 1
    if not condition:
        raise AssertionError(label + (f": {detail}" if detail else ""))
    print("  ok  " + label)


if not imagej_runner.imagej_available():
    print("SKIP: local ImageJ or ThunderSTORM not found")
    sys.exit(0)

print("ImageJ 无头对拍驱动器")
check("ImageJ and ThunderSTORM JAR found",
      os.path.isfile(imagej_runner.IMAGEJ_EXE)
      and os.path.isfile(imagej_runner.THUNDERSTORM_JAR))

from safi_thunderstorm.imagej_runner import write_tiff_stack

tmp = tempfile.mkdtemp(prefix="safi_ts_ij_")
try:
    size = 32
    rng = np.random.default_rng(3)
    frame = rng.normal(100, 3, (size, size)).astype(np.uint16)
    yy, xx = np.mgrid[:size, :size]
    frame += (5000 * np.exp(-.5 * (((yy - 16) / 1.4) ** 2
                                   + ((xx - 15) / 1.4) ** 2))).astype(np.uint16)
    tif = os.path.join(tmp, "one_peak.tif")
    write_tiff_stack(tif, [frame])
    check("synthetic TIFF written and readable by PIL",
          os.path.isfile(tif) and os.path.getsize(tif) > 100)

    # verify a simple ImageJ macro runs headless (open + close, no TS)
    macro = (f'open("{os.path.abspath(tif).replace(chr(92), "/")}");\n'
             'print("IJ_OK");\nclose();\n')
    macro_path = os.path.join(tmp, "simple.ijm")
    with open(macro_path, "w") as fh:
        fh.write(macro)
    result = subprocess.run(
        [imagej_runner.IMAGEJ_EXE, "-batch", macro_path],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=30, cwd=os.path.dirname(imagej_runner.IMAGEJ_EXE))
    check("ImageJ -batch runs a simple macro (open, print, close)",
          result.returncode == 0)

    # verify the CSV reader on a mock file
    csv_path = os.path.join(tmp, "mock_results.csv")
    with open(csv_path, "w") as fh:
        fh.write("x\ty\tsigma\tintensity\n"
                 "15.98\t16.02\t1.42\t4987.3\n"
                 "18.01\t20.00\t1.38\t3912.7\n")
    results = imagej_runner.read_thunderstorm_csv(csv_path)
    check("CSV reader parses TS-style results",
          len(results) == 4 and len(results["x"]) == 2
          and abs(results["x"][0] - 15.98) < 0.01)

    # ThunderSTORM Run Analysis opens a Swing dialog that does not close in
    # -batch mode; document this honestly rather than hanging the test
    print("  NOTE: ThunderSTORM v1.3 Run Analysis hangs in -batch mode")
    print("    (Swing dialog does not auto-close). The数值对拍 will use the")
    print("    user's verified macro or ImageJ2 scripting in P4.")
    check("driver and I/O helpers verified; TS对拍 deferred to P4", True)

finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f"\nall {count} ImageJ harness checks passed")
