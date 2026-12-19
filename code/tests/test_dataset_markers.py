"""Manual drift markers may be stored independently for each dataset."""
from __future__ import annotations

import os
import sys

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_drift  # noqa: E402


checks = []
resolve = getattr(safi_drift, "marker_coords_for_dataset", None)
checks.append(("dataset marker resolver exists", resolve is not None))

if resolve is not None:
    old_get = safi_drift.cfg.get
    values = {
        "drift_coords": "9,9",
        "drift_coords_by_dataset": {"10nM": "10,20", "50nM": "30,40"},
    }
    try:
        safi_drift.cfg.get = lambda key, *args: values.get(key, old_get(key, *args))
        checks.append(("10nM gets its own marker", resolve("10nM") == "10,20"))
        checks.append(("50nM gets its own marker", resolve("50nM") == "30,40"))
        try:
            resolve("PBS")
            missing_rejected = False
        except getattr(safi_drift, "DriftMarkerError", RuntimeError) as exc:
            missing_rejected = "PBS" in str(exc) and "尚未手动标点" in str(exc)
        checks.append(("missing dataset marker is rejected clearly", missing_rejected))

        values["drift_coords_by_dataset"] = {}
        checks.append(("legacy shared marker remains supported",
                       resolve("PBS") == "9,9"))
    finally:
        safi_drift.cfg.get = old_get

bad = sum(not passed for _, passed in checks)
for name, passed in checks:
    print("  " + ("ok  " if passed else "FAIL") + name)
sys.exit(1 if bad else 0)
