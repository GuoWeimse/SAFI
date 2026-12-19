"""Per-dataset detection thresholds inherit safely and survive reordering."""
from __future__ import annotations

import os
import sys

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_config as cfg  # noqa: E402
import safi_projects as projects  # noqa: E402


checks = []


def check(name, ok):
    checks.append((name, bool(ok)))


base = dict(cfg.DEFAULTS, k=7.0, dataset_k="")
check("empty mapping inherits global k", cfg.k_for_dataset("A", base) == 7.0)

mapped = dict(base, dataset_k="A=6.5;B=8")
check("named overrides", cfg.k_for_dataset("A", mapped) == 6.5
      and cfg.k_for_dataset("B", mapped) == 8.0)
check("unmapped dataset inherits", cfg.k_for_dataset("C", mapped) == 7.0)

rows = [
    {"enabled": True, "name": "B", "path": "b", "concentration_nm": 50.0,
     "role": "sample", "reference": True, "threshold_k": 8.0},
    {"enabled": True, "name": "A", "path": "a", "concentration_nm": 10.0,
     "role": "sample", "reference": False, "threshold_k": None},
]
saved = projects.rows_to_config(rows, "multi", "without_control")
check("only explicit overrides are saved", saved["dataset_k"] == "B=8")
restored = projects.rows_from_config(dict(base, datasets=["A", "B"],
                                           dataset_paths="A=a;B=b",
                                           concentrations=[10.0, 50.0],
                                           signal="A", control="",
                                           reference_dataset="B",
                                           dataset_k=saved["dataset_k"]))
by_name = {row["name"]: row["threshold_k"] for row in restored}
check("reordering does not move thresholds", by_name == {"A": None, "B": 8.0})

for value in ("A=0", "A=-1", "A=nan", "A=inf", "broken"):
    try:
        cfg.k_for_dataset("A", dict(base, dataset_k=value))
        rejected = False
    except ValueError:
        rejected = True
    check(f"invalid mapping rejected: {value}", rejected)

bad = sum(not ok for _, ok in checks)
for name, ok in checks:
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
print(f"\n{len(checks)-bad}/{len(checks)} passed")
sys.exit(1 if bad else 0)
