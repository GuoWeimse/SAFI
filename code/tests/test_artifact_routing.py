"""Flat MATLAB-style output layout, with legacy nested layouts still readable."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_config as cfg  # noqa: E402
import safi_store as store  # noqa: E402


def config(**changes):
    value = dict(cfg.DEFAULTS)
    value.update(changes)
    return value


checks = []
checks.append(("plain dataset name is unchanged",
               store.safe_dataset_name("50nM") == "50nM"))
changed = store.safe_dataset_name("group/50nM")
checks.append(("unsafe name is sanitized and disambiguated",
               changed.startswith("group_50nM_")
               and len(changed.rsplit("_", 1)[1]) == 6))

with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    base = config()
    checks.extend([
        ("dataset and aggregate products share the flat output root",
         Path(store.dataset_root("50nM", td)) == root
         and Path(store.result_dir("step3", td, "50nM")) == root
         and Path(store.figure_dir("step3", td, "50nM")) == root
         and Path(store.result_dir("step8", td)) == root
         and Path(store.figure_dir("step8", td)) == root),
    ])
    path = store.save("step1", "survey_50nM", {"x": np.array([1])},
                      cfg_dict=base, out=td, dataset="50nM")
    checks.append(("dataset product writes directly into the output root",
                   Path(path).parent == root))

    aggregate = store.save("step2", "fit", {"x": np.array([1])},
                           cfg_dict=base, out=td)
    checks.append(("aggregate product writes directly into the output root",
                   Path(aggregate).parent == root))

    # A product written under the old per-dataset nested layout stays readable.
    legacy_dir = root / "datasets" / "50nM" / "results" / "step1"
    legacy_dir.mkdir(parents=True)
    legacy = store.save("step1", "survey_legacy", {"x": np.array([7])},
                        cfg_dict=base, out=str(legacy_dir), dataset="50nM")
    z, _ = store.load("step1", "survey_legacy", cfg_dict=base, out=td,
                      dataset="50nM")
    with z:
        legacy_value = int(z["x"][0])
    checks.append(("legacy nested product is still found by name",
                   legacy_value == 7
                   and Path(legacy).parent == legacy_dir))

    # A product written when blank output meant <src>/output stays readable.
    old_default_dir = root / "output" / "datasets" / "50nM" / "results" / "step1"
    old_default_dir.mkdir(parents=True)
    store.save("step1", "survey_olddefault", {"x": np.array([9])},
               cfg_dict=base, out=str(old_default_dir), dataset="50nM")
    z, _ = store.load("step1", "survey_olddefault", cfg_dict=base, out=td,
                      dataset="50nM")
    with z:
        old_default_value = int(z["x"][0])
    checks.append(("product under the old <src>/output default is still found",
                   old_default_value == 9))

    # A fresh file in the flat root wins over a stale legacy copy.
    store.save("step1", "survey_prefer", {"x": np.array([2])},
               cfg_dict=base, out=td, dataset="50nM")
    store.save("step1", "survey_prefer", {"x": np.array([5])},
               cfg_dict=base, out=str(legacy_dir), dataset="50nM")
    z, _ = store.load("step1", "survey_prefer", cfg_dict=base, out=td,
                      dataset="50nM")
    with z:
        preferred = int(z["x"][0])
    checks.append(("flat output root wins over legacy nested copies",
                   preferred == 2))

    message = ""
    try:
        store.load("step1", "survey_absent", cfg_dict=base, out=td,
                   dataset="50nM")
    except store.MissingProduct as exc:
        message = str(exc)
    # by its run-page name since D-049: "step1" read as 1a/1b/1c to operators
    checks.append(("missing product error names the step and stem",
                   "survey_absent" in message and "步骤 2（概览投影）" in message))

    broken = root / "survey_broken.mat"
    broken.write_bytes(b"not a mat file")
    refused = False
    try:
        store.load("step1", "survey_broken", cfg_dict=base, out=td,
                   dataset="50nM")
    except store.InvalidProduct:
        refused = True
    checks.append(("unreadable product is refused, not ignored", refused))

bad = sum(not ok for _, ok in checks)
for name, ok in checks:
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
print(f"\n{len(checks)-bad}/{len(checks)} passed")
sys.exit(1 if bad else 0)
