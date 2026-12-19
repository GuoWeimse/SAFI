"""Every step must use the dataset's working threshold, never one global K."""
from __future__ import annotations

import os
import re
import sys
import tempfile

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_store as store  # noqa: E402
import step2_threshold as step2  # noqa: E402


checks = []


def check(name, ok):
    checks.append((name, bool(ok)))


config = {"k": 7.0, "dataset_k": "A=6;B=8"}
try:
    selected = step2.psf_working_thresholds(["A", "B", "C"], [5, 6, 7, 8, 9],
                                             config)
except AttributeError:
    selected = None
check("step2 uses each dataset working threshold",
      selected == {"A": 6.0, "B": 8.0, "C": 7.0})

files = ["step3_events.py", "step4_kinetics.py", "step5_paired.py",
         "step6_montage.py", "step7_autocorr.py", "step8_concentration.py",
         "crosscheck_enrich.py"]
for filename in files:
    source = open(os.path.join(CODE, filename), encoding="utf-8").read()
    check(f"{filename} resolves per-dataset k", "k_for_dataset" in source)
    check(f"{filename} has no module-level global K", "K = float(cfg.get(\"k\"))" not in source)

def save_calls(source):
    """The text of every store.save(...) call, parentheses balanced."""
    calls, start = [], source.find("store.save(")
    while start >= 0:
        depth, i = 0, start + len("store.save")
        while True:
            depth += {"(": 1, ")": -1}.get(source[i], 0)
            i += 1
            if depth == 0:
                break
        calls.append(source[start:i])
        start = source.find("store.save(", i)
    return calls


# D-053: a per-threshold product records the threshold it was made at as its
# config.k; without k= it records the panel's single k, which an
# events_rz100-405_th5.5 product showed as 6
per_threshold = 0
for filename in ("step3_events.py", "step4_kinetics.py", "step7_autocorr.py",
                 "step9_crosscorr.py"):
    source = open(os.path.join(CODE, filename), encoding="utf-8").read()
    for call in save_calls(source):
        # named by its threshold, or (1c's events, named through a variable)
        # carrying it as a "k" array
        if "_th{k:g}" in call or '"k": k' in call:
            per_threshold += 1
            check(f"{filename}: {call.split(',')[1].strip()} records its k",
                  re.search(r"\bk=k\b", call) is not None)
# 1a fitted, 1c events, step 4 bursts, step 7 autocorr, step 9 crosscorr
check("every per-threshold product save was found", per_threshold == 5)

with tempfile.TemporaryDirectory() as td:
    with_k = store.save("step3", "events_A_th5.5", {"value": np.array([1])},
                        out=td, cfg_dict={"k": 6.0, "dataset_k": "A=5.5"},
                        k=5.5)
    without = store.save("step3", "events_B_th6", {"value": np.array([1])},
                         out=td, cfg_dict={"k": 6.0, "dataset_k": "A=5.5"})
    meta_with, meta_without = store._read_meta(with_k), store._read_meta(without)
check("store.save(k=) records the product's threshold as config.k",
      meta_with["config"]["k"] == 5.5
      and meta_with["config"]["dataset_k"] == "A=5.5")
check("without k= the record keeps the configured k",
      meta_without["config"]["k"] == 6.0)

step4_source = open(os.path.join(CODE, "step4_kinetics.py"), encoding="utf-8").read()
step7_source = open(os.path.join(CODE, "step7_autocorr.py"), encoding="utf-8").read()
check("multi-dataset kinetics figure has no false single-k name",
      'f"kinetics_th{K:g}.png"' not in step4_source)
check("multi-dataset autocorr figure has no false single-k name",
      'f"autocorr_th{K:g}.png"' not in step7_source)

bad = sum(not ok for _, ok in checks)
for name, ok in checks:
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
print(f"\n{len(checks)-bad}/{len(checks)} passed")
sys.exit(1 if bad else 0)
