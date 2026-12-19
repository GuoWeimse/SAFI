"""Multi-concentration products remain aligned by frozen particle id."""
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import step8_concentration as s8  # noqa: E402

records = [
    {"name": "10a", "concentration": 10.0, "ids": np.array([2, 1]),
     "rates": np.array([.2, .1]), "counts": np.array([20, 10]), "duration": 100.0},
    {"name": "10b", "concentration": 10.0, "ids": np.array([1, 2]),
     "rates": np.array([.12, .22]), "counts": np.array([12, 22]), "duration": 100.0},
    {"name": "50", "concentration": 50.0, "ids": np.array([1, 2]),
     "rates": np.array([.3, .4]), "counts": np.array([30, 40]), "duration": 100.0},
]

ids, conc, rates, counts, duration = s8.assemble_series(records)
checks = [
    ("stable id order", ids.tolist() == [1, 2]),
    ("duplicate concentration retained", conc.tolist() == [10.0, 10.0, 50.0]),
    ("rates aligned by id", np.allclose(rates, [[.1, .12, .3], [.2, .22, .4]])),
    ("counts aligned by id", counts.tolist() == [[10, 12, 30], [20, 22, 40]]),
    ("duration per acquisition", duration.tolist() == [100, 100, 100]),
]
try:
    s8.assemble_series(records[:-1] + [{**records[-1], "ids": np.array([1, 3])}])
    mismatch = False
except ValueError as exc:
    mismatch = "颗粒 ID" in str(exc)
checks.append(("particle mismatch rejected", mismatch))

for values, expected in [
        ([0, 10, 50], "至少需要 4 组"),
        ([0, 10, 10, 50], None),
        ([0, 10, np.nan, 50], "至少需要 4 组"),
        ([0, 0, 10, 10], "3 个不同浓度")]:
    try:
        s8.validate_sampling(values)
        message = None
    except ValueError as exc:
        message = str(exc)
    checks.append((f"sampling {values}",
                   message is None if expected is None else expected in (message or "")))

bad = sum(not ok for _, ok in checks)
for name, ok in checks:
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
print(f"\n{len(checks)-bad}/{len(checks)} passed")
sys.exit(1 if bad else 0)
