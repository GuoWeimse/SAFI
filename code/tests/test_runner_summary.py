"""Skipped test entries are not passed test entries."""
import os
import sys

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import run_tests  # noqa: E402


rows = [
    ("pass.py", "ok", "ok", 1.0),
    ("skip.py", "skip", "needs data", 0.0),
    ("fail.py", "FAIL", "bad", 2.0),
]
counts = run_tests.summary_counts(rows)
checks = [
    ("counts passed", counts["passed"] == 1),
    ("counts skipped", counts["skipped"] == 1),
    ("counts failed", counts["failed"] == 1),
    ("counts total", counts["total"] == 3),
]
bad = sum(not ok for _, ok in checks)
for name, ok in checks:
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
print(f"\n{len(checks)-bad}/{len(checks)} runner-summary checks passed")
raise SystemExit(1 if bad else 0)
