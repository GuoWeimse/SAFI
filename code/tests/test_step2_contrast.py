"""Step 2 contrasts every sample acquisition against the control."""
import os
import sys

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import step2_threshold as s2  # noqa: E402

passed = {"10nM": [1, 2], "50nM": [3, 4], "100nM": [5, 6], "PBS": [1, 2]}
rows = [{"name": name, "role": "control" if name == "PBS" else "sample"}
        for name in passed]
series = s2.contrast_series(passed, rows, "with_control", "PBS")
checks = [
    ("all samples contrasted", [item[0] for item in series]
     == ["10nM", "50nM", "100nM"]),
    ("ratio values", series[1][1] == [3.0, 2.0]),
    ("no control means no ratio", s2.contrast_series(
        passed, rows, "without_control", "") == []),
]

bad = sum(not ok for _, ok in checks)
for name, ok in checks:
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
print(f"\n{len(checks)-bad}/{len(checks)} passed")
sys.exit(1 if bad else 0)
