"""The runner discovers figures in dataset folders and reports relative paths."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from safi_qt.runner import png_stamps  # noqa: E402


with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    (root / "root.png").write_bytes(b"root")
    (root / "50nM").mkdir()
    (root / "50nM" / "diagnostic.png").write_bytes(b"nested")
    (root / "50nM" / "ignore.svg").write_bytes(b"svg")
    stamps = png_stamps(td)

checks = [
    ("root PNG is discovered", "root.png" in stamps),
    ("nested PNG is discovered", os.path.join("50nM", "diagnostic.png") in stamps),
    ("keys are relative for readable logs", all(not os.path.isabs(p) for p in stamps)),
    ("non-PNG sidecars are not previewed", len(stamps) == 2),
    ("stamps carry size and mtime for the after-step diff",
      all(len(v) == 2 for v in stamps.values())),
]

bad = sum(not ok for _, ok in checks)
for name, ok in checks:
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
print(f"\n{len(checks)-bad}/{len(checks)} passed")
sys.exit(1 if bad else 0)
