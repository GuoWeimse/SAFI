"""A blank output field means the data root itself (MATLAB data_output)."""
import os
import sys
import tempfile

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_config as cfg  # noqa: E402


with tempfile.TemporaryDirectory() as root:
    explicit = os.path.join(root, "chosen")
    checks = [
        ("blank output resolves to the data root itself",
         cfg.resolve_out_dir(root, "") == os.path.abspath(root)),
        ("whitespace output resolves to the data root itself",
         cfg.resolve_out_dir(root, "  ") == os.path.abspath(root)),
        ("explicit output is preserved",
         cfg.resolve_out_dir(root, explicit) == explicit),
    ]

bad = sum(not ok for _, ok in checks)
for name, ok in checks:
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
print(f"\n{len(checks)-bad}/{len(checks)} output-default checks passed")
raise SystemExit(1 if bad else 0)
