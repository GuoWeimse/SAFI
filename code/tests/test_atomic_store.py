"""Scientific NPZ products replace their target only after a complete write."""
import os
import sys
import tempfile

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_store as store  # noqa: E402


checks = []


def check(name, condition):
    checks.append((name, bool(condition)))


with tempfile.TemporaryDirectory() as td:
    target = os.path.join(td, "result.mat")
    store.safi_mat.save(target, value=np.array([1]))
    original = store.safi_mat.save

    def fail_after_write(file, **payload):
        file.write(b"incomplete")
        raise OSError("simulated interruption")

    store.safi_mat.save = fail_after_write
    try:
        store._atomic_savez(target, {"value": np.array([2])})
        interrupted = False
    except OSError:
        interrupted = True
    finally:
        store.safi_mat.save = original

    with store.safi_mat.load(target) as z:
        old_intact = z["value"].tolist() == [1]
    leftovers = [name for name in os.listdir(td) if name != "result.mat"]
    check("interruption propagates", interrupted)
    check("old target remains readable", old_intact)
    check("temporary file is removed", not leftovers)

    calls = []
    original_atomic = store._atomic_savez
    store._atomic_savez = lambda path, payload: calls.append((path, payload))
    try:
        store.save("step1", "survey_test", {"value": np.array([1])}, out=td)
        store.save_particle_draft([[1, 2]], "draft-hash", out=td)
        store.save_particle_master([[1, 2]], [1], [True], "draft-hash", out=td)
    finally:
        store._atomic_savez = original_atomic
    check("all three scientific save paths share atomic writer", len(calls) == 3)

bad = sum(not ok for _, ok in checks)
for name, ok in checks:
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
print(f"\n{len(checks)-bad}/{len(checks)} atomic-store checks passed")
raise SystemExit(1 if bad else 0)
