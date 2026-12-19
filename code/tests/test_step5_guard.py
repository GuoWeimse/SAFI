"""Step 5 guards invalid registration without rejecting supported drift."""
import os
import sys
import tempfile
import io
from contextlib import redirect_stdout

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
os.chdir(CODE)

import step5_paired as s5  # noqa: E402


def run_with(**changes):
    saved = {name: getattr(s5, name) for name in changes}
    try:
        for name, value in changes.items():
            setattr(s5, name, value)
        return s5.main()
    finally:
        for name, value in saved.items():
            setattr(s5, name, value)


bad = 0
old_out = s5.OUT
with tempfile.TemporaryDirectory() as td:
    s5.OUT = td
    old_get = s5.cfg.get
    old_check = s5.check_reference
    try:
        s5.cfg.get = lambda key, *a, **k: True if key == "use_drift" else old_get(key, *a, **k)
        s5.check_reference = lambda: "reference sentinel"
        capture = io.StringIO()
        with redirect_stdout(capture):
            code = s5.main()
        ok = code == 2 and "reference sentinel" in capture.getvalue()
        print("  " + ("ok  " if ok else "FAIL")
              + " use_drift reaches normal step5 validation")
        bad += not ok
    finally:
        s5.cfg.get = old_get
        s5.check_reference = old_check

    ok = run_with(
        check_reference=lambda: None,
        registration_shift=lambda *a: ((0, 0), s5.MIN_CORR - 0.01),
        OUT=td,
    ) == 2
    print("  " + ("ok  " if ok else "FAIL") + " low registration correlation stops step5")
    bad += not ok
s5.OUT = old_out

# No-control mode still needs signal + reference, but must not require a
# fictional control dataset before it can create registration and a draft.
saved = (s5.DATASETS, s5.SIGNAL, s5.CONTROL, s5.REFERENCE, s5.HAS_CONTROL)
try:
    s5.DATASETS, s5.SIGNAL = ["50nM"], "50nM"
    s5.CONTROL, s5.REFERENCE, s5.HAS_CONTROL = "", "50nM", False
    ok = s5.check_reference() is None
finally:
    s5.DATASETS, s5.SIGNAL, s5.CONTROL, s5.REFERENCE, s5.HAS_CONTROL = saved
print("  " + ("ok  " if ok else "FAIL") + " no-control reference validation")
bad += not ok


class FakeArchive(dict):
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


old_load, old_movie = s5.store.load, s5.store.movie_id
old_k = s5.cfg.k_for_dataset
try:
    saved_drift = [[0.0, 0.0], [0.25, -0.5], [0.5, -1.0], [0.75, -1.5]]
    s5.store.load = lambda *_a, **_k: (
        FakeArchive(start=10, stop=14, drift=s5.np.asarray(saved_drift)), {})
    s5.store.movie_id = lambda _dataset: {}
    s5.cfg.k_for_dataset = lambda _dataset: 7.0
    got = s5.load_frame_drift("sample", 11, 13)
    ok = s5.np.array_equal(got, s5.np.asarray(saved_drift)[1:3])
finally:
    s5.store.load, s5.store.movie_id = old_load, old_movie
    s5.cfg.k_for_dataset = old_k
print("  " + ("ok  " if ok else "FAIL") + " step3 drift is sliced by frame range")
bad += not ok

print(f"\n{4-bad}/4 passed")
sys.exit(1 if bad else 0)
