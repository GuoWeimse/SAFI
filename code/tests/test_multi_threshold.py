"""Multi-threshold detection must equal running each threshold on its own.

``s1_v9_iQpalm.m`` reads a segment once and loops ``th_all`` inside it.
``safi_run.run_multi`` does the same, so a sweep no longer re-reads and
re-subtracts the whole movie per threshold. The property that makes that a
refactor rather than a change of results is the one asserted here: the events
and the per-frame table for threshold k must be identical whether k was fitted
alongside others or alone.

Self-contained: the movie is synthesised, so this runs without the raw data.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import safi_config as cfg  # noqa: E402
import safi_run  # noqa: E402

passed = failed = 0


def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1
        print(f"  ok   {name}")
    else:
        failed += 1
        print(f"  FAIL {name}" + (f": {detail}" if detail else ""))


def synthetic_movie(path, n_frames=260, size=96, seed=7):
    """Gaussian spots on noise, bright enough to survive several thresholds."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    stack = rng.normal(500, 12, (n_frames, size, size))
    for f in range(n_frames):
        for _ in range(rng.integers(4, 9)):
            r, c = rng.integers(10, size - 10, 2)
            amplitude = rng.uniform(400, 2600)
            sigma = rng.uniform(1.5, 2.3)
            stack[f] += amplitude * np.exp(
                -((yy - r) ** 2 + (xx - c) ** 2) / (2 * sigma ** 2))
    np.save(path, np.clip(stack, 0, 65535).astype(np.uint16))
    return path


def test_multi_equals_single():
    folder = tempfile.mkdtemp(prefix="safi_multi_th_")
    movie = synthetic_movie(os.path.join(folder, "mv.npy"))
    thresholds = [6.0, 7.0, 8.5]
    # "none" keeps the two background margins out of it: this test is about the
    # threshold loop, and insitu would also exercise the margin arithmetic
    common = dict(quiet=True, chunk=120, n_workers=1, bkg_mode="none",
                  start=0, stop=-1)
    try:
        together = safi_run.run_multi(movie, thresholds, common.pop("start"),
                                      common.pop("stop"), **common)
        alone = {}
        for k in thresholds:
            alone[k] = safi_run.run(movie, k, 0, -1, quiet=True, chunk=120,
                                    n_workers=1, bkg_mode="none")

        check("every threshold came back", sorted(together) == thresholds,
              str(sorted(together)))
        for k in thresholds:
            ev_m, info_m = together[k]
            ev_s, info_s = alone[k]
            check(f"k={k:g} same event count", len(ev_m) == len(ev_s),
                  f"{len(ev_m)} vs {len(ev_s)}")
            check(f"k={k:g} events identical",
                  ev_m.shape == ev_s.shape
                  and np.array_equal(np.nan_to_num(ev_m), np.nan_to_num(ev_s)))
            check(f"k={k:g} raw candidates identical",
                  info_m["raw_candidates"] == info_s["raw_candidates"],
                  f"{info_m['raw_candidates']} vs {info_s['raw_candidates']}")
            check(f"k={k:g} per-frame table identical",
                  np.array_equal(np.nan_to_num(info_m["bkstats"]),
                                 np.nan_to_num(info_s["bkstats"])))
            check(f"k={k:g} frame count identical",
                  info_m["frames"] == info_s["frames"])

        # a different threshold really does give a different answer, or the
        # equality above would be vacuous
        counts = {k: len(together[k][0]) for k in thresholds}
        check("thresholds are not degenerate",
              len(set(counts.values())) > 1, str(counts))
        check("a higher threshold keeps fewer events",
              counts[6.0] >= counts[7.0] >= counts[8.5], str(counts))
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def test_one_read_per_chunk():
    """The whole point: N thresholds must not mean N movie reads."""
    folder = tempfile.mkdtemp(prefix="safi_multi_read_")
    movie = synthetic_movie(os.path.join(folder, "mv.npy"), n_frames=180)
    reads = {"n": 0}
    import safi_io as sio
    real_open = sio.open_source

    class Counting:
        def __init__(self, inner):
            self._inner = inner

        def read_range(self, a, b):
            reads["n"] += 1
            return self._inner.read_range(a, b)

        def __len__(self):
            return len(self._inner)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    try:
        sio.open_source = lambda p, *a, **kw: Counting(real_open(p, *a, **kw))
        # _worker takes a resolved seg_sz; "cfg" is run()'s sentinel and never
        # reaches a worker
        seg_sz = ((int(cfg.get("seg_row")), int(cfg.get("seg_col")))
                  if cfg.get("use_seg") else None)
        safi_run._worker((movie, 0, 180, (6.0, 7.0, 8.5), 13,
                          float(cfg.get("pixel_nm")), cfg.get("mode"),
                          cfg.get("fit_method"), seg_sz, "none", None,
                          "kstd", 500.0, None))
        check("three thresholds, one chunk read", reads["n"] == 1,
              f"{reads['n']} reads")
    finally:
        sio.open_source = real_open
        shutil.rmtree(folder, ignore_errors=True)


def test_checkpoint_round_trips_every_threshold():
    """A resumed chunk must bring back all its thresholds, not just one."""
    folder = tempfile.mkdtemp(prefix="safi_multi_ckpt_")
    try:
        result = {
            6.0: (np.arange(12, dtype=float).reshape(3, 4), 30,
                  np.zeros((3, 7)), 100),
            7.5: (np.arange(8, dtype=float).reshape(2, 4), 20,
                  np.ones((2, 7)), 100),
        }
        identity = {"run_key": "x", "dataset": "d",
                    "thresholds": [6.0, 7.5], "lo": 0, "hi": 100}
        path = safi_run._checkpoint_path(folder, "x", "d",
                                         safi_run._threshold_tag([6.0, 7.5]),
                                         0, 100)
        safi_run._save_checkpoint(path, identity, result)
        back = safi_run._load_checkpoint(path, identity)
        check("checkpoint reloads", back is not None)
        check("both thresholds present", sorted(back or {}) == [6.0, 7.5],
              str(sorted(back or {})))
        for k in (6.0, 7.5):
            check(f"k={k:g} events round-trip",
                  np.array_equal(back[k][0], result[k][0]))
            check(f"k={k:g} raw count round-trip", back[k][1] == result[k][1])

        # a checkpoint for a different threshold set must be rejected, not
        # partially reused -- that would drop or invent a threshold
        other = dict(identity, thresholds=[6.0])
        check("a different threshold set is rejected",
              safi_run._load_checkpoint(path, other) is None)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def main():
    for test in (test_multi_equals_single, test_one_read_per_chunk,
                 test_checkpoint_round_trips_every_threshold):
        try:
            test()
        except Exception as exc:
            global failed
            failed += 1
            print(f"  FAIL {test.__name__} raised "
                  f"{type(exc).__name__}: {exc}")
    total = passed + failed
    print(f"\n{passed}/{total} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
