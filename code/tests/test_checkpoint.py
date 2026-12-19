"""Crash-safe detector chunk checkpoints."""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_run  # noqa: E402
import safi_config as cfg  # noqa: E402

checks = []


def check(name, condition):
    checks.append((name, bool(condition)))


base = dict(cfg.DEFAULTS)
movie = {"kind": "tiff", "n_frames": 100, "first_sha": "a",
         "last_sha": "b", "shape": [512, 512], "dtype": "uint16"}
marker = dict(base, use_drift=True, drift_method="marker",
              drift_coords="492.8,2.1", drift_stride=1000)
xcorr = dict(marker, drift_method="xcorr", drift_coords="", drift_stride=250)
check("drift choice does not invalidate detector checkpoints",
      cfg.detection_fingerprint(movie, marker)
      == cfg.detection_fingerprint(movie, xcorr))
changed_k = dict(marker, k=8.0)
check("detection threshold changes detector checkpoint",
      cfg.detection_fingerprint(movie, marker)
      != cfg.detection_fingerprint(movie, changed_k))
changed_movie = dict(movie, last_sha="different")
check("movie content changes detector checkpoint",
      cfg.detection_fingerprint(movie, marker)
      != cfg.detection_fingerprint(changed_movie, marker))
# D-050: 1a detects the whole field from the panel; drawing ROIs (cut out
# from 1c on) or changing NN (ROI editor preview only) must not throw away
# identical detector chunks -- while ROI-restricted detection still keys them
rois = {"__batch__": [{"id": 1, "center": [10, 10], "size": [5, 5], "angle": 0}]}
whole = dict(base, mask_whole_im=True)
check("ROIs drawn but detected whole-field keep the whole-field key",
      cfg.detection_fingerprint(movie, whole)
      == cfg.detection_fingerprint(movie, dict(whole, analysis_rois_by_dataset=rois,
                                                par_frame_select=[1, 1])))
check("NN (preview frames) never changes the detector key",
      cfg.detection_fingerprint(movie, whole)
      == cfg.detection_fingerprint(movie, dict(whole, nn_frames=37)))
check("with no ROI drawn the key is what it was before (old checkpoints still match)",
      cfg.detection_fingerprint(movie, base) == cfg.detection_fingerprint(movie, whole))
restricted = dict(base, mask_whole_im=False, analysis_rois_by_dataset=rois)
check("detection restricted to ROIs still keys them",
      cfg.detection_fingerprint(movie, restricted)
      != cfg.detection_fingerprint(movie, dict(restricted, analysis_rois_by_dataset={})))


with tempfile.TemporaryDirectory() as tmp:
    # A chunk covers a whole threshold set now: _worker fits every threshold on
    # one shared read, so a checkpoint holds {threshold: (events, raw, bk, n)}
    # and its identity names the set.
    tag = safi_run._threshold_tag([7.0])
    path = safi_run._checkpoint_path(tmp, "abc123", "100nM", tag, 200, 350)
    expected = {"run_key": "abc123", "dataset": "100nM", "thresholds": [7.0],
                "lo": 200, "hi": 350}
    one = (np.array([[200.0, 1.0]]), 4,
           np.array([[200., 4., 1., 1., 7., 0., 1.]]), 150)
    result = {7.0: one}
    safi_run._save_checkpoint(path, expected, result)
    loaded = safi_run._load_checkpoint(path, expected)
    check("checkpoint written", os.path.isfile(path))
    check("checkpoint arrays roundtrip", loaded is not None
          and np.array_equal(loaded[7.0][0], one[0])
          and loaded[7.0][1] == 4
          and np.array_equal(loaded[7.0][2], one[2])
          and loaded[7.0][3] == 150)
    check("temporary file removed", not any(name.startswith(".safi_chunk_")
                                              for name in os.listdir(os.path.dirname(path))))
    check("identity mismatch rejected", safi_run._load_checkpoint(
        path, dict(expected, thresholds=[8.0])) is None)
    with open(path, "wb") as fh:
        fh.write(b"interrupted")
    check("corrupt checkpoint rejected", safi_run._load_checkpoint(path, expected) is None)

with tempfile.TemporaryDirectory() as tmp:
    class Source:
        shape = (50, 8, 8)
        def __len__(self):
            return 50

    class InlinePool:
        def __init__(self, **_kwargs):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *_args):
            return False
        def map(self, fn, jobs):
            return [fn(job) for job in jobs]

    calls = []
    def result_for(job):
        """Stand in for _worker, which now returns one entry per threshold."""
        lo, hi, thresholds = job[1], job[2], job[3]
        calls.append((lo, hi))
        out = {}
        for k in thresholds:
            event = np.zeros((1, len(safi_run.sd.COLUMNS)))
            event[0, safi_run.sd.COL["frame"]] = lo
            out[float(k)] = (event, 1, np.empty((0, 7)), hi - lo)
        return out

    old = (safi_run.sio.open_source, safi_run.store.dataset_path,
           safi_run.ProcessPoolExecutor, safi_run._worker)
    try:
        safi_run.sio.open_source = lambda _path: Source()
        safi_run.store.dataset_path = lambda _name: "movie"
        safi_run.ProcessPoolExecutor = InlinePool
        safi_run._worker = result_for
        key = "resume60"
        resume_tag = safi_run._threshold_tag([7.0])
        for lo in (0, 10, 20):
            identity = {"run_key": key, "dataset": "sample",
                        "thresholds": [7.0], "lo": lo, "hi": lo + 10}
            safi_run._save_checkpoint(
                safi_run._checkpoint_path(tmp, key, "sample", resume_tag,
                                          lo, lo + 10),
                identity, result_for(("movie", lo, lo + 10, (7.0,))))
        calls.clear()
        resumed, info = safi_run.run(
            "sample", 7, 0, 50, n_workers=1, chunk=10, mask_sz=13,
            pixel_nm=160, mode="a-c", seg_sz=None, bkg_mode="none", quiet=True,
            checkpoint_key=key, checkpoint_root=tmp)
        check("resume executes remaining 40 percent", calls == [(30, 40), (40, 50)])
        check("resume merges all chunks", info["frames"] == 50 and len(resumed) == 5
              and resumed[:, safi_run.sd.COL["frame"]].tolist() == [0, 10, 20, 30, 40])
    finally:
        (safi_run.sio.open_source, safi_run.store.dataset_path,
         safi_run.ProcessPoolExecutor, safi_run._worker) = old

bad = sum(not ok for _, ok in checks)
for name, ok in checks:
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
print(f"\n{len(checks)-bad}/{len(checks)} passed")
sys.exit(1 if bad else 0)
