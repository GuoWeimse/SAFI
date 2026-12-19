"""Multi-ROI xcorr parsing, geometry, and deterministic recommendations."""
import os
import sys
import tempfile
import io
from contextlib import redirect_stdout

import numpy as np
from scipy import ndimage

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_config as cfg
import safi_drift as drift
import safi_mat


def config(**changes):
    value = dict(cfg.DEFAULTS)
    value.update(changes)
    return value


def check(label, condition):
    if not condition:
        raise AssertionError(label)
    print("  ok  " + label)


class Source:
    def __init__(self, frames, read_dtype=None, sensor_dtype=None):
        self.frames = frames
        self.shape = frames.shape
        self.read_dtype = read_dtype
        if sensor_dtype is not None:
            self.spec = type("Spec", (), {"dtype": np.dtype(sensor_dtype)})()

    def read_indices(self, indices):
        return np.asarray(self.frames[np.asarray(indices, int)], dtype=self.read_dtype)

    def read_range(self, start, stop):
        return np.asarray(self.frames[start:stop], dtype=self.read_dtype)


class ChunkedSource(Source):
    def __init__(self, frames, chunk):
        super().__init__(frames)
        self.chunk = chunk
        self.reads = []

    def read_range(self, start, stop):
        self.reads.append((start, stop))
        return np.concatenate([
            self.frames[i:min(i + self.chunk, stop)]
            for i in range(start, stop, self.chunk)
        ])


def textured_square(movie, centre, amplitude=1200):
    row, col = centre
    rr, cc = np.indices((48, 48))
    pattern = ((rr * 17 + cc * 29) % 37 - 18) * amplitude // 18
    movie[:, row - 24:row + 24, col - 24:col + 24] += pattern.astype(movie.dtype)


def rejected(fn, *args):
    try:
        fn(*args)
    except drift.DriftRoiError as exc:
        return str(exc)
    return ""


base = config(
    use_drift=True,
    drift_method="xcorr",
    drift_xcorr_rois_by_dataset={
        "A": [[64, 64], [64, 192], [192, 64]]
    },
)
moved = dict(base, drift_xcorr_rois_by_dataset={
    "A": [[65, 64], [64, 192], [192, 64]]
})
check("ROI coordinate changes step3 fingerprint",
      cfg.fingerprint("step3", cfg=base) != cfg.fingerprint("step3", cfg=moved))
check("ROI size changes step3 fingerprint",
      cfg.fingerprint("step3", cfg=base) !=
      cfg.fingerprint("step3", cfg=dict(base, drift_xcorr_roi_size_px=96)))
check("consistency tolerance changes step3 fingerprint",
      cfg.fingerprint("step3", cfg=base) !=
      cfg.fingerprint("step3", cfg=dict(base, drift_xcorr_consistency_px=0.4)))

parsed = drift.xcorr_rois_for_dataset("A", base)
check("dataset ROI resolver preserves row/column coordinates",
      np.array_equal(parsed, np.array([[64., 64.], [64., 192.], [192., 64.]])))
check("two ROI centres are rejected clearly",
      "3" in rejected(drift.validate_xcorr_rois, [[64, 64], [64, 192]],
                      (256, 256), 64))
check("four ROI centres are rejected clearly",
      "3" in rejected(drift.validate_xcorr_rois,
                      [[64, 64], [64, 192], [192, 64], [192, 192]],
                      (256, 256), 64))
check("overlapping 64 px boxes are rejected clearly",
      "重叠" in rejected(drift.validate_xcorr_rois,
                         [[64, 64], [64, 96], [192, 64]], (256, 256), 64))
check("centre at row 31 is rejected clearly",
      "上边界" in rejected(drift.validate_xcorr_rois,
                          [[31, 64], [64, 192], [192, 64]], (256, 256), 64))
check("centre at column 31 is rejected clearly",
      "左边界" in rejected(drift.validate_xcorr_rois,
                          [[64, 31], [64, 192], [192, 64]], (256, 256), 64))

rng = np.random.default_rng(0)
movie = np.full((12, 256, 256), 1000, dtype=np.int64)
for centre in ((64, 64), (64, 192), (192, 64)):
    textured_square(movie, centre)
# A saturated interior square, an interior square that blinks, and a vivid
# edge feature must all lose to the three stable non-overlapping candidates.
movie[:, 208:220, 208:220] = np.iinfo(np.uint16).max
for i in range(len(movie)):
    movie[i, 176:208, 104:152] = 1000 if i % 2 else 7000
edge_r, edge_c = np.indices((16, 16))
movie[:, 24:40, 120:136] += ((edge_r + edge_c) % 2 * 3000)
movie = np.clip(movie.astype(np.int64) + rng.integers(-2, 3, movie.shape),
                0, np.iinfo(np.uint16).max).astype(np.uint16)

float_sensor_source = Source(movie, read_dtype=np.float32, sensor_dtype=np.uint16)
rois, scores = drift.recommend_xcorr_rois(float_sensor_source, 0, len(movie),
                                           size=64, n=3)
check("fractional ROI size is rejected clearly",
      "偶数" in rejected(drift.recommend_xcorr_rois, Source(movie), 0,
                       len(movie), 64.5, 3))
check("non-three recommendation count is rejected clearly",
      "3" in rejected(drift.recommend_xcorr_rois, Source(movie), 0,
                      len(movie), 64, 1))
check("exactly three recommendations", rois.shape == (3, 2))
check("recommendations fit inside image",
      np.array_equal(drift.validate_xcorr_rois(rois, (256, 256), 64), rois))
check("recommendations keep one ROI edge from image boundary",
      bool(np.all(rois >= 64) and np.all(rois <= 192)))
check("saturated candidate is rejected",
      any(row["reason"] == "saturated" for row in scores))
check("float32 source records a nonzero saturated fraction",
      any(row["saturation_fraction"] > .02 for row in scores))
_, observed_ceiling_scores = drift.recommend_xcorr_rois(
    Source(movie, read_dtype=np.float32), 0, len(movie), size=64, n=3)
check("observed 16-bit float ceiling rejects saturation",
      any(row["reason"] == "saturated" for row in observed_ceiling_scores))
ordinary = np.full(movie.shape, 1000, dtype=np.int64)
checker = np.indices((48, 48)).sum(axis=0) % 2 * 3095
for row, col in ((64, 64), (64, 192), (192, 64)):
    ordinary[:, row - 24:row + 24, col - 24:col + 24] += checker
_, no_metadata_scores = drift.recommend_xcorr_rois(
    Source(ordinary.astype(np.uint16), read_dtype=np.float32), 0, len(movie),
    size=64, n=3)
check("ordinary 12-bit-bright float texture avoids false saturation",
      not any(row["reason"] == "saturated" for row in no_metadata_scores))
check("blinking candidate is rejected",
      any(row["reason"] == "blinking" for row in scores))
check("overlap candidate is suppressed",
      any(row["reason"] == "overlap" for row in scores))
check("selected candidates are stable textured regions",
      all(tuple(row["center"]) in {(64, 64), (64, 192), (192, 64)}
          for row in scores if row["selected"]))
check("selected scores are marked",
      all(row["reason"] == "selected" for row in scores if row["selected"]))

good = np.array([
    [[0.0, 0.0], [0.1, 0.0], [0.0, 0.1]],
    [[1.0, 0.5], [1.1, 0.5], [3.0, 3.0]],
])
result = drift.xcorr_consensus(good, np.ones(3, bool), tolerance=0.5)
check("one persistent outlier is removed",
      result["roi_valid"].tolist() == [True, True, False])
check("final curve is component median of retained ROIs",
      np.allclose(result["measured"], np.median(good[:, :2], axis=1)))

boundary = np.array([[[0.0, 0.0], [1.0, 0.0], [9.0, 9.0]]])
result = drift.xcorr_consensus(
    boundary, np.array([True, True, False]), tolerance=0.5)
check("residual exactly 0.5 px is retained",
      result["roi_valid"].tolist() == [True, True, False])


def consensus_rejected(curves, valid, tolerance=0.5):
    try:
        drift.xcorr_consensus(curves, valid, tolerance=tolerance)
    except drift.DriftConsensusError as exc:
        return exc
    return None


conflicting = np.array([[[0.0, 0.0], [2.0, 0.0], [9.0, 9.0]]])
exc = consensus_rejected(conflicting, np.array([True, True, False]))
check("two conflicting curves fail consensus",
      exc is not None and exc.detail["roi_valid"].sum() < 2)
exc = consensus_rejected(good, np.array([True, False, False]))
check("two quality-invalid ROIs fail consensus",
      exc is not None and exc.detail["roi_valid"].sum() < 2)

crossed = np.array([[[0.0, 0.0], [0.8, 0.6], [100.0, -100.0]]])
result = drift.xcorr_consensus(crossed, np.ones(3, bool), tolerance=0.5)
check("candidate-pair fallback retains crossed-median boundary pair",
      result["roi_valid"].tolist() == [True, True, False]
      and np.allclose(result["measured"], [[0.4, 0.3]])
      and np.isclose(result["max_disagreement_px"], 0.5))

exc = consensus_rejected(conflicting, np.array([True, True, False]),
                         tolerance=0.75)
check("consensus error reports configured tolerance",
      exc is not None and "0.75 px" in str(exc))

centres = np.array([[48, 48], [48, 144], [144, 48]], float)
sample_count = 9
known = np.column_stack([
    np.linspace(0.0, 0.8, sample_count),
    np.linspace(0.0, -0.6, sample_count),
])
base_image = ndimage.gaussian_filter(
    np.random.default_rng(22).normal(size=(192, 192)), 1.2)
shifted = np.stack([drift.fourier_shift(base_image, row, col)
                    for row, col in known])
direct = ChunkedSource(shifted, chunk=1)
tracked, detail = drift.track_xcorr_rois(
    direct, centres, 0, sample_count, stride=2, block=1, size=64,
    tolerance=0.5, detail=True)
check("known subpixel row/column shifts are recovered within 0.1 px",
      np.max(np.abs(tracked - known)) <= 0.1)
check("all three independent ROI curves are retained",
      detail["roi_valid"].tolist() == [True, True, True])
check("each sampled block is read once for all ROIs",
      direct.reads == [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)])
check("multi-ROI detail exposes the complete contract",
      {"samples", "per_roi", "roi_centres", "roi_size_px", "roi_valid",
       "roi_reasons", "roi_residual_px", "max_disagreement_px", "measured",
       "block"}.issubset(detail))

corrupted = shifted.copy()
for frame in range(4, sample_count):
    row, col = known[frame]
    corrupted[frame, 112:176, 16:80] = drift.fourier_shift(
        base_image[112:176, 16:80], row + 1.2, col)
outlier_source = ChunkedSource(corrupted, chunk=3)
recovered, outlier_detail = drift.track_xcorr_rois(
    outlier_source, centres, 0, sample_count, stride=2, block=1, size=64,
    tolerance=0.5, detail=True)
check("one corrupted ROI is rejected",
      outlier_detail["roi_valid"].tolist() == [True, True, False])
check("coherent outlier is rejected as inconsistent with median",
      outlier_detail["roi_reasons"][2] == "inconsistent with median")
check("other two ROIs recover drift within 0.1 px",
      np.max(np.abs(recovered - known)) <= 0.1)

flat = shifted.copy()
flat[4:, 112:176, 16:80] = 0.0
_, flat_detail = drift.track_xcorr_rois(
    ChunkedSource(flat, chunk=2), centres, 0, sample_count, stride=2,
    block=1, size=64, detail=True)
check("texture loss has the low texture rejection reason",
      flat_detail["roi_reasons"][2] == "low texture")

sensor_base = np.clip(20000 + base_image * 3000, 0, 60000).astype(np.uint16)
saturated_movie = np.repeat(sensor_base[None], 5, axis=0)
saturated_movie[2, 112:128, 16:32] = np.iinfo(np.uint16).max
_, saturated_detail = drift.track_xcorr_rois(
    Source(saturated_movie, sensor_dtype=np.uint16), centres, 0, 5,
    stride=2, block=2, size=64, detail=True)
check("raw clipped pixels remain saturated after block averaging",
      saturated_detail["roi_reasons"][2] == "saturated")
fully_saturated = np.repeat(sensor_base[None], 3, axis=0)
fully_saturated[:, 112:176, 16:80] = np.iinfo(np.uint16).max
_, fully_saturated_detail = drift.track_xcorr_rois(
    Source(fully_saturated, sensor_dtype=np.uint16), centres, 0, 3,
    stride=1, block=1, size=64, detail=True)
check("fully clipped ROI is reported as saturated rather than low texture",
      fully_saturated_detail["roi_reasons"][2] == "saturated")

chunked_a = ChunkedSource(shifted, chunk=1)
chunked_b = ChunkedSource(shifted, chunk=4)
curve_a, sampled_a = drift.track_xcorr_rois(
    chunked_a, centres, 0, sample_count, stride=2, block=3, size=64,
    detail=True)
curve_b, sampled_b = drift.track_xcorr_rois(
    chunked_b, centres, 0, sample_count, stride=2, block=3, size=64,
    detail=True)
check("read_range chunking does not change sampled ROI curves",
      np.allclose(sampled_a["per_roi"], sampled_b["per_roi"]))
check("read_range chunking does not change interpolated drift",
      np.allclose(curve_a, curve_b))

import safi_figures

saved_labels = []
saved_annotations = []
saved_roi_boxes = []
saved_roi_map_labels = []
saved_image_counts = []
original_save_figure = safi_figures.save_figure


def capture_labels(fig, path, dpi=120, matlab_data=False):
    legend = fig.axes[0].get_legend()
    saved_labels.extend(text.get_text() for text in legend.get_texts())
    saved_annotations.extend(text.get_text() for text in fig.axes[2].texts)
    image_axis = fig.axes[3]
    saved_image_counts.append(len(image_axis.images))
    saved_roi_boxes.extend((patch.get_xy(), patch.get_width(),
                            patch.get_height(), patch.get_fill())
                           for patch in image_axis.patches)
    saved_roi_map_labels.extend(text.get_text() for text in image_axis.texts)


safi_figures.save_figure = capture_labels
try:
    drift.plot_drift("unused", recovered, 0, 1.0, "xcorr",
                     detail=outlier_detail, image=np.ones((256, 256)))
finally:
    safi_figures.save_figure = original_save_figure
check("xcorr drift plot labels each ROI and the final median",
      {"ROI 1", "ROI 2", "ROI 3", "final median"}.issubset(saved_labels))
check("xcorr drift plot annotates rejection reason and disagreement",
      any("ROI 3: inconsistent with median" in text
          and "max disagreement" in text for text in saved_annotations))
expected_boxes = [((16., 16.), 64., 64., False),
                  ((112., 16.), 64., 64., False),
                  ((16., 112.), 64., 64., False)]
check("accepted diagnostic maps three labelled unfilled 64 px ROI boxes",
      saved_image_counts == [1]
      and saved_roi_boxes == expected_boxes
      and {"ROI 1", "ROI 2", "ROI 3"}.issubset(saved_roi_map_labels))
saved_labels.clear()
saved_roi_boxes.clear()
saved_roi_map_labels.clear()
saved_image_counts.clear()
safi_figures.save_figure = capture_labels
try:
    marker_detail = {"samples": detail["samples"],
                     "per_marker": detail["per_roi"][:, :2]}
    drift.plot_drift("unused", tracked, 0, 1.0, "marker", detail=marker_detail)
finally:
    safi_figures.save_figure = original_save_figure
check("marker plot labels remain unchanged",
      {"marker 1", "marker 2", "combined"}.issubset(saved_labels)
      and not any(label.startswith("ROI ") for label in saved_labels))
saved_labels.clear()
saved_roi_boxes.clear()
saved_roi_map_labels.clear()
saved_image_counts.clear()
safi_figures.save_figure = capture_labels
try:
    rejected_detail = dict(outlier_detail, measured=None,
                           reference_image=np.ones((256, 256)))
    drift.plot_drift("unused", None, 0, 1.0, "xcorr",
                     detail=rejected_detail,
                     image=rejected_detail["reference_image"])
finally:
    safi_figures.save_figure = original_save_figure
check("rejected xcorr legend does not fabricate a final median",
      {"ROI 1", "ROI 2", "ROI 3"}.issubset(saved_labels)
      and "final median" not in saved_labels)
check("rejected diagnostic keeps the reference image and ROI location map",
      saved_image_counts == [1] and saved_roi_boxes == expected_boxes
      and {"ROI 1", "ROI 2", "ROI 3"}.issubset(saved_roi_map_labels))


# Step 3 must reject a disputed drift before entering the expensive detector,
# while preserving enough numeric evidence to diagnose either outcome later.
import step3_events


def step3_result(measure_impl, datasets=("A",), bundle_impl=None):
    detail = {
        "roi_centres": np.array([[48., 48.], [48., 144.], [144., 48.]]),
        "samples": np.array([0.5, 1.5]),
        "per_roi": np.array([
            [[0., 0.], [0., 0.], [0., 0.]],
            [[0.2, -0.1], [0.25, -0.1], [1.5, 1.5]],
        ]),
        "measured": None,
        "roi_valid": np.array([True, False, False]),
        "roi_reasons": ["", "inconsistent with median", "low texture"],
        "roi_residual_px": np.array([[0., 0., 0.], [0.05, 0.05, 2.0]]),
        "max_disagreement_px": 2.0,
        "roi_size_px": 64,
        "reference_image": np.ones((256, 256)),
    }
    settings = dict(cfg.DEFAULTS)
    # this scenario is about drift plumbing; one filter pass keeps the
    # saved-product names single and the count assertions exact
    settings["sgm_flt"] = ""
    settings.update({
        "datasets": list(datasets), "use_drift": True, "drift_method": "xcorr",
        "drift_xcorr_rois_by_dataset": {
            name: detail["roi_centres"].tolist() for name in datasets},
        "workers": 1, "chunk_auto": False, "chunk": 2,
        "log_frames": False, "use_recon": False, "bkg_mode": "none",
    })
    order = []
    figure_paths = []
    detector_calls = []
    originals = {
        "globals": (step3_events.OUT, step3_events.START, step3_events.STOP,
                    step3_events.DATASETS),
        "get": step3_events.cfg.get,
        "k": step3_events.cfg.k_for_dataset,
        "fingerprint": step3_events.cfg.detection_fingerprint,
        "warn": step3_events.store.warn_legacy,
        "movie": step3_events.store.movie_id,
        "dataset_path": step3_events.store.dataset_path,
        "save": step3_events.store.save,
        "figure_dir": step3_events.store.figure_dir,
        "preflight": step3_events.safi_drift.preflight_marker_config,
        "measure": step3_events.safi_drift.measure,
        "run_multi": step3_events.safi_run.run_multi,
        "filter": step3_events.sd.apply_filter,
        "figure": safi_figures.save_figure,
        "exp_fit": step3_events.safi_matlab_export.export_fitted,
        "exp_bkg": step3_events.safi_matlab_export.export_background,
        "exp": step3_events.safi_matlab_export.export,
    }
    event = np.zeros((1, len(step3_events.sd.COLUMNS)))
    event[0, step3_events.C["frame"]] = 0
    event[0, step3_events.C["row"]] = 10
    event[0, step3_events.C["col"]] = 20
    event[0, step3_events.C["y_nm"]] = 1600
    event[0, step3_events.C["x_nm"]] = 3200
    with tempfile.TemporaryDirectory() as tmp:
        def get_setting(key, *args):
            return settings[key] if key in settings else originals["get"](key, *args)

        def save_product(step, stem, arrays, **kwargs):
            if stem.startswith("drift_diagnostic_"):
                order.append("save diagnostic")
            return originals["save"](step, stem, arrays, out=tmp,
                                     cfg_dict=settings, **kwargs)

        def run_detector(_dataset, thresholds, *_args, **_kwargs):
            order.append("detect")
            detector_calls.append(True)
            return {float(k): (event.copy(), {
                "start": 0, "stop": 2, "frames": 2, "seconds": 0.01,
                "raw_candidates": 1, "bkstats": np.zeros((0, 7)),
            }) for k in thresholds}

        step3_events.OUT, step3_events.START = tmp, 0
        step3_events.STOP, step3_events.DATASETS = 2, list(datasets)
        step3_events.cfg.get = get_setting
        step3_events.cfg.k_for_dataset = lambda _dataset, _cfg=None: 7.0
        step3_events.cfg.detection_fingerprint = lambda _movie: "detector-key"
        step3_events.store.warn_legacy = lambda _out: None
        step3_events.store.movie_id = lambda _dataset: {
            "kind": "tiff", "n_frames": 2, "first_sha": "a",
            "last_sha": "b", "shape": [256, 256], "dtype": "uint16",
        }
        step3_events.store.dataset_path = lambda _dataset: "movie"
        step3_events.store.save = save_product
        step3_events.store.figure_dir = lambda _step, _out, dataset: os.path.join(
            tmp, "figures", dataset)
        step3_events.safi_drift.preflight_marker_config = (
            lambda *_args: order.append("preflight"))

        def measured(*args, **kwargs):
            order.append("measure")
            return measure_impl(detail, *args, **kwargs)

        step3_events.safi_drift.measure = measured
        step3_events.safi_run.run_multi = run_detector
        step3_events.sd.apply_filter = lambda values, flt=None, reasons=False: (
            np.ones(len(values), bool), np.zeros(len(values), np.uint16))
        # the MATLAB sidecars re-read the raw movie, which this scenario fakes
        step3_events.safi_matlab_export.export_fitted = (
            lambda *_args, **_kwargs: os.path.join(tmp, "fake_matlab"))
        step3_events.safi_matlab_export.export_background = (
            lambda *_args, **_kwargs: None)
        step3_events.safi_matlab_export.export = (
            lambda *_args, **_kwargs: [os.path.join(tmp, "fake.mat")])
        safi_figures.save_figure = (bundle_impl or
                                    (lambda fig, path, dpi=120,
                                     matlab_data=False:
                                     figure_paths.append(
                                         (path, len(fig.axes[-1].images)))))
        try:
            output = io.StringIO()
            with redirect_stdout(output):
                try:
                    status = step3_events.main()
                except Exception as exc:
                    status = exc
            paths = []
            archives = {}
            for root, _dirs, files in os.walk(tmp):
                for name in files:
                    if name.endswith(".mat"):
                        path = os.path.join(root, name)
                        paths.append(name)
                        with safi_mat.load(path) as saved:
                            archives[name] = {key: np.asarray(saved[key]).copy()
                                              for key in saved.files}
        finally:
            (step3_events.OUT, step3_events.START, step3_events.STOP,
             step3_events.DATASETS) = originals["globals"]
            step3_events.cfg.get = originals["get"]
            step3_events.cfg.k_for_dataset = originals["k"]
            step3_events.cfg.detection_fingerprint = originals["fingerprint"]
            step3_events.store.warn_legacy = originals["warn"]
            step3_events.store.movie_id = originals["movie"]
            step3_events.store.dataset_path = originals["dataset_path"]
            step3_events.store.save = originals["save"]
            step3_events.store.figure_dir = originals["figure_dir"]
            step3_events.safi_drift.preflight_marker_config = originals["preflight"]
            step3_events.safi_drift.measure = originals["measure"]
            step3_events.safi_run.run_multi = originals["run_multi"]
            step3_events.sd.apply_filter = originals["filter"]
            step3_events.safi_matlab_export.export_fitted = originals["exp_fit"]
            step3_events.safi_matlab_export.export_background = originals["exp_bkg"]
            step3_events.safi_matlab_export.export = originals["exp"]
            safi_figures.save_figure = originals["figure"]
    if isinstance(status, Exception):
        raise status
    return (status, order, detector_calls, paths, archives, figure_paths,
            output.getvalue())


def reject_measure(detail, *_args, **_kwargs):
    raise drift.DriftConsensusError("three ROI curves disagree", detail)


status, order, calls, paths, archives, figure_paths, _output = step3_result(
    reject_measure)
diagnostics = [name for name in paths if name.startswith("drift_diagnostic_A")]
events = [name for name in paths if name.startswith("events_A_")]
check("failed consensus returns exit code 2", status == 2)
check("failed consensus stops before event detection",
      order == ["preflight", "measure", "save diagnostic"] and not calls)
check("failed consensus saves one diagnostic and no events",
      len(diagnostics) == 1 and not events)
failed = archives[diagnostics[0]]
check("failed diagnostic is MAT-safe and preserves all three ROI curves",
      str(failed["status"]) == "rejected"
      and str(failed["message"]) == "three ROI curves disagree"
      and failed["per_roi_drift_px"].shape == (2, 3, 2)
      and failed["roi_reasons"].dtype.kind == "U"
      and "reference_image" not in failed)
check("failed consensus writes a diagnostic plot with the reference image",
      bool(figure_paths) and figure_paths[0][1] == 1)


final_drift = np.array([[0.25, -0.5], [0.5, -1.0]])


def accept_measure(detail, *_args, **_kwargs):
    detail = dict(detail, measured=np.array([[0., 0.], [0.5, -1.0]]),
                  roi_valid=np.array([True, True, False]),
                  max_disagreement_px=0.05)
    return final_drift, None, detail


status, order, calls, paths, archives, _plots, _output = step3_result(
    accept_measure)
diagnostics = [name for name in paths if name.startswith("drift_diagnostic_A")]
events = [name for name in paths if name.startswith("events_A_")]
check("successful consensus runs detection only after measurement",
      status is None
      and order == ["preflight", "measure", "save diagnostic", "detect"]
      and calls)
check("successful consensus saves diagnostic and event products",
      len(diagnostics) == 1 and len(events) == 1)
check("successful diagnostic records accepted status",
      str(archives[diagnostics[0]]["status"]) == "ok")
product = archives[events[0]]
check("event product preserves final per-frame drift shape and values",
      product["drift"].shape == (2, 2)
      and np.array_equal(product["drift"], final_drift))
check("event product stores compact ROI consensus metadata",
      np.array_equal(product["drift_roi_centres_px"],
                     np.array([[48., 48.], [48., 144.], [144., 48.]]))
      and product["drift_roi_valid"].tolist() == [True, True, False]
      and np.isclose(product["drift_max_disagreement_px"], 0.05))


def accept_a_reject_b(detail, *_args, dataset=None, **_kwargs):
    if dataset == "B":
        raise drift.DriftConsensusError("B curves disagree", detail)
    return final_drift, None, dict(
        detail, measured=np.array([[0., 0.], [0.5, -1.0]]),
        roi_valid=np.array([True, True, False]), max_disagreement_px=0.05)


status, _order, calls, paths, _archives, _plots, _output = step3_result(
    accept_a_reject_b, datasets=("A", "B"))
check("all datasets pass drift consensus before any event detection",
      status == 2 and not calls
      and not any(name.startswith("events_") for name in paths)
      and sum(name.startswith("drift_diagnostic_") for name in paths) == 2)


def fail_plot_save(_fig, _path, dpi=120):
    raise OSError("plot write failed")


status, _order, calls, paths, _archives, _plots, output = step3_result(
    reject_measure, bundle_impl=fail_plot_save)
check("rejected diagnostic plot failure remains an auxiliary warning",
      status == 2 and not calls
      and not any(name.startswith("events_") for name in paths)
      and any(name.startswith("drift_diagnostic_A") for name in paths)
      and "plot write failed" in output
      and "ROI 2: inconsistent with median" in output
      and "ROI 3: low texture" in output)

print("\n58/58 passed")
