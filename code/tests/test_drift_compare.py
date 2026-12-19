"""Small deterministic checks for compare_drift helpers."""
import gc
import glob
import json
import os
import sys
import tempfile
import warnings

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
import compare_drift as cd

markers = cd._parse_markers("10,20; 30,40")
assert markers.tolist() == [[10.0, 20.0], [30.0, 40.0]]

rois = cd._parse_rois("10,20; 30,40; 50,60")
assert rois.tolist() == [[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]]
for bad in ("10,20;30,40", "10,20;30,40;50,60;70,80"):
    try:
        cd._parse_rois(bad)
    except ValueError as exc:
        assert "3" in str(exc)
    else:
        raise AssertionError("ROI parser accepted a count other than three")

a = np.array([[0., 0.], [1., 2.]])
b = np.zeros_like(a)
s = cd._curve_stats(a, b, 10.0)
assert np.allclose(s["rmse_nm"], [10 / np.sqrt(2), 20 / np.sqrt(2)])
assert s["max_abs_nm"] == [10.0, 20.0]

curves = {
    "xcorr_full": np.zeros_like(a),
    "xcorr_multi_roi": a,
    "marker": a * 2,
}
detail = {
    "roi_centres": rois,
    "roi_valid": np.array([True, False, True]),
    "roi_reasons": ["", "low texture", ""],
    "max_disagreement_px": 0.25,
    "measured": a,
}
summary = cd._comparison_stats(
    curves, 10.0, detail,
    {"xcorr_full": 1.0, "xcorr_multi_roi": 2.0, "marker": 3.0})
assert set(summary["curve_stats_nm"]) == set(curves)
assert summary["curve_stats_nm"]["xcorr_multi_roi"]["rmse_nm"] == [0.0, 0.0]
assert summary["retained_rois"] == [
    {"label": "ROI 1", "row_col": [10.0, 20.0]},
    {"label": "ROI 3", "row_col": [50.0, 60.0]},
]
assert summary["removed_rois"] == [
    {"label": "ROI 2", "row_col": [30.0, 40.0], "reason": "low texture"}
]
assert summary["max_disagreement_px"] == 0.25
assert summary["runtime_seconds"]["xcorr_multi_roi"] == 2.0
assert json.loads(json.dumps(summary))["removed_rois"][0]["label"] == "ROI 2"

rejected_detail = dict(detail, roi_valid=np.array([False, False, True]),
                       roi_reasons=["low texture", "inconsistent with median", ""],
                       measured=None)
rejected = cd._comparison_stats(
    {"xcorr_full": np.zeros_like(a)}, 10.0, rejected_detail,
    {"xcorr_full": 1.0, "xcorr_multi_roi": 2.0})
assert rejected["status"] == "rejected"
assert rejected["curve_reference"] == "xcorr_full"
assert [roi["label"] for roi in rejected["removed_rois"]] == ["ROI 1", "ROI 2"]
assert json.loads(json.dumps(rejected))["max_disagreement_px"] == 0.25

all_invalid = dict(
    detail, roi_valid=np.zeros(3, bool),
    roi_reasons=["low texture", "saturated", "non-finite curve"],
    max_disagreement_px=float("inf"), measured=None)
strict_rejected = cd._comparison_stats(
    {"xcorr_full": np.zeros_like(a)}, 10.0, all_invalid,
    {"xcorr_full": 1.0, "xcorr_multi_roi": float("inf")})
strict_text = json.dumps(strict_rejected, allow_nan=False)
assert strict_rejected["max_disagreement_px"] is None
assert strict_rejected["runtime_seconds"]["xcorr_multi_roi"] is None
assert "NaN" not in strict_text and "Infinity" not in strict_text

nonfinite_curves = {
    "xcorr_full": np.array([[np.nan, np.inf], [1.0, 2.0]]),
    "xcorr_multi_roi": np.zeros_like(a),
}
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    strict_accepted = cd._comparison_stats(
        nonfinite_curves, 10.0, detail,
        {"xcorr_full": np.nan, "xcorr_multi_roi": 2.0})
assert not caught
accepted_text = json.dumps(strict_accepted, allow_nan=False)
assert strict_accepted["curve_stats_nm"]["xcorr_full"]["rmse_nm"] == [None, None]
assert strict_accepted["runtime_seconds"]["xcorr_full"] is None
assert "NaN" not in accepted_text and "Infinity" not in accepted_text

curve = np.column_stack([np.arange(50000), -np.arange(50000)])
x, y = cd._sample_curve(curve, [1000, 2000, 49999], 1000)
assert x.tolist() == [1000.0, 2000.0, 49999.0]
assert y.tolist() == [[0, 0], [1000, -1000], [48999, -48999]]

with tempfile.TemporaryDirectory() as td:
    movie_path = os.path.join(td, "movie.npy")
    base = np.random.default_rng(9).normal(size=(192, 192)).astype(np.float32)
    np.save(movie_path, np.repeat(base[None], 4, axis=0))
    output = os.path.join(td, "comparison")
    config_path = os.path.join(td, "config.json")
    config = {
        "src": td, "out": os.path.join(td, "unused"),
        "datasets": ["A"], "dataset_paths": "A=movie.npy",
        "start": 0, "stop": 4, "drift_stride": 2, "drift_block": 4,
        "mask_sz": 13, "pixel_auto": False, "pixel_nm": 1.0,
        "drift_xcorr_roi_size_px": 64,
        "drift_xcorr_consistency_px": 0.5,
    }
    with open(config_path, "w", encoding="utf-8") as fh:
        json.dump(config, fh, allow_nan=False)
    try:
        result = cd.main([
            "--config", config_path, "--dataset", "A",
            "--rois", "48,48;48,144;144,48", "--output", output,
        ])
    finally:
        gc.collect()
    assert result == 0
    result_dir = os.path.join(output)
    json_paths = glob.glob(os.path.join(result_dir, "drift_compare_*.json"))
    mat_paths = glob.glob(os.path.join(result_dir, "drift_compare_*.mat"))
    png_paths = glob.glob(os.path.join(result_dir, "drift_compare_*.png"))
    assert len(json_paths) == len(mat_paths) == 1 and png_paths
    report_text = open(json_paths[0], encoding="utf-8").read()
    assert "NaN" not in report_text and "Infinity" not in report_text
    import safi_mat
    with safi_mat.load(mat_paths[0]) as archive:
        assert np.asarray(archive["held_out"]).shape == (0, 5)
        metadata = str(archive["metadata_json"])
        assert "NaN" not in metadata and "Infinity" not in metadata
        assert json.loads(metadata)["held_out_rmse_nm"]["xcorr_full"] == [None, None]
print("ok  drift comparison helpers")
