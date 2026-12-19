"""Drift-correction editing flows: position markers and xcorr reference ROIs.

Both flows read the movie, compute a projection, let the user confirm points on
it and then store them per dataset. The per-dataset storage matters: a single
shared coordinate list was the old format, and a config that still has one is
treated as a legacy fallback rather than silently reused for every dataset.

Kept out of the panel so the reading and validation can be tested without a
window, and so the status wording lives next to the rule that produces it.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import safi_store  # noqa: E402

from . import model as M  # noqa: E402
# defined in errors so model can raise a subclass; still imported from here
from .errors import FlowError  # noqa: E402,F401


def _mapping(model, key):
    raw = model.get(key).strip()
    try:
        value = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def marker_map(model):
    return _mapping(model, "drift_coords_by_dataset")


def xcorr_roi_map(model):
    return _mapping(model, "drift_xcorr_rois_by_dataset")


def dataset_folder(model, dataset, cfg=None):
    cfg = model.collect() if cfg is None else cfg
    try:
        folder = safi_store.dataset_path(dataset, cfg)
    except ValueError as exc:
        raise FlowError("数据路径映射有误", str(exc)) from exc
    if not (os.path.isdir(folder) or os.path.isfile(folder)):
        raise FlowError("找不到数据", folder)
    return folder


def default_dataset(model, cfg=None):
    cfg = model.collect() if cfg is None else cfg
    return cfg["signal"] or (cfg["datasets"][0] if cfg["datasets"] else "")


# ------------------------------------------------------------------- status
def marker_status(model, dataset):
    """``(coords, note, tone)`` for the marker readout."""
    mapping = marker_map(model)
    shared = model.get("drift_coords").strip()
    if dataset in mapping and str(mapping[dataset]).strip():
        return str(mapping[dataset]).strip(), "已单独标记", "ok"
    if mapping:
        # validate() refuses every run while one is missing, not only 1b
        return "", "未标记，运行前会拦下", "err"
    if shared:
        return shared, "旧版统一坐标", "warn"
    return "", "留空时自动标点", "dim"


def validate_xcorr_rois(model, dataset, shape, cfg=None):
    import safi_drift
    cfg = model.collect() if cfg is None else cfg
    return safi_drift.validate_xcorr_rois(
        safi_drift.xcorr_rois_for_dataset(dataset, cfg), shape,
        cfg["drift_xcorr_roi_size_px"])


def xcorr_status(model, dataset, shape=None):
    """``(coords, note, tone)`` for the xcorr ROI readout."""
    import safi_drift
    try:
        points = np.asarray(xcorr_roi_map(model).get(dataset, []),
                            float).reshape(-1, 2)
    except (TypeError, ValueError):
        points = np.empty((0, 2))
    if not (points.shape == (3, 2) and np.isfinite(points).all()):
        # MainWindow._ensure_xcorr_rois opens the picker before 1b runs
        return "", "未确认，运行 1b 前会先请你选", "err"
    coords = "  ".join(f"{r:g},{c:g}" for r, c in points)
    if shape is None:
        shape = next((row.get("shape") for row in model.dataset_rows
                      if row.get("name") == dataset), None)
    if shape is None:
        return coords, "已设定三区域，待读取影片验证", "warn"
    try:
        validate_xcorr_rois(model, dataset, shape)
    except (ValueError, TypeError):
        return coords, "区域尺寸无效", "err"
    except safi_drift.DriftRoiError:
        return coords, "当前图像下区域无效，运行 1b 前会先请你重选", "err"
    return coords, "已确认三区域", "ok"


# -------------------------------------------------------------- preparation
def marker_projection(model, dataset, cfg=None):
    """Mean projection plus the dataset's currently stored markers."""
    cfg = model.collect() if cfg is None else cfg
    folder = dataset_folder(model, dataset, cfg)
    try:
        import safi_drift
        import safi_io as sio
        source = sio.open_source(folder)
        lo = min(int(cfg["start"]), len(source) - 1)
        hi = min(lo + 400, len(source))
        projection = safi_drift.mean_projection(source, lo, hi, stride=20)
    except Exception as exc:
        raise FlowError("读取失败", str(exc)) from exc

    mapping = marker_map(model)
    raw = str(mapping.get(dataset, "")).strip()
    if not raw and not mapping:
        raw = model.get("drift_coords").strip()      # legacy shared list
    current = []
    if raw:
        try:
            values = [float(x) for x in raw.replace(";", ",").split(",")
                      if x.strip()]
            current = list(zip(values[::2], values[1::2]))
        except ValueError:
            current = []
    return projection, current


def store_markers(model, dataset, points):
    mapping = marker_map(model)
    mapping[dataset] = ", ".join(f"{r:g},{c:g}" for r, c in points)
    model.set("drift_coords_by_dataset", M.fmt(mapping))
    model.set("drift_markers", str(len(points)))
    return mapping[dataset]


def clear_markers(model, dataset):
    mapping = marker_map(model)
    mapping.pop(dataset, None)
    model.set("drift_coords_by_dataset", M.fmt(mapping))
    if not mapping:
        model.set("drift_coords", "")


def xcorr_recommendation(model, dataset, cfg=None):
    """Projection, recommended ROIs, the box size and the movie shape."""
    cfg = model.collect() if cfg is None else cfg
    folder = dataset_folder(model, dataset, cfg)
    try:
        import safi_drift
        import safi_io as sio
        source = sio.open_source(folder)
        if not len(source):
            raise ValueError("影片没有帧")
        hi = (len(source) if int(cfg["stop"]) <= 0
              else min(int(cfg["stop"]), len(source)))
        lo = min(max(int(cfg["start"]), 0), hi - 1)
        size = int(cfg["drift_xcorr_roi_size_px"])
        projection = safi_drift.mean_projection(source, lo, hi, stride=20)
        recommended, _scores = safi_drift.recommend_xcorr_rois(
            source, lo, hi, size=size, n=3)
    except FlowError:
        raise
    except Exception as exc:
        raise FlowError("无法推荐 xcorr 区域", str(exc)) from exc
    return projection, recommended, size, source.shape


def store_xcorr_rois(model, dataset, points, shape, size):
    import safi_drift
    try:
        valid = safi_drift.validate_xcorr_rois(points, shape, size)
    except safi_drift.DriftRoiError as exc:
        raise FlowError("区域还不能使用", str(exc)) from exc
    mapping = xcorr_roi_map(model)
    mapping[dataset] = [[float(r), float(c)] for r, c in valid]
    model.set("drift_xcorr_rois_by_dataset", M.fmt(mapping))
    remember_shape(model, dataset, shape)
    return mapping[dataset]


def clear_xcorr_rois(model, dataset):
    mapping = xcorr_roi_map(model)
    mapping.pop(dataset, None)
    model.set("drift_xcorr_rois_by_dataset", M.fmt(mapping))


def remember_shape(model, dataset, shape):
    """Cache the frame size so the status can be judged without a re-read."""
    for row in model.dataset_rows:
        if row.get("name") == dataset:
            row["shape"] = list(shape[-2:])
            break


def datasets_needing_xcorr_rois(model, cfg=None):
    """Selected datasets whose three ROIs are missing or no longer valid.

    Reads each movie's shape, which is the only way to know whether stored
    coordinates still fit; a dataset re-acquired at a different frame size
    keeps its old coordinates in the config and they are silently wrong.
    """
    cfg = model.collect() if cfg is None else cfg
    if not cfg["use_drift"] or cfg["drift_method"] != "xcorr":
        return []
    import safi_drift
    import safi_io as sio
    pending = []
    for dataset in cfg["datasets"]:
        try:
            source = sio.open_source(safi_store.dataset_path(dataset, cfg))
            validate_xcorr_rois(model, dataset, source.shape, cfg)
        except (safi_drift.DriftRoiError, OSError, TypeError, ValueError):
            pending.append(dataset)
        else:
            remember_shape(model, dataset, source.shape)
    return pending
