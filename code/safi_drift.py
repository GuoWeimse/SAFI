"""Drift correction with three independently selected ROIs per dataset.

The mandatory ``xcorr`` workflow measures three non-overlapping square regions
for each concentration, takes the component-wise median of valid curves, and
requires at least two regions to agree within 0.5 px. A rejected consensus keeps
its numeric and image diagnostic but produces no event catalogue.

The original position-marker method remains available for data with genuine
fiducials. Each marker is searched around its fixed origin so an early bad fit
cannot walk the search window across the image.
"""

from __future__ import annotations

import json

import numpy as np

from safi_lazy import lazy

ndimage = lazy("scipy.ndimage")       # imported on first use (D-071)

import safi_io as sio
import safi_fit as sf
import safi_config as cfg


class DriftMarkerError(RuntimeError):
    """A requested position marker cannot support drift measurement."""


class DriftRoiError(RuntimeError):
    """A requested phase-correlation ROI cannot support drift measurement."""


class DriftConsensusError(RuntimeError):
    """Fewer than two independent xcorr ROIs support the drift curve."""

    def __init__(self, message, detail):
        super().__init__(message)
        self.detail = detail


def marker_coords_for_dataset(dataset=None):
    """Manual marker text for one dataset, with legacy shared fallback."""
    mapping = cfg.get("drift_coords_by_dataset", {}) or {}
    if isinstance(mapping, str):
        try:
            mapping = json.loads(mapping)
        except json.JSONDecodeError as exc:
            raise DriftMarkerError("分浓度手动标记坐标不是有效的 JSON") from exc
    if not isinstance(mapping, dict):
        raise DriftMarkerError("分浓度手动标记坐标必须是名称到坐标的映射")
    if mapping:
        manual = str(mapping.get(str(dataset), "")).strip()
        if not manual:
            raise DriftMarkerError(f"数据集 {dataset!r} 尚未手动标点")
        return manual
    return str(cfg.get("drift_coords", "")).strip()


def xcorr_rois_for_dataset(dataset=None, cfg_dict=None):
    """Three configured xcorr ROI centres for one dataset, in row/column order."""
    source = (cfg_dict if cfg_dict is not None
              else cfg.get("drift_xcorr_rois_by_dataset", {}))
    mapping = (source.get("drift_xcorr_rois_by_dataset", {})
               if cfg_dict is not None else source)
    if isinstance(mapping, str):
        try:
            mapping = json.loads(mapping)
        except json.JSONDecodeError as exc:
            raise DriftRoiError("分浓度 xcorr ROI 不是有效的 JSON") from exc
    if not isinstance(mapping, dict):
        raise DriftRoiError("分浓度 xcorr ROI 必须是名称到坐标的映射")
    try:
        points = np.asarray(mapping.get(str(dataset), []), float).reshape(-1, 2)
    except (TypeError, ValueError) as exc:
        raise DriftRoiError(f"数据集 {dataset!r} 的 xcorr ROI 坐标格式错误") from exc
    if points.shape != (3, 2) or not np.isfinite(points).all():
        raise DriftRoiError(f"数据集 {dataset!r} 的 xcorr 必须有且只有 3 个有限 ROI")
    return points


def validate_xcorr_rois(rois, shape, size):
    """Require three non-overlapping square xcorr windows inside an image."""
    try:
        points = np.asarray(rois, float).reshape(-1, 2)
        height, width = (int(v) for v in np.asarray(shape).reshape(-1)[-2:])
        side = float(size)
    except (TypeError, ValueError) as exc:
        raise DriftRoiError("xcorr ROI 坐标、图像尺寸和边长必须是数字") from exc
    if (points.shape != (3, 2) or not np.isfinite(points).all()):
        raise DriftRoiError("xcorr 每个浓度必须有且只有 3 个有限 ROI")
    if not np.isfinite(side) or side < 16 or side != int(side) or int(side) % 2:
        raise DriftRoiError("xcorr ROI 边长必须是至少 16 的偶数")
    side = int(side)
    half = side // 2
    if height <= 0 or width <= 0:
        raise DriftRoiError("图像尺寸必须为正")
    problems = []
    for index, (row, col) in enumerate(points, 1):
        bad = []
        if row - half < 0:
            bad.append(f"距上边界至少 {half} px")
        if row + half > height:
            bad.append(f"距下边界至少 {half} px")
        if col - half < 0:
            bad.append(f"距左边界至少 {half} px")
        if col + half > width:
            bad.append(f"距右边界至少 {half} px")
        if bad:
            problems.append(f"ROI {index} ({row:g}, {col:g})：" + "，".join(bad))
    if problems:
        raise DriftRoiError("xcorr ROI 无法使用：\n  " + "\n  ".join(problems))
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            if (abs(points[i, 0] - points[j, 0]) < side
                    and abs(points[i, 1] - points[j, 1]) < side):
                raise DriftRoiError(f"xcorr ROI {i + 1} 与 ROI {j + 1} 的方框重叠")
    return points


def recommend_xcorr_rois(src, start, stop, size: int = 64, n: int = 3):
    """Choose stable, textured, non-overlapping xcorr windows deterministically."""
    try:
        side, count = float(size), float(n)
    except (TypeError, ValueError) as exc:
        raise DriftRoiError("xcorr ROI 参数必须是数字") from exc
    if not np.isfinite(side) or side < 16 or side != int(side) or int(side) % 2:
        raise DriftRoiError("xcorr ROI 边长必须是至少 16 的偶数")
    if count != 3:
        raise DriftRoiError("xcorr 必须推荐 3 个 ROI")
    if stop <= start:
        raise DriftRoiError("xcorr ROI 帧范围无效")
    side, count = int(side), int(count)
    indices = np.unique(np.linspace(start, stop - 1, 12, dtype=int))
    raw = np.asarray(src.read_indices(indices))
    if raw.ndim != 3 or raw.shape[0] != len(indices):
        raise DriftRoiError("xcorr ROI 采样必须返回帧×行×列数组")
    sample = raw.astype(float)
    projection = sample.mean(axis=0)
    temporal_std = sample.std(axis=0)
    smooth = ndimage.gaussian_filter(projection, 8.0)
    illuminated = smooth >= np.percentile(smooth, 20)
    texture = projection - ndimage.gaussian_filter(projection, 8.0)
    texture_floor = max(1.0, float(np.percentile(np.abs(texture), 75)))
    sensor_dtype = getattr(getattr(src, "spec", None), "dtype",
                           getattr(src, "dtype", None))
    if sensor_dtype is not None and np.issubdtype(np.dtype(sensor_dtype), np.integer):
        ceiling = np.iinfo(sensor_dtype).max
    else:
        observed = float(np.nanmax(raw))
        bits = int(round(np.log2(observed + 1))) if observed >= 4095 else 0
        ceiling = (2 ** bits - 1 if bits >= 16 and np.isclose(observed, 2 ** bits - 1)
                   else None)
    saturated = (raw >= ceiling if ceiling is not None
                 else np.zeros(raw.shape, dtype=bool))
    half, step = side // 2, max(1, side // 2)
    records, eligible = [], []
    for row in range(side, raw.shape[1] - side + 1, step):
        for col in range(side, raw.shape[2] - side + 1, step):
            r0, r1, c0, c1 = row - half, row + half, col - half, col + half
            frame_mean = sample[:, r0:r1, c0:c1].mean(axis=(1, 2))
            temporal_cv = float(frame_mean.std() / max(abs(frame_mean.mean()), 1.0))
            record = {"center": (int(row), int(col)),
                      "texture_rms": float(np.sqrt(np.mean(texture[r0:r1, c0:c1] ** 2))),
                      "temporal_cv": temporal_cv,
                      "saturation_fraction": float(saturated[:, r0:r1, c0:c1].mean()),
                      "score": 0.0, "selected": False, "reason": ""}
            if illuminated[r0:r1, c0:c1].mean() < .8:
                record["reason"] = "unlit"
            elif record["saturation_fraction"] > .02:
                record["reason"] = "saturated"
            elif temporal_cv > .5:
                record["reason"] = "blinking"
            elif record["texture_rms"] < texture_floor:
                record["reason"] = "low_texture"
            else:
                record["score"] = record["texture_rms"] / max(
                    float(temporal_std[r0:r1, c0:c1].mean()), 1.0)
                eligible.append(record)
            records.append(record)
    selected = []
    for record in sorted(eligible, key=lambda x: (-x["score"], x["center"])):
        row, col = record["center"]
        if any(abs(row - r) < side and abs(col - c) < side for r, c in selected):
            record["reason"] = "overlap"
        elif len(selected) < count:
            record["selected"] = True
            record["reason"] = "selected"
            selected.append((row, col))
        else:
            record["reason"] = "ranked_out"
    if len(selected) != count:
        raise DriftRoiError(f"只找到 {len(selected)} 个稳定 xcorr ROI，需要 {count} 个")
    return np.asarray(selected, float), records


# --------------------------------------------------------------- phase corr
def _upsampled_dft(data, region: int, usf: int, offsets):
    """Local DFT around the correlation peak, evaluated on a 1/usf grid.

    A matrix-multiply DFT over a few pixels is far cheaper than zero-padding the
    whole FFT to get the same resolution, and it is what makes the sub-pixel
    estimate good to ~0.01 px instead of the ~0.15 px a parabola through three
    samples manages.
    """
    nr, nc = data.shape
    col_k = np.exp(-2j * np.pi / (nc * usf)
                   * (np.fft.ifftshift(np.arange(nc))[:, None] - nc // 2)
                   * (np.arange(region)[None, :] - offsets[1]))
    row_k = np.exp(-2j * np.pi / (nr * usf)
                   * (np.arange(region)[:, None] - offsets[0])
                   * (np.fft.ifftshift(np.arange(nr))[None, :] - nr // 2))
    return row_k @ data @ col_k


def phase_shift(ref: np.ndarray, cur: np.ndarray, upsample: int = 20):
    """Sub-pixel (d_row, d_col) by which ``cur`` is displaced from ``ref``.

    Positive d_row means the image content moved down. Sign and magnitude are
    pinned by selftest(), which recovers known synthetic shifts.
    """
    a = ref - ref.mean()
    b = cur - cur.mean()
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    R = np.fft.fft2(b * win) * np.conj(np.fft.fft2(a * win))
    R /= np.maximum(np.abs(R), 1e-12)

    r = np.fft.ifft2(R)
    pk = np.unravel_index(int(np.argmax(np.abs(r))), r.shape)
    shift = np.array(pk, float)
    for ax in (0, 1):
        if shift[ax] > r.shape[ax] // 2:
            shift[ax] -= r.shape[ax]
    if upsample <= 1:
        return shift

    region = int(np.ceil(upsample * 1.5))
    mid = region // 2
    r2 = _upsampled_dft(R.conj(), region, upsample, mid - shift * upsample).conj()
    pk2 = np.unravel_index(int(np.argmax(np.abs(r2))), r2.shape)
    return shift + (np.array(pk2, float) - mid) / upsample


def track_xcorr(src, start: int, stop: int, stride: int = 500, block: int = 20,
                progress=None, detail: bool = False):
    """Per-frame drift in pixels over ``[start, stop)``, relative to ``start``.

    Each sample averages ``block`` frames before correlating, so shot noise does
    not dominate the correlation peak. Between samples the drift is interpolated
    -- thermal drift moves over minutes, a frame lasts 50 ms.
    """
    block = max(1, min(block, stop - start))
    ref = src.read_range(start, start + block).mean(axis=0)
    samples = list(range(start, stop - block + 1, max(1, stride)))
    if samples[-1] != stop - block:
        samples.append(stop - block)

    meas = []
    for n, i in enumerate(samples):
        cur = src.read_range(i, i + block).mean(axis=0)
        d = phase_shift(ref, cur)
        meas.append((i + block / 2.0, d[0], d[1]))
        if progress:
            progress(n, len(samples))

    m = np.array(meas, float)
    m[:, 1:] -= m[0, 1:]                     # zero at the first sample
    frames = np.arange(start, stop)
    drift = np.column_stack([np.interp(frames, m[:, 0], m[:, 1]),
                             np.interp(frames, m[:, 0], m[:, 2])])
    if detail:
        return drift, {"samples": m[:, 0], "measured": m[:, 1:],
                       "per_marker": None, "block": block}
    return drift


def xcorr_consensus(measured: np.ndarray, quality_valid: np.ndarray,
                    tolerance: float = 0.5) -> dict:
    """Component-median curve after rejecting persistent Euclidean outliers."""
    curves = np.asarray(measured, float)
    valid = np.asarray(quality_valid, bool).copy()
    if curves.ndim != 3 or curves.shape[2] != 2 or valid.shape != (curves.shape[1],):
        raise ValueError("xcorr curves must have shape (samples, ROI, 2)")
    tolerance = float(tolerance)
    finite = np.isfinite(curves).all(axis=(0, 2))
    valid &= finite
    eligible = valid.copy()
    if valid.any():
        provisional = np.nanmedian(curves[:, valid], axis=1)
        residual = np.linalg.norm(curves - provisional[:, None, :], axis=2)
        valid &= np.all(residual <= tolerance, axis=0)
    else:
        residual = np.full(curves.shape[:2], np.nan)
    if valid.sum() < 2:
        best = None
        indices = np.flatnonzero(eligible)
        for at, i in enumerate(indices[:-1]):
            for j in indices[at + 1:]:
                pair_median = np.median(curves[:, [i, j]], axis=1)
                pair_residual = np.linalg.norm(
                    curves - pair_median[:, None, :], axis=2)
                worst = float(np.max(pair_residual[:, [i, j]]))
                if worst <= tolerance and (best is None
                                           or (worst, i, j) < best[:3]):
                    best = (worst, i, j, pair_residual)
        if best is not None:
            _, i, j, residual = best
            valid[:] = False
            valid[[i, j]] = True
    finite_residual = residual[np.isfinite(residual)]
    overall_max = (float(finite_residual.max()) if finite_residual.size
                   else float("inf"))
    if valid.sum() < 2:
        detail = {"per_roi": curves, "roi_valid": valid,
                  "roi_residual_px": residual,
                  "max_disagreement_px": overall_max}
        raise DriftConsensusError(
            f"少于两个 xcorr ROI 能在 {tolerance:g} px 内相互印证", detail)
    final = np.nanmedian(curves[:, valid], axis=1)
    return {"measured": final, "roi_valid": valid,
            "roi_residual_px": residual,
            "max_disagreement_px": float(np.max(residual[:, valid]))}


def track_xcorr_rois(src, rois, start, stop, stride=500, block=200, size=64,
                     tolerance=0.5, progress=None, detail=False):
    """Track three xcorr windows independently and retain their consensus."""
    if stop <= start:
        raise DriftRoiError("xcorr ROI 帧范围无效")
    points = validate_xcorr_rois(rois, src.shape, size)
    side = int(size)
    half = side // 2
    block = max(1, min(int(block), stop - start))
    samples = list(range(start, stop - block + 1, max(1, int(stride))))
    if samples[-1] != stop - block:
        samples.append(stop - block)

    sensor_dtype = getattr(getattr(src, "spec", None), "dtype",
                           getattr(src, "dtype", None))
    ceiling = (np.iinfo(np.dtype(sensor_dtype)).max
               if sensor_dtype is not None
               and np.issubdtype(np.dtype(sensor_dtype), np.integer) else None)
    reasons = ["", "", ""]
    per_roi = []
    reference = None
    reference_raw = None
    for n, frame in enumerate(samples):
        raw = np.asarray(src.read_range(frame, frame + block))
        image = raw.astype(float).mean(axis=0)
        if reference is None:
            reference = image
            reference_raw = raw
        shifts = []
        for j, (row, col) in enumerate(points):
            row, col = int(round(row)), int(round(col))
            ref = reference[row - half:row + half, col - half:col + half]
            cur = image[row - half:row + half, col - half:col + half]
            ref_hp = ref - ndimage.gaussian_filter(ref, 3.0)
            cur_hp = cur - ndimage.gaussian_filter(cur, 3.0)
            if not np.isfinite(ref).all() or not np.isfinite(cur).all():
                shift = np.array([np.nan, np.nan])
                reason = "non-finite curve"
            else:
                shift = phase_shift(ref, cur)
                saturated = (ceiling is not None
                             and max(np.mean(reference_raw[
                                 :, row - half:row + half, col - half:col + half]
                                 >= ceiling),
                                     np.mean(raw[
                                 :, row - half:row + half, col - half:col + half]
                                 >= ceiling)) > .02)
                if saturated:
                    reason = "saturated"
                elif min(float(np.std(ref_hp)), float(np.std(cur_hp))) <= 1e-6:
                    reason = "low texture"
                elif not np.isfinite(shift).all():
                    reason = "non-finite curve"
                else:
                    aligned = ndimage.shift(cur_hp, -shift, order=1,
                                            mode="nearest", prefilter=False)
                    coefficient = np.corrcoef(ref_hp.ravel(), aligned.ravel())[0, 1]
                    reason = ("ambiguous correlation"
                              if not np.isfinite(coefficient) or coefficient < .1
                              else "")
            if reason and not reasons[j]:
                reasons[j] = reason
            shifts.append(shift)
        per_roi.append(shifts)
        if progress:
            progress(n, len(samples))

    per_roi = np.asarray(per_roi, float)
    per_roi -= per_roi[0]
    quality_valid = np.array([not reason for reason in reasons], bool)
    samples_at = np.asarray(samples, float) + block / 2.0
    try:
        final = xcorr_consensus(per_roi, quality_valid, tolerance)
    except DriftConsensusError as exc:
        valid = exc.detail["roi_valid"]
        for j in range(3):
            if not valid[j] and not reasons[j]:
                reasons[j] = "inconsistent with median"
        exc.detail.update({"samples": samples_at, "roi_centres": points,
                           "roi_size_px": side, "roi_reasons": reasons,
                           "measured": None, "block": block})
        raise
    for j in range(3):
        if not final["roi_valid"][j] and not reasons[j]:
            reasons[j] = "inconsistent with median"
    frames = np.arange(start, stop)
    drift = np.column_stack([
        np.interp(frames, samples_at, final["measured"][:, 0]),
        np.interp(frames, samples_at, final["measured"][:, 1]),
    ])
    if detail:
        return drift, {"samples": samples_at, "per_roi": per_roi,
                       "roi_centres": points, "roi_size_px": side,
                       "roi_valid": final["roi_valid"],
                       "roi_reasons": reasons,
                       "roi_residual_px": final["roi_residual_px"],
                       "max_disagreement_px": final["max_disagreement_px"],
                       "measured": final["measured"], "block": block}
    return drift


# ------------------------------------------------------------------ markers
def mean_projection(src, lo: int, hi: int, stride: int = 20):
    """Cheap mean image for locating markers."""
    acc, n = None, 0
    for i in range(lo, hi, max(1, stride)):
        f = src.read_range(i, i + 1)[0]
        acc = f.astype(np.float64) if acc is None else acc + f
        n += 1
    return (acc / max(n, 1)).astype(np.float32)


def auto_markers(image: np.ndarray, n: int = 2, min_sep: int = 30,
                 edge: int = 24, lit_pct: float = 60.0, threshold=None):
    """The ``n`` brightest well-separated spots, brightest first.

    Returns integer (row, col) pairs, kept away from the edge so a fitting
    window still fits after the stage has drifted.

    Candidates are restricted to the illuminated part of the field. Without
    that, the high-pass makes a noise spike in a dark corner score as high as
    a real object -- its local background is near zero -- and the picker returns
    two points at the top edge, outside the laser spot, which then track
    nothing. That is what the per-marker panel of the drift figure showed.

    ``threshold`` is threshold_dftcorr in sigmas: a candidate must also clear
    mean + th*std of the background-subtracted projection, the acceptance
    rule iQ_pkfnd_th_seg applies to fiducial markers. ``None`` keeps the old
    brightest-first behaviour.
    """
    raw = ndimage.gaussian_filter(image.astype(np.float64), 8.0)
    lit = raw >= np.percentile(raw, lit_pct)

    im = ndimage.gaussian_filter(image.astype(np.float64), 1.0)
    im = im - ndimage.uniform_filter(im, size=31, mode="nearest")
    im[~lit] = -np.inf
    im[:edge, :] = -np.inf
    im[-edge:, :] = -np.inf
    im[:, :edge] = -np.inf
    im[:, -edge:] = -np.inf
    if threshold is not None and float(threshold) > 0:
        finite = im[np.isfinite(im)]
        floor = finite.mean() + float(threshold) * finite.std()
        im[im < floor] = -np.inf

    picked, work = [], im.copy()
    for _ in range(n):
        r, c = np.unravel_index(int(np.argmax(work)), work.shape)
        if not np.isfinite(work[r, c]):
            break
        picked.append((int(r), int(c)))
        r0, r1 = max(0, r - min_sep), min(work.shape[0], r + min_sep + 1)
        c0, c1 = max(0, c - min_sep), min(work.shape[1], c + min_sep + 1)
        work[r0:r1, c0:c1] = -np.inf
    return np.array(picked, int).reshape(-1, 2)


def _centres(frame: np.ndarray, at: np.ndarray, mask_sz: int):
    """Fitted (row, col) of each marker, searched around ``at``. NaN if lost."""
    half = mask_sz // 2
    wins, keep, pts = [], [], []
    for i, (r, c) in enumerate(at):
        r, c = int(round(r)), int(round(c))
        if (r - half < 0 or c - half < 0 or r + half + 1 > frame.shape[0]
                or c + half + 1 > frame.shape[1]):
            continue
        wins.append(frame[r - half:r + half + 1, c - half:c + half + 1])
        keep.append(i)
        pts.append([r, c])
    out = np.full((len(at), 2), np.nan)
    if not wins:
        return out
    W = np.stack(wins)
    p, cost, ok = sf.fit_batch(W, np.array(pts), mask_sz)
    d = sf.derived(p, cost, W, mask_sz, 1.0, np.array(pts))
    for j, i in enumerate(keep):
        if ok[j]:
            out[i] = (d["row"][j], d["col"][j])
        else:
            w = W[j] - W[j].min()
            tot = w.sum()
            if tot > 0:
                gr, gc = np.indices(w.shape)
                out[i] = (pts[j][0] - half + (w * gr).sum() / tot,
                          pts[j][1] - half + (w * gc).sum() / tot)
    return out


def validate_marker_bounds(markers, shape, mask_sz):
    """Reject a marker whose fitting window would cross the image boundary."""
    half = int(mask_sz) // 2
    height, width = int(shape[-2]), int(shape[-1])
    sides = []
    for index, (row, col) in enumerate(np.asarray(markers, float).reshape(-1, 2), 1):
        bad = []
        if row < half:
            bad.append(f"距上边界至少 {half} px")
        if row > height - half - 1:
            bad.append(f"距下边界至少 {half} px")
        if col < half:
            bad.append(f"距左边界至少 {half} px")
        if col > width - half - 1:
            bad.append(f"距右边界至少 {half} px")
        if bad:
            sides.append(f"标记点 {index} ({row:g}, {col:g})：" + "，".join(bad))
    if sides:
        raise DriftMarkerError(
            f"手动漂移标记无法使用：mask_sz={mask_sz} 需要完整的 "
            f"{mask_sz}×{mask_sz} 拟合窗口。\n  " + "\n  ".join(sides))


def objects_for_dataset(dataset=None):
    """Manual bright-object centres for one dataset ("r,c; r,c" text)."""
    mapping = cfg.get("drift_objects_by_dataset", {}) or {}
    if isinstance(mapping, str):
        try:
            mapping = json.loads(mapping)
        except json.JSONDecodeError as exc:
            raise DriftMarkerError("分浓度亮物质坐标不是有效的 JSON") from exc
    if not isinstance(mapping, dict):
        raise DriftMarkerError("分浓度亮物质坐标必须是名称到坐标的映射")
    return str(mapping.get(str(dataset), "")).strip()


def _weighted_centres(frame: np.ndarray, at: np.ndarray, window: int):
    """Intensity-weighted centroid inside a window around each point."""
    half = window // 2
    out = np.full((len(at), 2), np.nan)
    for i, (r, c) in enumerate(at):
        r, c = int(round(r)), int(round(c))
        if (r - half < 0 or c - half < 0 or r + half + 1 > frame.shape[0]
                or c + half + 1 > frame.shape[1]):
            continue
        w = frame[r - half:r + half + 1, c - half:c + half + 1].astype(float)
        w = w - w.min()
        total = w.sum()
        if total <= 0:
            continue
        gr, gc = np.indices(w.shape)
        out[i] = (r - half + (w * gr).sum() / total,
                  c - half + (w * gc).sum() / total)
    return out


def track_objects(src, points, start: int, stop: int, stride: int = 50,
                  window: int = 31, smooth: int = 5, detail: bool = False):
    """Drift from weighted centroids of bright objects.

    The same skeleton as track_markers -- windows anchored to the original
    picks, median-filtered samples, interpolation to every frame -- with the
    weighted centroid replacing the Gaussian fit. That is what
    dftcorr_weighted_center does in the MATLAB for irregularly shaped objects.
    """
    points = np.asarray(points, float).reshape(-1, 2)
    samples = list(range(start, stop, max(1, stride)))
    if samples[-1] != stop - 1:
        samples.append(stop - 1)
    ref, meas, each = None, [], []
    for i in samples:
        frame = src.read_range(i, i + 1)[0]
        c = _weighted_centres(frame, points, window)
        good = np.isfinite(c[:, 0])
        if ref is None:
            if not good.any():
                raise DriftMarkerError("找不到可用的亮物质窗口，改用 xcorr 或换物体")
            ref = c.copy()
            meas.append((i, 0.0, 0.0))
            each.append(np.zeros_like(c))
        else:
            both = good & np.isfinite(ref[:, 0])
            d = (np.nanmean(c[both] - ref[both], axis=0) if both.any()
                 else np.array(meas[-1][1:]))
            meas.append((i, d[0], d[1]))
            each.append(c - ref)
    m = np.array(meas, float)
    if smooth > 1 and len(m) > smooth:
        m[:, 1] = ndimage.median_filter(m[:, 1], size=smooth, mode="nearest")
        m[:, 2] = ndimage.median_filter(m[:, 2], size=smooth, mode="nearest")
        m[:, 1:] -= m[0, 1:]
    frames = np.arange(start, stop)
    drift = np.column_stack([np.interp(frames, m[:, 0], m[:, 1]),
                             np.interp(frames, m[:, 0], m[:, 2])])
    if detail:
        return drift, {"samples": m[:, 0], "measured": m[:, 1:],
                       "per_marker": np.array(each, float), "block": 1}
    return drift


def track_segmented(src, start: int, stop: int, seg: int, tracker):
    """Run ``tracker(lo, hi)`` segment by segment, chained like s2_dft.m.

    Each segment re-anchors to its own first frame and is offset onto the
    accumulated curve (s2_dft.m L41-51), so the segment size bounds the pass
    no matter how long the movie is. ``tracker`` returns ``(drift, detail)``
    or raises per segment -- consensus is judged on every segment, the way
    the MATLAB does.
    """
    seg = max(1, int(seg))
    curves, details, anchor = [], [], np.zeros(2)
    for lo in range(start, stop, seg):
        hi = min(lo + seg, stop)
        d_seg, det = tracker(lo, hi)
        d_seg = np.asarray(d_seg, float)
        d_seg = d_seg - d_seg[0] + anchor
        anchor = d_seg[-1].copy()
        curves.append(d_seg)
        details.append(det)
    drift = (np.vstack(curves) if curves else np.zeros((0, 2)))
    merged = dict(details[0]) if details else {}
    if details and "samples" in merged:
        merged["samples"] = np.concatenate(
            [np.asarray(d["samples"], float) for d in details])
        for key in ("measured", "per_roi", "per_marker"):
            if key in merged and all(key in d for d in details):
                merged[key] = np.concatenate(
                    [np.asarray(d[key], float) for d in details], axis=0)
    return drift, merged


def preflight_marker_config(dataset_path, dataset=None):
    """Cheap boundary check before the expensive step-3 detector starts."""
    if not cfg.get("use_drift") or str(cfg.get("drift_method")) != "marker":
        return
    manual = marker_coords_for_dataset(dataset)
    if not manual:
        return                 # automatic markers are selected with an edge margin
    vals = [float(x) for x in manual.replace(";", ",").split(",")
            if x.strip()]
    markers = np.array(vals, float).reshape(-1, 2)
    src = sio.open_source(dataset_path)
    validate_marker_bounds(markers, src.shape, int(cfg.get("mask_sz")))


def track_markers(src, markers: np.ndarray, start: int, stop: int,
                  mask_sz: int = 13, stride: int = 50, smooth: int = 5,
                  progress=None, detail: bool = False):
    """Drift from fitted marker positions, anchored to their fixed origins.

    Every sample fits in a window centred on the marker's *original* position,
    never on wherever the previous fit landed. Re-centring on the last fit is
    what let an early version walk 13 px across a field whose true drift was
    0.5 px: one fit latching onto a passing blink moves the search window, and
    it never comes back. The cost of anchoring is that drift larger than
    mask_sz/2 cannot be followed -- raise mask_sz if that bites.

    Samples are median-filtered over ``smooth`` points before interpolation, so
    a single bad fit cannot poison the curve.
    """
    samples = list(range(start, stop, max(1, stride)))
    if samples[-1] != stop - 1:
        samples.append(stop - 1)

    origin = markers.astype(float)
    ref, meas, each = None, [], []
    for n, i in enumerate(samples):
        frame = src.read_range(i, i + 1)[0]
        c = _centres(frame, origin, mask_sz)
        good = np.isfinite(c[:, 0])
        if ref is None:
            if not good.any():
                raise DriftMarkerError("找不到可用的位置标记点，改用 xcorr 或换标记")
            ref = c.copy()
            meas.append((i, 0.0, 0.0))
            each.append(np.zeros_like(c))
        else:
            both = good & np.isfinite(ref[:, 0])
            d = (np.nanmean(c[both] - ref[both], axis=0) if both.any()
                 else np.array(meas[-1][1:]))
            meas.append((i, d[0], d[1]))
            each.append(c - ref)
        if progress:
            progress(n, len(samples))

    m = np.array(meas, float)
    per = np.array(each, float)          # (samples, markers, 2)
    if smooth > 1 and len(m) > smooth:
        m[:, 1] = ndimage.median_filter(m[:, 1], size=smooth, mode="nearest")
        m[:, 2] = ndimage.median_filter(m[:, 2], size=smooth, mode="nearest")
        m[:, 1:] -= m[0, 1:]
    frames = np.arange(start, stop)
    drift = np.column_stack([np.interp(frames, m[:, 0], m[:, 1]),
                             np.interp(frames, m[:, 0], m[:, 2])])
    if detail:
        return drift, {"samples": m[:, 0], "measured": m[:, 1:],
                       "per_marker": per, "block": 1}
    return drift


# --------------------------------------------------------------------- glue
def apply_to_events(events, drift, start: int, col_index, pixel_nm: float):
    """Move each event back by the drift measured for its frame."""
    if len(events) == 0 or drift is None:
        return events
    f = np.clip(events[:, col_index["frame"]].astype(int) - start,
                0, len(drift) - 1)
    dr, dc = drift[f, 0], drift[f, 1]
    ev = events.copy()
    ev[:, col_index["row"]] -= dr
    ev[:, col_index["col"]] -= dc
    ev[:, col_index["y_nm"]] -= dr * pixel_nm
    ev[:, col_index["x_nm"]] -= dc * pixel_nm
    return ev


def plot_drift(path, drift, start, pixel_nm, method, detail=None, markers=None,
               image=None, check=None):
    """Audit plot for three-ROI consensus or the compatible marker method.

    Xcorr shows every per-dataset ROI curve, the accepted median, the 0.5 px
    agreement result, and the labelled ROI boxes on the reference image.
    Marker plots keep their per-marker lines and independent xcorr check.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    import safi_figures

    drift = (np.empty((0, 2), float) if drift is None
             else np.asarray(drift, float))
    frames = np.arange(start, start + len(drift))
    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.6])
    ax_x = fig.add_subplot(gs[0, 0])
    ax_y = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])
    ax_im = fig.add_subplot(gs[2, :])

    per = ((detail or {}).get("per_marker") if method == "marker"
           else (detail or {}).get("per_roi"))
    samples = (detail or {}).get("samples")
    for ax, axis, name in ((ax_x, 1, "X (col)"), (ax_y, 0, "Y (row)")):
        if per is not None and samples is not None:
            for j in range(per.shape[1]):
                ax.plot(samples, per[:, j, axis] * pixel_nm, lw=.8, alpha=.75,
                        label=(f"marker {j+1}" if method == "marker"
                               else f"ROI {j+1}"))
        if len(drift):
            ax.plot(frames, drift[:, axis] * pixel_nm, "k-",
                    lw=2.4 if method != "marker" and per is not None else 1.8,
                    label=("final median" if method != "marker" and per is not None
                           else "used" if per is None else "combined"))
        if per is not None or len(drift):
            ax.legend(fontsize=7, loc="upper right")
        ax.axhline(0, color="#999", lw=.6, ls=":")
        ax.set_xlabel("Frame")
        ax.set_ylabel(f"{name}  (nm)")
        ax.set_title(f"{name} direction drift")
        ax.grid(alpha=.3)

    if len(drift):
        ax_c.plot(frames, drift[:, 1] * pixel_nm, lw=1.4, color="tab:blue",
                  label="X (col)")
        ax_c.plot(frames, drift[:, 0] * pixel_nm, lw=1.4, color="tab:red",
                  label="Y (row)")
    if check is not None and len(check):
        ax_c.plot(check[:, 0], check[:, 2] * pixel_nm, "o", ms=6, mfc="none",
                  color="tab:blue", label="X, phase correlation")
        ax_c.plot(check[:, 0], check[:, 1] * pixel_nm, "s", ms=6, mfc="none",
                  color="tab:red", label="Y, phase correlation")
    ax_c.set_xlabel("Frame")
    ax_c.set_ylabel("drift (nm)")
    if len(drift):
        rng = np.ptp(drift, axis=0) * pixel_nm
        ax_c.set_title(f"applied correction  [{method}]   "
                       f"range X {rng[1]:.0f} nm, Y {rng[0]:.0f} nm"
                       + ("   (circles/squares = independent check)"
                          if check is not None and len(check) else ""))
        ax_c.legend(fontsize=8)
    else:
        ax_c.set_title(f"rejected drift  [{method}]")
    ax_c.grid(alpha=.3)
    if method != "marker" and (detail or {}).get("per_roi") is not None:
        valid = np.asarray(detail.get("roi_valid", []), bool)
        reasons = detail.get("roi_reasons", [])
        rejected = [f"ROI {j + 1}: {reasons[j]}" for j in range(len(valid))
                    if not valid[j]]
        maximum = detail.get("max_disagreement_px", np.nan)
        note = f"max disagreement {maximum:.2f} px"
        if rejected:
            note += "\n" + "\n".join(rejected)
        ax_c.text(.01, .97, note, transform=ax_c.transAxes, va="top", fontsize=8)

    if image is not None:
        lo, hi = np.percentile(image, [1, 99.8])
        ax_im.imshow(image, cmap="gray", vmin=lo, vmax=max(hi, lo + 1e-6))
        if markers is not None:
            for j, (r, c) in enumerate(markers, 1):
                ax_im.scatter([c], [r], s=160, facecolors="none",
                              edgecolors="#00ff88", lw=1.6)
                ax_im.text(c + 8, r - 8, str(j), color="#ff4040", fontsize=13,
                           weight="bold")
        elif method != "marker":
            centres = np.asarray((detail or {}).get("roi_centres", []), float)
            side = float((detail or {}).get("roi_size_px", 0))
            colours = ("#00e5ff", "#ffcc33", "#ff5ca8")
            if centres.shape == (3, 2) and side > 0:
                half = side / 2.0
                for j, ((r, c), colour) in enumerate(zip(centres, colours), 1):
                    ax_im.add_patch(Rectangle(
                        (c - half, r - half), side, side, fill=False,
                        edgecolor=colour, linewidth=1.8))
                    ax_im.text(c - half + 3, r - half + 13, f"ROI {j}",
                               color=colour, fontsize=9, weight="bold")
        ax_im.set_title("picked position markers" if markers is not None else
                        "mean/reference image with xcorr ROI locations")
    ax_im.axis("off")

    fig.tight_layout()
    safi_figures.save_figure(fig, path, dpi=120)
    plt.close(fig)
    return path


def _cross_check(src, drift, start: int, stop: int, log=print, block: int = 200,
                 tol: float = 0.5, n: int = 3, points=None):
    """Is this drift curve consistent with phase correlation? Returns True if not."""
    block = min(block, max(1, (stop - start) // (n + 1)))
    pts = np.linspace(start, stop - block, n + 1).astype(int)
    ref = src.read_range(pts[0], pts[0] + block).mean(axis=0)
    worst, rows = 0.0, [(pts[0] + block // 2, 0.0, 0.0)]
    base = drift[pts[0] + block // 2 - start]
    for f in pts[1:]:
        cur = src.read_range(f, f + block).mean(axis=0)
        want = phase_shift(ref, cur, upsample=100)
        got = drift[f + block // 2 - start] - base
        worst = max(worst, float(np.abs(got - want).max()))
        rows.append((f + block // 2, want[0], want[1]))
    log(f"  与相位相关的最大偏差 {worst:.2f} px")
    if points is not None:
        points.extend(rows)
    return worst > tol


def measure(dataset_path, start: int, stop: int, pixel_nm: float, log=print,
            fig_path=None, dataset=None):
    """The whole drift pass. Returns ``(drift, markers, detail)``."""
    src = sio.open_source(dataset_path)
    method = str(cfg.get("drift_method"))
    stride = int(cfg.get("drift_stride"))
    markers = None
    proj = mean_projection(src, start, min(stop, start + 400), stride=20)
    seg = max(1, int(cfg.get("dft_seg_num")))

    if method == "marker":
        manual = marker_coords_for_dataset(dataset)
        if manual:
            vals = [float(x) for x in manual.replace(";", ",").split(",")
                    if x.strip()]
            markers = np.array(vals, float).reshape(-1, 2)
            log(f"  漂移校正[标记]: 手动标记点 {markers.tolist()}")
        else:
            th = cfg.drift_threshold()
            markers = auto_markers(proj, int(cfg.get("drift_markers")),
                                   threshold=th)
            log(f"  漂移校正[标记]: 自动选到 {len(markers)} 个 "
                f"{[tuple(int(x) for x in m) for m in markers]}"
                f"（寻峰阈值 mean+{th:g}σ）")
        validate_marker_bounds(markers, src.shape, int(cfg.get("mask_sz")))
        drift, detail = track_segmented(
            src, start, stop, seg,
            lambda lo, hi: track_markers(src, markers, lo, hi,
                                         int(cfg.get("mask_sz")), stride,
                                         detail=True))
    elif method == "objects":
        num_obj = max(1, int(cfg.get("num_obj")))
        window = 2 * int(cfg.get("mask_sz")) + 1
        manual = objects_for_dataset(dataset)
        if manual:
            vals = [float(x) for x in manual.replace(";", ",").split(",")
                    if x.strip()]
            points = np.array(vals, float).reshape(-1, 2)
            log(f"  漂移校正[亮物质]: 手动选点 {points.tolist()}")
        else:
            th = cfg.drift_threshold()
            points = auto_markers(proj, num_obj, threshold=th)
            log(f"  漂移校正[亮物质]: 自动选到 {len(points)} 个 "
                f"{[tuple(int(x) for x in p) for p in points]}"
                f"（寻峰阈值 mean+{th:g}σ）")
        if len(points) < num_obj:
            raise DriftMarkerError(
                f"只有 {len(points)} 个亮物质过了寻峰阈值（num_obj={num_obj}）；"
                "请在「漂移校正」页「亮物质 objects」卡用「手动选点…」指定亮物体，"
                "或减少「物体数」，或在同一页调低「寻峰阈值」")
        validate_marker_bounds(points, src.shape, window)
        log(f"  逐帧加权质心：窗口 {window}×{window}，分段 {seg} 帧链接")
        drift, detail = track_segmented(
            src, start, stop, seg,
            lambda lo, hi: track_objects(src, points, lo, hi, stride,
                                         window, detail=True))
    else:
        rois = xcorr_rois_for_dataset(dataset)
        block = int(cfg.get("drift_block"))
        log(f"  漂移校正[相位相关]: 每 {stride} 帧取 {block} 帧平均测一次")
        if block < 100:
            log(f"  ⚠ 每次平均帧数 {block} 偏小，实测 20 帧时噪声底就有 1 px，"
                f"建议 ≥100")
        log(f"  分段 {seg} 帧测量并按 s2 的方式链接")
        try:
            drift, detail = track_segmented(
                src, start, stop, seg,
                lambda lo, hi: track_xcorr_rois(
                    src, rois, lo, hi, stride, block,
                    int(cfg.get("drift_xcorr_roi_size_px")),
                    float(cfg.get("drift_xcorr_consistency_px")),
                    detail=True))
        except DriftConsensusError as exc:
            # Reuse the bounded projection already read for this pass. It stays
            # in memory only; save_drift_diagnostic persists numeric evidence.
            exc.detail["reference_image"] = proj
            raise

    # both methods get the same independent check: a curve you cannot verify is
    # a curve you should not be subtracting from every event
    pts = []
    if _cross_check(src, drift, start, stop, log, points=pts):
        log("  ⚠ 与相位相关不一致"
            + ("，标记点可能不是稳定基准物；建议改用 xcorr" if method == "marker"
               else "，检查采样参数"))

    rng = np.ptp(drift, axis=0)
    log(f"  漂移量 行 {rng[0]:.2f} px / 列 {rng[1]:.2f} px "
        f"= {rng[0]*pixel_nm:.0f} / {rng[1]*pixel_nm:.0f} nm")
    if max(rng) * pixel_nm < 50:
        log("  → 小于定位精度，校正与否影响不大")

    if fig_path:
        plot_drift(fig_path, drift, start, pixel_nm, method, detail=detail,
                   markers=markers, image=proj,
                   check=np.array(pts, float) if pts else None)
        log(f"  漂移图: {fig_path}")
    return drift, markers, detail


def fourier_shift(im: np.ndarray, dr: float, dc: float):
    """Exact translation of a periodic band-limited image, for testing.

    Spline interpolation would blur as it shifts and put its own error into the
    reference, which is not what we want to be measuring here.
    """
    nr, nc = im.shape
    F = np.fft.fft2(im)
    kr = np.fft.fftfreq(nr)[:, None]
    kc = np.fft.fftfreq(nc)[None, :]
    return np.real(np.fft.ifft2(F * np.exp(-2j * np.pi * (kr * dr + kc * dc))))


def selftest(seed: int = 0, upsample: int = 50):
    """Recover known shifts, so the sign and the sub-pixel part are pinned."""
    rng = np.random.default_rng(seed)
    base = ndimage.gaussian_filter(rng.normal(size=(256, 256)), 3.0)
    out = []
    for dr, dc in [(0, 0), (3, -2), (-1.5, 4.25), (0.4, -0.75), (-0.13, 0.07)]:
        moved = fourier_shift(base, dr, dc)
        got = phase_shift(base, moved, upsample=upsample)
        out.append(((dr, dc), tuple(round(float(v), 3) for v in got),
                    float(np.abs(got - np.array([dr, dc])).max())))
    return out


if __name__ == "__main__":
    bad = 0
    for want, got, err in selftest():
        ok = err < 0.05
        bad += not ok
        print(f"  shift {want} -> measured {got}   err {err:.3f} px "
              f"{'ok' if ok else 'FAIL'}")
    raise SystemExit(1 if bad else 0)
