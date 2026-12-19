"""Compare fixed-marker and phase-correlation drift on the same movie."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import safi_mat


def _json_safe(value):
    """Recursively replace non-finite numeric values with JSON null."""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _parse_markers(text):
    values = [float(x) for x in text.replace(";", ",").split(",") if x.strip()]
    if not values or len(values) % 2:
        raise ValueError("标记坐标格式应为 row,col;row,col")
    return np.asarray(values, float).reshape(-1, 2)


def _parse_rois(text):
    rois = _parse_markers(text)
    if len(rois) != 3:
        raise ValueError("xcorr ROI 坐标必须恰好为 3 个 row,col 中心")
    return rois


def _curve_stats(marker, xcorr, pixel_nm):
    delta = (np.asarray(marker) - np.asarray(xcorr)) * float(pixel_nm)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return {
            "rmse_nm": np.sqrt(np.mean(delta ** 2, axis=0)).tolist(),
            "p95_abs_nm": np.percentile(np.abs(delta), 95, axis=0).tolist(),
            "max_abs_nm": np.max(np.abs(delta), axis=0).tolist(),
        }


def _comparison_stats(curves, pixel_nm, roi_detail, runtimes):
    """JSON-ready method errors and retained/removed ROI descriptions."""
    accepted = ("xcorr_multi_roi" in curves
                and roi_detail.get("measured") is not None)
    reference_name = "xcorr_multi_roi" if accepted else "xcorr_full"
    reference = curves[reference_name]
    centres = np.asarray(roi_detail["roi_centres"], float)
    valid = np.asarray(roi_detail["roi_valid"], bool)
    reasons = roi_detail["roi_reasons"]
    retained = [
        {"label": f"ROI {i + 1}", "row_col": centre.tolist()}
        for i, centre in enumerate(centres) if valid[i]
    ]
    removed = [
        {"label": f"ROI {i + 1}", "row_col": centre.tolist(),
         "reason": str(reasons[i]) or "inconsistent with median"}
        for i, centre in enumerate(centres) if not valid[i]
    ]
    return _json_safe({
        "status": "ok" if accepted else "rejected",
        "curve_reference": reference_name,
        "curve_stats_nm": {
            name: _curve_stats(curve, reference, pixel_nm)
            for name, curve in curves.items()
        },
        "retained_rois": retained,
        "removed_rois": removed,
        "max_disagreement_px": float(roi_detail["max_disagreement_px"]),
        "runtime_seconds": {name: float(value)
                            for name, value in runtimes.items()},
    })


def _sample_curve(curve, samples, start):
    """Return only the knots used to interpolate a per-frame drift curve."""
    samples = np.asarray(samples, float)
    index = np.clip(np.rint(samples).astype(int) - int(start),
                    0, len(curve) - 1)
    return samples, np.asarray(curve)[index]


def _held_out_residuals(src, start, stop, stride, block, curves, phase_shift):
    """Residual against image blocks halfway between the fitted xcorr samples."""
    block = min(int(block), stop - start)
    starts = np.arange(start + max(1, stride // 2), stop - block + 1,
                       max(1, stride), dtype=int)
    if len(starts) > 24:
        starts = starts[np.linspace(0, len(starts) - 1, 24).astype(int)]
    ref = src.read_range(start, start + block).mean(axis=0)
    ref_at = min(len(next(iter(curves.values()))) - 1, block // 2)
    rows = []
    for frame in starts:
        cur = src.read_range(frame, frame + block).mean(axis=0)
        observed = phase_shift(ref, cur, upsample=100)
        at = min(frame + block // 2 - start,
                 len(next(iter(curves.values()))) - 1)
        row = [frame + block // 2]
        for drift in curves.values():
            row.extend(observed - (drift[at] - drift[ref_at]))
        rows.append(row)
    return np.asarray(rows, float).reshape(-1, 1 + 2 * len(curves))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--rois", required=True,
                    help="恰好三个 ROI 中心：row,col;row,col;row,col")
    ap.add_argument("--markers", default="",
                    help="row,col;row,col（行在前，列在后）")
    ap.add_argument("--output", default="")
    args = ap.parse_args(argv)

    os.environ["SAFI_CONFIG"] = os.path.abspath(args.config)
    import safi_config as cfg
    import safi_drift
    import safi_figures
    import safi_io
    import safi_store

    rois = _parse_rois(args.rois)
    markers = _parse_markers(args.markers) if args.markers.strip() else None
    path = safi_store.dataset_path(args.dataset)
    src = safi_io.open_source(path)
    start = max(0, int(cfg.get("start")))
    stop_cfg = int(cfg.get("stop"))
    stop = len(src) if stop_cfg <= 0 else min(stop_cfg, len(src))
    stride = int(cfg.get("drift_stride"))
    block = int(cfg.get("drift_block"))
    mask_sz = int(cfg.get("mask_sz"))
    pixel_nm = float(cfg.get("pixel_nm"))
    if markers is not None:
        safi_drift.validate_marker_bounds(markers, src.shape, mask_sz)

    print(f"数据集 {args.dataset}: frames {start}-{stop}, rois={rois.tolist()}"
          + (f", markers={markers.tolist()}" if markers is not None else ""))
    t0 = time.time()
    xcorr_full, xcorr_full_detail = safi_drift.track_xcorr(
        src, start, stop, stride, block, detail=True)
    runtimes = {"xcorr_full": time.time() - t0}
    print(f"xcorr_full 完成: {runtimes['xcorr_full']:.1f} s", flush=True)
    t0 = time.time()
    roi_error = ""
    try:
        xcorr_multi_roi, xcorr_roi_detail = safi_drift.track_xcorr_rois(
            src, rois, start, stop, stride, block,
            int(cfg.get("drift_xcorr_roi_size_px")),
            float(cfg.get("drift_xcorr_consistency_px")), detail=True)
    except safi_drift.DriftConsensusError as exc:
        xcorr_multi_roi, xcorr_roi_detail = None, exc.detail
        roi_error = str(exc)
    runtimes["xcorr_multi_roi"] = time.time() - t0
    print(f"xcorr_multi_roi {'拒绝' if roi_error else '完成'}: "
          f"{runtimes['xcorr_multi_roi']:.1f} s", flush=True)

    curves = {"xcorr_full": xcorr_full}
    details = {"xcorr_full": xcorr_full_detail}
    if xcorr_multi_roi is not None:
        curves["xcorr_multi_roi"] = xcorr_multi_roi
        details["xcorr_multi_roi"] = xcorr_roi_detail
    if markers is not None:
        t0 = time.time()
        marker, marker_detail = safi_drift.track_markers(
            src, markers, start, stop, mask_sz, stride, detail=True)
        runtimes["marker"] = time.time() - t0
        curves["marker"] = marker
        details["marker"] = marker_detail
        print(f"marker 完成: {runtimes['marker']:.1f} s", flush=True)

    held = _held_out_residuals(src, start, stop, stride, block, curves,
                               safi_drift.phase_shift)
    stats = _comparison_stats(curves, pixel_nm, xcorr_roi_detail, runtimes)
    stats["message"] = roi_error
    stats["held_out_rmse_nm"] = {
        name: ((np.sqrt(np.mean(held[:, 1 + 2*i:3 + 2*i] ** 2, axis=0))
                * pixel_nm).tolist() if len(held) else [None, None])
        for i, name in enumerate(curves)
    }
    stats.update({"dataset": args.dataset, "frames": [start, stop],
                  "rois_row_col": rois.tolist(),
                  "markers_row_col": (markers.tolist()
                                      if markers is not None else []),
                  "stride": stride,
                  "xcorr_block": block, "mask_sz": mask_sz,
                  "xcorr_roi_size_px": int(xcorr_roi_detail["roi_size_px"]),
                  "xcorr_consistency_px": float(
                      cfg.get("drift_xcorr_consistency_px")),
                  "pixel_nm": pixel_nm})

    stats = _json_safe(stats)
    out = args.output or os.path.join(cfg.out_dir(), "drift_comparison")
    os.makedirs(out, exist_ok=True)
    name = f"drift_compare_{safi_store.safe_dataset_name(args.dataset)}"
    # straight into ``out``, not through store.result_dir: this is a
    # diagnostic report written where --output says, not a pipeline product.
    # Routing it through the store would send it to the dataset's image folder
    # with the stage-2 products and silently ignore the folder the caller named.
    result_stem = os.path.join(out, name)
    figure_stem = os.path.join(out, name)
    os.makedirs(os.path.dirname(result_stem), exist_ok=True)
    arrays = {
        "xcorr": xcorr_full,
        "xcorr_full": xcorr_full,
        "xcorr_full_samples": xcorr_full_detail["samples"],
        "xcorr_multi_roi_samples": xcorr_roi_detail["samples"],
        "xcorr_per_roi": xcorr_roi_detail["per_roi"],
        "xcorr_roi_valid": xcorr_roi_detail["roi_valid"],
        "xcorr_roi_reasons": np.asarray(xcorr_roi_detail["roi_reasons"],
                                        dtype="U128"),
        "rois": rois,
        "held_out": held,
        "metadata_json": np.array(json.dumps(
            stats, ensure_ascii=False, allow_nan=False)),
    }
    if xcorr_multi_roi is not None:
        arrays["xcorr_multi_roi"] = xcorr_multi_roi
    if markers is not None:
        arrays.update(marker=curves["marker"], markers=markers,
                      marker_samples=details["marker"]["samples"])
    safi_mat.save(result_stem + ".mat", **arrays)
    with open(result_stem + ".json", "w", encoding="utf-8") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=2, allow_nan=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    for axis, label, color in ((1, "X / col", "tab:blue"),
                               (0, "Y / row", "tab:red")):
        a = ax[0, axis]
        for roi_index in range(3):
            reason = xcorr_roi_detail["roi_reasons"][roi_index]
            roi_label = f"ROI {roi_index + 1}" + (
                f" (removed: {reason})" if reason else "")
            a.plot(xcorr_roi_detail["samples"],
                   xcorr_roi_detail["per_roi"][:, roi_index, axis] * pixel_nm,
                   lw=.8, alpha=.7, label=roi_label)
        for name, style in (("xcorr_full", {"color": "black", "ls": "--"}),
                            ("xcorr_multi_roi", {"color": color, "lw": 1.8}),
                            ("marker", {"color": "tab:orange", "ls": ":"})):
            if name not in curves:
                continue
            x, plotted = _sample_curve(curves[name], details[name]["samples"],
                                       start)
            a.plot(x, plotted[:, axis] * pixel_nm, label=name, **style)
        a.set(title=f"{label} drift", xlabel="Frame", ylabel="Drift (nm)")
        a.grid(alpha=.25)
        a.legend(fontsize=8)
    compare_x = np.asarray(xcorr_roi_detail["samples"], float)
    reference_curve = curves[stats["curve_reference"]]
    _, reference = _sample_curve(reference_curve, compare_x, start)
    for name, curve in curves.items():
        if name == stats["curve_reference"]:
            continue
        _, compared = _sample_curve(curve, compare_x, start)
        delta = (compared - reference) * pixel_nm
        ax[1, 0].plot(compare_x, delta[:, 1], label=f"{name} X / col")
        ax[1, 0].plot(compare_x, delta[:, 0], ls="--",
                      label=f"{name} Y / row")
    ax[1, 0].axhline(0, color="black", lw=.7)
    ax[1, 0].set(title=f"Method minus {stats['curve_reference']}", xlabel="Frame",
                 ylabel="Difference (nm)")
    ax[1, 0].grid(alpha=.25); ax[1, 0].legend(fontsize=8)
    for i, name in enumerate(curves):
        residual = held[:, 1 + 2*i:3 + 2*i]
        magnitude = np.linalg.norm(residual, axis=1) * pixel_nm
        ax[1, 1].plot(held[:, 0], magnitude, "o-", ms=4, label=name)
    ax[1, 1].set(title="Held-out block registration residual",
                 xlabel="Frame", ylabel="Residual magnitude (nm)")
    ax[1, 1].grid(alpha=.25); ax[1, 1].legend()
    fig.suptitle(f"Drift-method comparison: {args.dataset} [{stats['status']}]")
    fig.tight_layout()
    paths = safi_figures.save_figure(fig, figure_stem + ".png", dpi=140)
    plt.close(fig)
    print(json.dumps(stats, ensure_ascii=False, indent=2, allow_nan=False))
    print(f"结果: {result_stem}.mat\n报告: {result_stem}.json\n图: {paths['png']}")
    return 2 if roi_error else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"漂移方法比较失败：{exc}", file=sys.stderr)
        raise
