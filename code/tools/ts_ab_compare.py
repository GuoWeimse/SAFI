"""Controlled A/B: ImageJ ThunderSTORM plugin vs the Python port.

One synthetic frame, one config (the shipped ts_* defaults, which mirror the
plugin's factory settings), both engines, event-by-event comparison. ImageJ
is driven by safi_thunderstorm.imagej_runner; the Python side gets the *raw*
frame and the same Camera, so both sides run the identical numeric path
(no SAFI background subtraction, no zero-clip -- those are pipeline wiring,
not the algorithm, and would make the comparison meaningless).
"""
from __future__ import annotations

import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_config as cfg                      # noqa: E402
from safi_thunderstorm import bridge as tsb    # noqa: E402
from safi_thunderstorm import imagej_runner as ij   # noqa: E402
from safi_thunderstorm import pipeline as tsp   # noqa: E402
from safi_thunderstorm.camera import Camera     # noqa: E402

MATCH_RADIUS_PX = 1.5


def make_frame(seed=3, size=128):
    """Ten Gaussian peaks on a Poisson background, uint16."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    img = rng.poisson(90, (size, size)).astype(float) + 420.0   # offset-ish
    peaks = [
        (30.3, 25.7, 2500.0), (70.2, 60.8, 4000.0), (100.5, 30.1, 1200.0),
        (40.9, 95.6, 800.0), (110.8, 100.4, 3000.0), (55.0, 45.0, 2000.0),
        (58.0, 48.0, 1500.0),          # close pair, 4.2 px apart
        (85.0, 20.0, 3500.0), (88.5, 22.5, 2500.0),   # closer pair, 3.5 px
        (5.0, 122.0, 2200.0),          # near the corner
    ]
    for (cx, cy, amp) in peaks:
        img += amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2)
                            / (2 * 1.6 ** 2))
    return np.clip(img, 0, 65535).astype(np.uint16), peaks


def main():
    if not ij.imagej_available():
        print("SKIP: 本机没有 ImageJ/ThunderSTORM")
        return 0
    frame, truth = make_frame()
    pixel_nm = 106.4

    # the shipped defaults == the plugin's factory settings
    ts_cfg = {k: v for k, v in cfg.DEFAULTS.items() if k.startswith("ts_")}
    ts_cfg["ts_camera_offset"] = 414.0
    ts_cfg["ts_camera_photons_2_adu"] = 3.6

    import tempfile
    tmp = tempfile.mkdtemp(prefix="ts_ab_")
    tif = os.path.join(tmp, "ab.tif")
    csv_ij = os.path.join(tmp, "imagej.csv")
    from PIL import Image
    Image.fromarray(frame).save(tif)

    # ---- ImageJ side ------------------------------------------------------
    ij.run_thunderstorm_analysis(tif, csv_ij, ts_cfg, timeout=240)
    mols_ij = tsb.import_csv(csv_ij, pixel_nm=pixel_nm)
    print(f"ImageJ 插件: {len(mols_ij)} 个事件")

    # ---- Python side: raw frame, same camera, no clipping ------------------
    camera = Camera.from_ts_config(ts_cfg)
    mols_py = tsp.run_analysis(frame.astype(float), frame_index=0,
                               config=dict(ts_cfg), camera=camera)
    print(f"Python 移植: {len(mols_py)} 个事件")

    # ---- match in pixel units ----------------------------------------------
    # Both sides are in the python convention here: import_csv converts the
    # plugin's coordinates (0-based, centres at half-integers) down by the
    # calibrated 0.5 px, and run_analysis reports that convention directly.
    # Before that conversion existed this comparison would have reported a
    # systematic 0.5 px offset in x and y and called it an algorithm
    # difference. See representation.ORIGIN_CALIBRATION.
    def xy_px(mols):
        return np.array([[m["x"], m["y"]] for m in mols], float).reshape(-1, 2)
    pij, ppy = xy_px(mols_ij), xy_px(mols_py)
    used, pairs = set(), []
    for i, p in enumerate(ppy):
        if not len(pij):
            break
        d = np.hypot(pij[:, 0] - p[0], pij[:, 1] - p[1])
        d[sorted(used)] = np.inf
        j = int(np.argmin(d))
        if d[j] <= MATCH_RADIUS_PX:
            used.add(j)
            pairs.append((i, j, d[j]))
    print(f"配对 {len(pairs)}/{min(len(pij), len(ppy))}"
          f"（半径 {MATCH_RADIUS_PX} px）")

    print(f"\n{'量':<12}{'中位差':>12}{'P90':>12}{'最大':>12}")
    for key, label, scale in (("x", "x (px)", 1.0), ("y", "y (px)", 1.0),
                              ("sigma", "sigma (px)", 1.0),
                              ("intensity", "强度 (相对)", None),
                              ("offset", "背景 offset", 1.0)):
        diffs = []
        for i, j, _d in pairs:
            a, b = mols_py[i].get(key), mols_ij[j].get(key)
            if a is None or b is None:
                continue
            if scale is None:      # intensity: ratio, skip zeros
                if abs(b) > 1e-9:
                    diffs.append(a / b)
            else:
                diffs.append((a - b) * scale)
        if not diffs:
            continue
        d = np.abs(np.array(diffs))
        if scale is None:
            r = np.array(diffs)
            print(f"{label:<12}{np.median(r):>12.4f}{np.percentile(r, 90):>12.4f}"
                  f"{r.max():>12.4f}   (1.000 = 一致，比值)")
        else:
            print(f"{label:<12}{np.median(d):>12.4g}{np.percentile(d, 90):>12.4g}"
                  f"{d.max():>12.4g}")

    # unmatched, if any
    left_ij = [j for j in range(len(pij)) if j not in used]
    matched_py = {i for i, _, _ in pairs}
    left_py = [i for i in range(len(ppy)) if i not in matched_py]
    if left_ij:
        print(f"\n仅 ImageJ: {[(round(pij[j][0],2), round(pij[j][1],2)) for j in left_ij]}")
    if left_py:
        print(f"仅 Python: {[(round(ppy[i][0],2), round(ppy[i][1],2)) for i in left_py]}")

    # constant-shift check: a 0.5/1.0 px offset means a convention bug, not noise
    if len(pairs) >= 3:
        dx = np.array([mols_py[i]["x"] - mols_ij[j]["x"] for i, j, _ in pairs])
        dy = np.array([mols_py[i]["y"] - mols_ij[j]["y"] for i, j, _ in pairs])
        print(f"\n系统偏移 dx={np.median(dx):+.4f} px  dy={np.median(dy):+.4f} px"
              f"（std {dx.std():.4f}/{dy.std():.4f}）")
    print(f"\n真值 {len(truth)} 峰；ImageJ {len(mols_ij)}；Python {len(mols_py)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
