"""Real-data对拍: Python ThunderSTORM vs MATLAB s1 on pbs2 (100 frames).

Reads frames 2001-2100 (1-based) from the real movie, runs the Python TS
engine, and compares event positions with the MATLAB s1 output for the same
frames. Reports: matched/missed/spurious events, position/intensity/sigma
differences (median, P95, max).
"""
from __future__ import annotations

import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
from safi_mat import load_matlab  # noqa: E402  MATLAB v5 or v7.3 (D-038)

DATA = r"E:\SAFI\data\2026-09-16\pd-tio2\pbs2"
FRAME_LO, FRAME_HI = 2000, 2100        # 0-based; MATLAB frames 2001-2100
PIXEL_NM = 106.4
MATCH_RADIUS_PX = 3.0                  # one-to-one matching radius

# ---- load MATLAB reference events for these frames ----
mat = load_matlab(os.path.join(DATA, "XYZ_all_combo.mat"))
seg0 = mat["XYZ_all_combo"][0, 0]     # segment 0: frames 1-4000
frames_col = seg0[:, 11].astype(int)  # 1-based analysis frame
sel = (frames_col >= FRAME_LO + 1) & (frames_col <= FRAME_HI)
matlab_events = seg0[sel]
print(f"MATLAB reference: {len(matlab_events)} events in frames "
      f"{FRAME_LO+1}-{FRAME_HI} (1-based)")

# MATLAB columns (0-based): 0=x_px(1b), 1=y_px(1b), 2=x_nm, 3=y_nm,
# 5=sigma_x_px, 6=sigma_y_px, 7=sigma_x_nm, 8=sigma_y_nm, 12=amplitude,
# 13=background, 14=intensity, 15=bkgstd
ml_x = matlab_events[:, 0] - 1        # 1-based → 0-based col
ml_y = matlab_events[:, 1] - 1        # 1-based → 0-based row
ml_sigma = matlab_events[:, 7]        # sigma_x_nm
ml_intensity = matlab_events[:, 14]
ml_frame = frames_col[sel] - 1        # → 0-based frame

# ---- read frames and subtract background ----
import safi_io as sio
src = sio.open_source(DATA)
print(f"Movie: {len(src)} frames, {src.shape}")

# in-situ background (matching MATLAB: ±1000 frame window)
# read with margins, subtract, then keep only the analysis frames
BKG_BACK, BKG_FWD = 1000, 1000
lo_margin = max(0, FRAME_LO - BKG_BACK)
hi_margin = min(len(src), FRAME_HI + BKG_FWD)
print(f"Reading frames {lo_margin}-{hi_margin-1} (with background margins)...")
stack = src.read_range(lo_margin, hi_margin)
print(f"  stack: {stack.shape}")
corrected, first = sio.insitu_background(stack, BKG_BACK, BKG_FWD)
# corrected[i] corresponds to movie frame (lo_margin + first + i)
# we want frames FRAME_LO to FRAME_HI-1
offset = FRAME_LO - (lo_margin + first)
analysis_frames = corrected[offset:offset + (FRAME_HI - FRAME_LO)]
print(f"  analysis frames: {analysis_frames.shape}")

# ---- run Python ThunderSTORM pipeline on each frame ----
from safi_thunderstorm import pipeline as tsp
from safi_thunderstorm import bridge as tsb

all_ts_events = []
for idx, frame in enumerate(analysis_frames):
    # clip to non-negative (TS filter handles its own background)
    clipped = np.maximum(frame, 0.0).astype(np.float64)
    frame_idx = FRAME_LO + idx
    molecules = tsp.run_analysis(clipped, frame_index=frame_idx)
    events = tsb.molecules_to_events(molecules, pixel_nm=PIXEL_NM)
    all_ts_events.append(events)
    if (idx + 1) % 20 == 0:
        print(f"  frame {idx+1}/{len(analysis_frames)}: "
              f"{len(molecules)} molecules", flush=True)

ts_events = np.vstack(all_ts_events) if all_ts_events else np.zeros((0, 1))
print(f"\nPython TS: {len(ts_events)} events")

# ---- one-to-one matching (greedy nearest within MATCH_RADIUS_PX) ----
ts_x = ts_events[:, 5]  # col index (need to find the right column)
import safi_detect as sd
C = sd.COL
ts_x = ts_events[:, C["col"]]
ts_y = ts_events[:, C["row"]]
ts_sigma = ts_events[:, C["sigma_x_nm"]]
ts_intensity = ts_events[:, C["intensity"]]

# for each MATLAB event, find the nearest TS event
used = set()
matched = []
for i in range(len(ml_x)):
    # only match within the same frame
    frame_mask = ts_events[:, C["frame"]].astype(int) == ml_frame[i]
    ts_indices = np.where(frame_mask)[0]
    if len(ts_indices) == 0:
        continue
    d = np.sqrt((ts_x[ts_indices] - ml_x[i]) ** 2
                + (ts_y[ts_indices] - ml_y[i]) ** 2)
    for j in ts_indices[np.argsort(d)]:
        if j not in used and d[list(ts_indices).index(j)] <= MATCH_RADIUS_PX:
            used.add(j)
            matched.append((i, j, d[list(ts_indices).index(j)]))
            break

n_matched = len(matched)
n_ml = len(ml_x)
n_ts = len(ts_events)
n_missed = n_ml - n_matched
n_spurious = n_ts - n_matched

print(f"\n=== 对拍结果（匹配半径 {MATCH_RADIUS_PX} px） ===")
print(f"  MATLAB 事件: {n_ml}")
print(f"  Python TS 事件: {n_ts}")
print(f"  匹配: {n_matched} ({100*n_matched/max(n_ml,1):.1f}% of MATLAB)")
print(f"  MATLAB 有但 TS 漏检: {n_missed}")
print(f"  TS 有但 MATLAB 没有: {n_spurious}")

if n_matched > 0:
    pos_diffs = np.array([d for _, _, d in matched])
    ml_idx = [i for i, _, _ in matched]
    ts_idx = [j for _, j, _ in matched]
    sigma_ml = ml_sigma[ml_idx]
    sigma_ts = ts_sigma[ts_idx]
    int_ml = ml_intensity[ml_idx]
    int_ts = ts_intensity[ts_idx]
    sigma_ratio = sigma_ts / np.maximum(sigma_ml, 1e-9)
    int_ratio = int_ts / np.maximum(int_ml, 1e-9)

    print(f"\n  位置误差 (px):")
    print(f"    median={np.median(pos_diffs):.3f}  "
          f"P95={np.percentile(pos_diffs, 95):.3f}  "
          f"max={pos_diffs.max():.3f}")
    print(f"\n  sigma 比值 (TS/MATLAB):")
    print(f"    median={np.median(sigma_ratio):.3f}  "
          f"P25={np.percentile(sigma_ratio, 25):.3f}  "
          f"P75={np.percentile(sigma_ratio, 75):.3f}")
    print(f"\n  强度比值 (TS/MATLAB):")
    print(f"    median={np.median(int_ratio):.3f}  "
          f"P25={np.percentile(int_ratio, 25):.3f}  "
          f"P75={np.percentile(int_ratio, 75):.3f}")
else:
    print("  (无匹配事件，无法计算误差统计)")

print("\n完成。")
