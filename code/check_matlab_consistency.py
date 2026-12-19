"""Python 与 MATLAB 两侧的采集常数必须一致。

两套实现算同一批数据，如果连曝光和像元都不一样，任何"结果对不上"的排查
都会先卡在这里。而这类不一致**不会有任何报错**——2026-08 之前就存在一个：
面板默认 IM_info = 177.8，而 s1_v9_iQpalm.m 里写的是 266.7，差 1.5 倍，
经面板跑的人和直接跑脚本的人拿到的 nm 值一直不同，没有人会发现。

所以把它变成一条会失败的检查。只查**冻结的采集与背景默认值**（曝光、
像元、in-situ 前后窗口），不查允许操作者逐次试验的阈值和事件筛选范围。

    python check_matlab_consistency.py
"""
from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safi_config as cfg          # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MATLAB = os.path.join(os.path.dirname(HERE), "matlab", "v9_20240724_th_seg")

# 只列属于**本实验**的脚本。threshold_check/ 与 FL_trajectory/ 是组里带来的
# 别的实验的例子（2021 TiO2 PAINT 用 30 ms，2020 Cy3.5 用 166.7 nm），
# 那些常数是那些实验的真值，不该被对齐——把它们拉进来才是错的。
SCRIPTS = ["s1_v9_iQpalm.m", "s2_dft.m", "s3_v9_filter.m",
           "s3_v9_filter_fig_show.m"]

ok_all = True


def ck(name, cond, detail=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"  [{'ok ' if cond else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))


def find(text, pattern):
    """第一个未被注释掉的匹配。MATLAB 的注释是 %。"""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("%"):
            continue
        m = re.search(pattern, line)
        if m:
            return m
    return None


py_exp = float(cfg.get("exp_time"))
py_px = float(cfg.get("pixel_nm"))
py_bkg = (int(cfg.get("bkg_back")), int(cfg.get("bkg_fwd")))
pixel_source = (f"{cfg.get('pixel_base')} / {cfg.get('magnification')}"
                if cfg.get("pixel_auto") else "direct final calibration")
print(f"Python: exp_time={py_exp} s, pixel_nm={py_px} nm ({pixel_source}), "
      f"num_frame_bkg={py_bkg}")

if not os.path.isdir(MATLAB):
    print(f"  找不到 MATLAB 目录: {MATLAB}")
    sys.exit(1)

for name in SCRIPTS:
    p = os.path.join(MATLAB, name)
    if not os.path.isfile(p):
        ck(f"{name} 存在", False)
        continue
    with open(p, encoding="utf-8", errors="replace") as fh:
        text = fh.read()

    m = find(text, r"exp_time\s*=\s*([0-9.eE+-]+)")
    if m:
        v = float(m.group(1))
        ck(f"{name}: exp_time", abs(v - py_exp) < 1e-12, f"{v} vs Python {py_exp}")
    else:
        print(f"  [--  ] {name}: 没有 exp_time")

    m = find(text, r"IM_info\s*=\s*\[\s*([0-9.eE+-]+)\s+([0-9.eE+-]+)\s*\]")
    if m:
        vx, vy = float(m.group(1)), float(m.group(2))
        ck(f"{name}: IM_info x", abs(vx - py_px) < 0.05, f"{vx} vs Python {py_px}")
        ck(f"{name}: IM_info x==y", abs(vx - vy) < 1e-12, f"{vx} vs {vy}")
    else:
        print(f"  [--  ] {name}: 没有 IM_info")

    m = find(text, r"num_frame_bkg\s*=\s*\[\s*([0-9]+)\s*[, ]\s*([0-9]+)\s*\]")
    if m:
        value = (int(m.group(1)), int(m.group(2)))
        ck(f"{name}: num_frame_bkg", value == py_bkg,
           f"{value} vs Python {py_bkg}")
    else:
        ck(f"{name}: 找到 num_frame_bkg", False)

# 面板的默认值同样要对上——它是另一条进入流程的路径，而且正是它当年与脚本
# 分了叉。这里查的是 defaults() 里的 px/py 与 expT。
gui = os.path.join(MATLAB, "iQpalm_gui.m")
if os.path.isfile(gui):
    with open(gui, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    m = re.search(r"'px'\s*,\s*([0-9.]+)\s*,\s*'py'\s*,\s*([0-9.]+)", text)
    if m:
        ck("iQpalm_gui defaults: px/py",
           abs(float(m.group(1)) - py_px) < 0.05
           and abs(float(m.group(2)) - py_px) < 0.05,
           f"{m.group(1)}/{m.group(2)} vs Python {py_px}")
    else:
        ck("iQpalm_gui defaults: 找到 px/py", False)
    m = re.search(r"'expT'\s*,\s*([0-9.]+)", text)
    if m:
        ck("iQpalm_gui defaults: expT",
           abs(float(m.group(1)) - py_exp) < 1e-12,
           f"{m.group(1)} vs Python {py_exp}")
    else:
        ck("iQpalm_gui defaults: 找到 expT", False)
    m = re.search(r"'bkgB'\s*,\s*([0-9]+)\s*,\s*'bkgA'\s*,\s*([0-9]+)", text)
    if m:
        value = (int(m.group(1)), int(m.group(2)))
        ck("iQpalm_gui defaults: bkgB/bkgA", value == py_bkg,
           f"{value} vs Python {py_bkg}")
    else:
        ck("iQpalm_gui defaults: 找到 bkgB/bkgA", False)

# The real-data parity harness is another scientific entry path. Its defaults
# must not silently keep an older calibration or background window.
crosscheck = os.path.join(os.path.dirname(MATLAB), "crosscheck_export.m")
if os.path.isfile(crosscheck):
    with open(crosscheck, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    m = re.search(r"isempty\(px\).*?px\s*=\s*([0-9.]+)", text)
    ck("crosscheck_export defaults: pixel_nm",
       bool(m) and abs(float(m.group(1)) - py_px) < 0.05,
       f"{m.group(1) if m else 'missing'} vs Python {py_px}")
    m = find(text, r"num_frame_bkg\s*=\s*\[\s*([0-9]+)\s+([0-9]+)\s*\]")
    value = (int(m.group(1)), int(m.group(2))) if m else None
    ck("crosscheck_export defaults: num_frame_bkg", value == py_bkg,
       f"{value} vs Python {py_bkg}")
    m = re.search(r"isempty\(nload\).*?nload\s*=\s*([0-9]+)", text)
    ck("crosscheck_export defaults: 100 targets plus context",
       bool(m) and int(m.group(1)) == 100 + sum(py_bkg),
       f"{m.group(1) if m else 'missing'} vs {100 + sum(py_bkg)}")
    # crosscheck_python compares iQ_pkfnd_th_seg against the configured
    # segment size and refuses another one, so the default export must use it
    py_seg = (int(cfg.get("seg_row")), int(cfg.get("seg_col")))
    m = re.search(r"isempty\(seg_sz\).*?seg_sz\s*=\s*\[\s*([0-9]+)\s*[, ]\s*([0-9]+)\s*\]",
                  text)
    value = (int(m.group(1)), int(m.group(2))) if m else None
    ck("crosscheck_export defaults: seg_sz", value == py_seg,
       f"{value} vs Python seg_row/seg_col {py_seg}")
else:
    ck("crosscheck_export.m 存在", False)

# 路径：F 盘已经在 2026-08-07 删除，任何残留的 F:\data 都是断的
stale = []
for root, dirs, files in os.walk(MATLAB):
    dirs[:] = [d for d in dirs if d not in ("data_output",)]
    for f in files:
        if not f.endswith(".m"):
            continue
        fp = os.path.join(root, f)
        with open(fp, encoding="utf-8", errors="replace") as fh:
            for i, line in enumerate(fh, 1):
                s = line.strip()
                if s.startswith("%"):
                    continue
                if re.search(r"F:\\data\\SAFI", line):
                    stale.append(f"{os.path.relpath(fp, MATLAB)}:{i}")
ck("没有指向已删除 F 盘的路径", not stale, "; ".join(stale[:4]))

print("\n" + ("两侧采集常数一致。" if ok_all else
              "两侧不一致——先决定哪边对，再改，不要凑。"))
sys.exit(0 if ok_all else 1)
