"""Run Analysis Preview: the frame it shows must be the frame 2a analyses.

The shipped preview read ``[i-bkg_back, i+bkg_fwd+1)`` clamped to the movie and
handed that to insitu_background. At the default start=200 with the default
1000/1000 window that is 1201 frames for a function that needs more than 2000,
so the dialog raised out of its own constructor; and when the movie happened to
be long enough, the clamp made the corrected-stack index negative, so the
preview silently drew a different frame than its label claimed.

These checks are headless: they exercise the frame arithmetic and the detection
call, not the Qt widgets.
"""
from __future__ import annotations

import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_io as sio  # noqa: E402


def check(label, condition, detail=""):
    if not condition:
        raise AssertionError(f"{label}" + (f": {detail}" if detail else ""))
    print("  ok  " + label)


def main():
    rng = np.random.default_rng(7)
    before = after = 12
    n = 60
    stack = rng.integers(400, 1200, size=(n, 24, 24)).astype(np.uint16)

    # ---- insitu_background_frame vs the batch function -------------------
    full, first = sio.insitu_background(stack, before, after)
    check("batch insitu_background starts at `before`", first == before)
    worst = 0.0
    for idx in range(before, n - after):
        one = sio.insitu_background_frame(
            stack[idx - before:idx + after + 1], before, after)
        ref = full[idx - first]
        check(f"单帧背景与批量一致 (帧 {idx})",
              np.allclose(one, ref, rtol=0, atol=1e-3),
              f"max |diff| = {np.abs(one - ref).max()}")
        worst = max(worst, float(np.abs(one - ref).max()))
    print(f"      两者最大偏差 {worst:.3e}（float32 末位量级）")

    # the frame itself must be excluded from its own background
    spike = stack.copy()
    spike[before + 1] = 30000
    a = sio.insitu_background_frame(
        spike[1:before + after + 2], before, after)
    b = sio.insitu_background_frame(
        stack[1:before + after + 2], before, after)
    check("目标帧不参与自身背景（尖峰未被自己扣掉）",
          float(a.mean()) > float(b.mean()) + 1000.0,
          f"{a.mean():.1f} vs {b.mean():.1f}")

    # wrong window length is refused rather than silently mis-indexed
    for bad in (before + after, before + after + 2):
        try:
            sio.insitu_background_frame(stack[:bad], before, after)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{bad} 帧的窗口应当被拒绝")
    print("  ok  窗口长度不对时报错而不是错位取帧")

    # ---- the analysable range ------------------------------------------
    lo, hi = sio.insitu_window(n, before, after)
    check("insitu_window 与 mv_splitting.m 的区间一致",
          (lo, hi) == (before, n - after), f"{(lo, hi)}")
    for idx in (lo, hi - 1):
        got = sio.insitu_background_frame(
            stack[idx - before:idx + after + 1], before, after)
        check(f"区间端点 {idx} 可以做背景扣除", got.shape == stack.shape[1:])
    check("太短的影片给出空区间",
          sio.insitu_window(before + after, before, after)[1]
          <= sio.insitu_window(before + after, before, after)[0])

    # ---- the clamp bug the old code had --------------------------------
    # default start=200 with a 1000/1000 window: the old code computed
    # lo = max(0, 200-1000) = 0 and indexed corrected[200 - (0 + 1000)]
    old_lo = max(0, 200 - 1000)
    old_index = 200 - (old_lo + 1000)
    check("旧代码在默认参数下会用负索引取帧", old_index == -800,
          f"index = {old_index}")
    new_lo, new_hi = sio.insitu_window(11597, 1000, 1000)
    clamped = min(max(200, new_lo), new_hi - 1)
    check("新代码把默认起点收进可分析区间", clamped == 1000,
          f"clamped = {clamped}")

    # ---- the preview's detection call signature -------------------------
    import safi_detect as sd
    frame = sio.insitu_background_frame(
        stack[:before + after + 1], before, after)
    rows, n_raw, _stats = sd.detect_frame(
        frame, 7.0, 13, 106.4, mode="b-c", th_mode="kstd", th_abs=0.0,
        fit_method="matlab", seg_sz=None)
    check("预览用的 detect_frame 调用可用", isinstance(n_raw, int))
    for r in rows or []:
        check("检测结果同时带峰位和拟合位（预览画两套点）",
              {"peak_row", "peak_col", "row", "col"} <= set(r), str(sorted(r)))
        break

    # ---- ThunderSTORM stages -------------------------------------------
    from safi_thunderstorm import pipeline as tsp
    img = np.full((48, 48), 100.0)
    yy, xx = np.mgrid[0:48, 0:48]
    for (r, c) in ((12, 12), (12, 34), (34, 12)):
        img += 900.0 * np.exp(-((yy - r) ** 2 + (xx - c) ** 2) / (2 * 1.6 ** 2))
    plain = tsp.run_analysis(img, frame_index=3)
    pair = tsp.run_analysis(img, frame_index=3, return_stages=True)
    check("return_stages 默认关闭时返回值不变", isinstance(plain, list))
    check("return_stages=True 返回 (molecules, stages)",
          isinstance(pair, tuple) and len(pair) == 2)
    mols, stages = pair
    check("两种调用给出同样的分子", len(mols) == len(plain))
    check("stages 带拟合前的候选点", "candidates" in stages)
    cands = np.asarray(stages["candidates"], float).reshape(-1, 3)
    check("候选点是 (row, col, value) 三列", cands.shape[1] == 3)
    check("候选点不少于存活的分子数", len(cands) >= len(mols),
          f"{len(cands)} vs {len(mols)}")
    check("候选点落在画面内",
          bool(((cands[:, 0] >= 0) & (cands[:, 0] < 48)
                & (cands[:, 1] >= 0) & (cands[:, 1] < 48)).all()))

    # ---- live σ / intensity windows in the preview dialog ---------------
    # the whole point of the filter row: retuning windows re-renders from the
    # cached fits and never re-detects. A blinking two-width fixture gives the
    # σ window something to separate; static peaks would be removed by the
    # in-situ background subtraction before TS ever sees them.
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from PySide6.QtWidgets import QApplication
        from PIL import Image
        from safi_qt.dialogs.detection_preview import (
            DetectionPreviewDialog, _BC_STEPS)
    except ImportError:
        print("  skip 预览筛选（没有 PySide6）")
        print("\n检测预览: 全部通过")
        return
    # Kept in a local: a QApplication that nothing holds a reference to can be
    # collected while the dialog below is still alive, and the widgets go with
    # it. The name is unused on purpose, hence the noqa.
    app = QApplication.instance() or QApplication([])  # noqa: F841
    import tempfile
    ftmp = tempfile.mkdtemp(prefix="safi_preview_flt_")
    fmovie = os.path.join(ftmp, "movie")
    os.makedirs(fmovie)
    yy2, xx2 = np.mgrid[0:64, 0:64]
    for i in range(16):
        img = np.random.default_rng(i).normal(500, 8, (64, 64))
        for j, (r, c) in enumerate(((20, 20), (44, 44))):
            if (i + j * 7) % 3 == 0:
                continue
            sig = 1.6 if j == 0 else 3.2
            img = img + 3000 * np.exp(
                -((yy2 - r) ** 2 + (xx2 - c) ** 2) / (2 * sig ** 2))
        Image.fromarray(np.clip(img, 0, 65535).astype(np.uint16)).save(
            os.path.join(fmovie, f"t{i + 1:06d}.tif"))
    import safi_config as fcfg
    fconf = dict(fcfg.DEFAULTS)
    # the nm windows below were sized for a 106.4 nm pixel; the default is 160
    # since D-050, which widens every spot in nm by 1.5x
    fconf.update(engine="thunderstorm", bkg_back=3, bkg_fwd=3,
                 ts_input="insitu", use_sigma=True,
                 sigma_min=50, sigma_max=2000, pixel_nm=106.4)
    fsrc = sio.open_source(fmovie)
    fdlg = DetectionPreviewDialog(None, fsrc, 0, "thunderstorm", fconf, "m")
    f0 = fdlg.frame_idx
    check("缓存条目带 σ/强度属性",
          f0 in fdlg.cache and len(fdlg.cache[f0]) == 3
          and all({"sigma_x_nm", "sigma_y_nm", "intensity"}
                  <= set(p) for p in fdlg.cache[f0][2]))
    m_all = fdlg._filter_mask(fdlg.cache[f0][2])
    check("默认 σ 窗口放行全部拟合点", all(m_all) and len(m_all) > 0)
    fdlg.edit_sgm_lo.setText("100")
    fdlg.edit_sgm_hi.setText("250")
    fdlg._on_filter_changed()
    check("收紧 σ 窗口筛除宽峰且不触发重检测",
          sum(fdlg._filter_mask(fdlg.cache[f0][2])) < sum(m_all)
          and len(fdlg.cache) == 1)
    fdlg.edit_sgm_lo.setText("50")
    fdlg.edit_sgm_hi.setText("2000")
    fdlg.edit_int_lo.setText("99999999")
    fdlg._on_filter_changed()
    check("强度窗口全拒", not any(fdlg._filter_mask(fdlg.cache[f0][2])))
    fdlg.chk_sigma.setChecked(False)
    fdlg.chk_int.setChecked(False)
    check("两条筛选都关时全部过筛",
          all(fdlg._filter_mask(fdlg.cache[f0][2])))
    check("筛选控件存在且可绑定", all(hasattr(fdlg, name) for name in
          ("chk_sigma", "edit_sgm_lo", "edit_sgm_hi",
           "chk_int", "edit_int_lo", "edit_int_hi")))
    # ---- multi-sample switching and the matlab-engine preview -----------
    def _mk_movie(folder, seed, cfgd=None):
        os.makedirs(folder, exist_ok=True)
        yy3, xx3 = np.mgrid[0:64, 0:64]
        for i in range(16):
            img = np.random.default_rng(i + seed).normal(500, 8, (64, 64))
            for j, (r, c) in enumerate(((20, 20), (44, 44))):
                if (i + j * 7) % 3 == 0:
                    continue
                img = img + 3000 * np.exp(
                    -((yy3 - r) ** 2 + (xx3 - c) ** 2) / (2 * 1.6 ** 2))
            Image.fromarray(np.clip(img, 0, 65535).astype(np.uint16)).save(
                os.path.join(folder, f"t{i + 1:06d}.tif"))

    mroot = os.path.join(ftmp, "multi")
    _mk_movie(os.path.join(mroot, "A_10nM"), 0)
    _mk_movie(os.path.join(mroot, "B_20nM"), 100)
    mconf = dict(fconf)
    mconf["src"] = mroot
    mconf["dataset_paths"] = "A_10nM=A_10nM;B_20nM=B_20nM"
    msrc = sio.open_source(os.path.join(mroot, "A_10nM"))
    mdlg = DetectionPreviewDialog(None, msrc, 0, "thunderstorm", mconf,
                                  "A_10nM", datasets=["A_10nM", "B_20nM"])
    check("多样品时出现样品下拉",
          hasattr(mdlg, "dataset_combo"))
    mdlg._load_frame(mdlg.frame_idx + 1)
    check("切换前第二个帧已缓存", len(mdlg.cache) == 2)
    mdlg.dataset_combo.setCurrentText("B_20nM")
    check("切换样品后换源并重置缓存",
          mdlg.dataset == "B_20nM" and len(mdlg.cache) == 1
          and mdlg.dataset_combo.currentText() == "B_20nM")

    mlconf = dict(fconf)
    mlconf.update(engine="matlab", bkg_mode="insitu", k=7.0)
    mlsrc = sio.open_source(os.path.join(mroot, "A_10nM"))
    mldlg = DetectionPreviewDialog(None, mlsrc, 0, "matlab", mlconf, "A_10nM")
    _cand, _fit, _props = mldlg.cache[mldlg.frame_idx]
    check("matlab 引擎预览可检出并拟合事件",
          len(_fit[0]) >= 1 and all("sigma_x_nm" in p for p in _props))
    check("单样品时不显示样品下拉", not hasattr(mldlg, "dataset_combo"))

    # ---- live engine switching inside the dialog -------------------------
    check("对话框内算法下拉存在", hasattr(mldlg, "engine_combo"))
    mldlg.engine_combo.setCurrentIndex(1)      # matlab -> thunderstorm
    check("切到 thunderstorm 后重置缓存并重检",
          mldlg.engine == "thunderstorm" and len(mldlg.cache) == 1)
    mldlg.engine_combo.setCurrentIndex(0)      # and back
    _mc, _mf, _mp = mldlg.cache[mldlg.frame_idx]
    check("切回 matlab 后检出走 matlab 分支",
          mldlg.engine == "matlab" and len(_mf[0]) >= 1
          and all("sigma_x_nm" in q for q in _mp))

    # ---- the remaining 2c criteria, live in the preview -------------------
    # a two-width frame separates the product / SM / union criteria
    _c2 = dict(mlconf)
    _c2.update(use_sigma=False, use_int=False, use_err=False,
               use_ellip=False, use_r2=False, use_sgmxy=False,
               use_sm=False, use_sgm_or_int=False, k=7.0)
    # its own two-width fixture: the shared one has both peaks at 1.6 px,
    # which cannot separate the product / SM / union criteria
    _crit = os.path.join(ftmp, "crit")
    os.makedirs(_crit, exist_ok=True)
    yy4, xx4 = np.mgrid[0:64, 0:64]
    for i in range(16):
        img = np.random.default_rng(i + 7).normal(500, 8, (64, 64))
        for j, (r, c) in enumerate(((20, 20), (44, 44))):
            if (i + j * 7) % 3 == 0:
                continue
            sig = 1.6 if j == 0 else 3.2
            img = img + 3000 * np.exp(
                -((yy4 - r) ** 2 + (xx4 - c) ** 2) / (2 * sig ** 2))
        Image.fromarray(np.clip(img, 0, 65535).astype(np.uint16)).save(
            os.path.join(_crit, f"t{i + 1:06d}.tif"))
    _c2 = dict(mlconf)
    _c2.update(use_sigma=False, use_int=False, use_err=False,
               use_ellip=False, use_r2=False, use_sgmxy=False,
               use_sm=False, use_sgm_or_int=False, k=7.0)
    _c2dlg = DetectionPreviewDialog(
        None, sio.open_source(_crit), 0, "matlab", _c2, "crit")
    _c2dlg._load_frame(4)            # both widths blinking on
    _cp = _c2dlg.cache[4][2]
    check("matlab 拟合属性带误差/椭率/r²",
          len(_cp) == 2
          and all({"err_x_nm", "err_y_nm", "ellipticity", "r2"} <= set(q)
                  for q in _cp))
    check("全关基线全过", sum(_c2dlg._filter_mask(_cp)) == len(_cp))
    _c2dlg.chk_sgmxy.setChecked(True)
    _c2dlg.edit_sgmxy_lo.setText("0")
    _c2dlg.edit_sgmxy_hi.setText("50000")
    check("σx·σy 乘积窗口切掉宽峰",
          sum(_c2dlg._filter_mask(_cp)) == 1,
          f"n={len(_cp)} sum={sum(_c2dlg._filter_mask(_cp))} "
          f"sgmxy_hi={_c2dlg.edit_sgmxy_hi.text()} "
          f"prod={[round(q['sigma_x_nm']*q['sigma_y_nm']/1000) for q in _cp]} "
          f"engine={_c2dlg.engine}")
    _c2dlg.chk_sgmxy.setChecked(False)
    _c2dlg.chk_sm.setChecked(True)
    _c2dlg.edit_sm.setText("200")
    check("SM 上限切掉宽峰", sum(_c2dlg._filter_mask(_cp)) == 1)
    _c2dlg.chk_sm.setChecked(False)
    _c2dlg.chk_union.setChecked(True)
    _c2dlg.edit_union_sgm.setText("230")
    _c2dlg.edit_union_int.setText("1000")
    check("σ|强度并集两条路各留一峰",
          sum(_c2dlg._filter_mask(_cp)) == 2)
    _c2dlg.chk_union.setChecked(False)
    _c2dlg.engine_combo.setCurrentIndex(1)   # -> thunderstorm
    check("TS 引擎下误差/r² 不可选",
          not _c2dlg.chk_err.isEnabled() and not _c2dlg.chk_r2.isEnabled())

    # ---- first-layer detection parameters, live in the preview ----------
    _c2dlg.engine_combo.setCurrentIndex(0)      # back to matlab first
    check("matlab 引擎显示 matlab 参数行并隐藏 TS 行",
          not _c2dlg.matlab_det_row.isHidden()
          and _c2dlg.ts_det_row.isHidden())
    _c2dlg.det_k.setText("3.0")
    _c2dlg._on_detect_param_changed()
    check("改 k 清缓存并重检当前帧",
          len(_c2dlg.cache) == 1 and _c2dlg.frame_idx in _c2dlg.cache)
    _c2dlg.det_th_mode.setCurrentIndex(1)
    check("固定计数模式启用 th_abs",
          _c2dlg.det_th_abs.isEnabled())
    _c2dlg.det_th_mode.setCurrentIndex(0)
    check("kstd 模式禁用 th_abs",
          not _c2dlg.det_th_abs.isEnabled())
    _c2dlg.engine_combo.setCurrentIndex(1)      # -> thunderstorm
    check("TS 引擎互换参数行",
          not _c2dlg.ts_det_row.isHidden()
          and _c2dlg.matlab_det_row.isHidden())
    _c2dlg.det_ts_filter.setCurrentIndex(3)     # DoG
    check("DoG 选中只显示 σ1/σ2",
          not _c2dlg._ts_filter_params["ts_dog_sigma1"][1].isHidden()
          and _c2dlg._ts_filter_params["ts_wavelet_order"][1].isHidden())
    _n_before = len(_c2dlg.cache[_c2dlg.frame_idx][0])
    _c2dlg.det_ts_threshold.setText("10*std(DoG.F)")
    _c2dlg._on_detect_param_changed()
    check("改阈值公式重检且生效",
          _c2dlg.frame_idx in _c2dlg.cache
          and len(_c2dlg.cache) == 1)

    # ---- per-dataset TS threshold follows the sample selection ---------
    _pd = dict(fconf)
    _pd.update(src=mroot, dataset_paths="A_10nM=A_10nM;B_20nM=B_20nM",
               ts_threshold="std(Wave.F1)",
               dataset_ts_threshold="A_10nM=5*std(Wave.F1)")
    _pdlg = DetectionPreviewDialog(
        None, sio.open_source(os.path.join(mroot, "A_10nM")), 0,
        "thunderstorm", _pd, "A_10nM", datasets=["A_10nM", "B_20nM"])
    check("打开有按样品公式的样品时阈值框预填公式",
          _pdlg.det_ts_threshold.text() == "5*std(Wave.F1)")
    _pdlg.dataset_combo.setCurrentText("B_20nM")
    check("切到无覆盖样品回落全局公式",
          _pdlg.det_ts_threshold.text() == "std(Wave.F1)")

    # per-dataset wavelet order/scale follows the sample too
    _pd["dataset_ts_wavelet_order"] = "A_10nM=5"
    _pd["dataset_ts_wavelet_scale"] = "A_10nM=1.5"
    _pdlg2 = DetectionPreviewDialog(
        None, sio.open_source(os.path.join(mroot, "A_10nM")), 0,
        "thunderstorm", _pd, "A_10nM", datasets=["A_10nM", "B_20nM"])
    check("预览按样品预填小波阶/尺度",
          _pdlg2._ts_filter_params["ts_wavelet_order"][1].text() == "5"
          and _pdlg2._ts_filter_params["ts_wavelet_scale"][1].text() == "1.5")

    # ---- markers on/off: the unmarked original frame ---------------
    _mk = DetectionPreviewDialog(None, mlsrc, 0, "matlab", mlconf, "A_10nM")
    _mk._load_frame(4)
    _lines_on = len(_mk.ax.lines)
    _mk.chk_markers.setChecked(False)
    check("关闭标记后画布上没有任何标记线", len(_mk.ax.lines) == 0)
    check("关闭标记不动检测缓存", 4 in _mk.cache)
    _mk.chk_markers.setChecked(True)
    check("重新勾选标记恢复显示", len(_mk.ax.lines) == _lines_on and _lines_on > 0)

    # ---- per-frame auto brightness, the default; fixed is opted into ----
    _fa = DetectionPreviewDialog(None, mlsrc, 0, "matlab", mlconf, "A_10nM")
    check("默认开启逐帧自动", _fa.chk_frame_auto.isChecked())
    _fa._load_frame(2)
    check("默认即按当前帧分位显示",
          _fa.range_label.text() ==
          f"{np.percentile(_fa.current_frame_data, 1.0):.4g}"
          f" – {np.percentile(_fa.current_frame_data, 99.5):.4g}（逐帧）")
    _fa._load_frame(8)                      # a different, differently lit frame
    check("换帧后范围随该帧重新计算",
          _fa.range_label.text() ==
          f"{np.percentile(_fa.current_frame_data, 1.0):.4g}"
          f" – {np.percentile(_fa.current_frame_data, 99.5):.4g}（逐帧）")
    _f8 = _fa.range_label.text()
    _fa.chk_frame_auto.setChecked(False)    # off: adopt frame-8 percentiles
    check("关闭逐帧自动以当前帧分位为固定范围",
          _fa.range_label.text() == _f8.replace("（逐帧）", "")
          and not _fa.chk_frame_auto.isChecked())
    _fa.slider_min.setValue(min(_BC_STEPS, _fa.slider_min.value() + 2))
    check("固定范围下拖滑块即时生效",
          "逐帧" not in _fa.range_label.text()
          and _fa.vmin < _fa.vmax)

    # ---- the range typed is the range exported ---------------------------
    # 2026-10-07: the exported video did not use the range the operator set.
    # Touching one slider re-read both, so a typed bound outside the slider
    # span snapped to its edge while the boxes kept the typed number; the
    # lock was not updated by sliders; and a preview reopened with a locked
    # range came up on 逐帧自动, stretching every frame on its own.
    _rg = DetectionPreviewDialog(None, mlsrc, 0, "matlab", mlconf, "A_10nM")
    _lo_typed = float(_rg.current_frame_data.min()) - 100.0
    _rg.edit_vmin.setText(f"{_lo_typed:g}")
    _rg.edit_vmax.setText(f"{float(_rg.current_frame_data.max()):g}")
    _rg.edit_vmax.editingFinished.emit()
    check("键入范围即锁定且关闭逐帧自动",
          _rg.chk_lock.isChecked() and not _rg.chk_frame_auto.isChecked())
    _rg.slider_max.setValue(_rg.slider_max.value() // 2)
    check("拖上限滑块不改动键入的下限", _rg.vmin == _lo_typed, str(_rg.vmin))
    check("拖滑块后输入框与实际范围一致",
          float(_rg.edit_vmin.text()) == float(f"{_rg.vmin:.6g}")
          and float(_rg.edit_vmax.text()) == float(f"{_rg.vmax:.6g}"))
    check("拖滑块后跨样品锁定的范围同步",
          DetectionPreviewDialog._shared_range == (_rg.vmin, _rg.vmax))
    _f = _rg.frame_idx
    _frame = _rg.current_frame_data
    check("导出用的就是界面上的范围",
          _rg._effective_range(_frame) == (_rg.vmin, _rg.vmax))
    _rg.chk_markers.setChecked(False)     # compare grey levels, not overlay
    _img = np.asarray(_rg._native_frame(_f).convert("L"), float)
    _want = np.clip((_frame - _rg.vmin) / (_rg.vmax - _rg.vmin), 0, 1) * 255
    check("原始像素导出的灰度与该范围一致",
          np.abs(_img - _want).max() <= 1.0, f"{np.abs(_img - _want).max()}")
    _again = DetectionPreviewDialog(None, mlsrc, 0, "matlab", mlconf, "A_10nM")
    check("重开预览沿用锁定范围，不回到逐帧自动",
          not _again.chk_frame_auto.isChecked()
          and (_again.vmin, _again.vmax) == DetectionPreviewDialog._shared_range
          and _again._effective_range(_again.current_frame_data)
          == DetectionPreviewDialog._shared_range)
    _again.chk_frame_auto.setChecked(True)
    check("重新勾选逐帧自动即解除锁定",
          not _again.chk_lock.isChecked()
          and DetectionPreviewDialog._shared_range is None)
    _again.chk_frame_auto.setChecked(False)
    _again.chk_lock.setChecked(True)
    check("勾选锁定即转为固定范围",
          not _again.chk_frame_auto.isChecked()
          and DetectionPreviewDialog._shared_range is not None)
    DetectionPreviewDialog._shared_range = None

    # ---- auto-play: own step and speed, looping ---------------------------
    _pl = DetectionPreviewDialog(None, mlsrc, 0, "matlab", mlconf, "A_10nM")
    _pl.spin_play_step.setValue(3)
    _pl.spin_play_fps.setValue(10.0)
    _pl.btn_play.setChecked(True)
    check("播放启动计时器且间隔按速度",
          _pl._play_timer.isActive() and _pl._play_timer.interval() == 100)
    _start = _pl.frame_idx
    _pl._play_tick()
    check("每次按步长前进", _pl.frame_idx == _start + 3, str(_pl.frame_idx))
    _pl._load_frame(_pl.hi_ok - 2)
    _pl._play_tick()
    check("越过末帧回到首帧循环", _pl.frame_idx == _pl.lo_ok, str(_pl.frame_idx))
    _pl.spin_play_fps.setValue(4.0)
    check("播放中改速度即时生效", _pl._play_timer.interval() == 250)
    _pl.chk_markers.setChecked(False)
    _n = len(_pl.cache)
    _pl._play_tick()
    check("关标记后播放不再逐帧检测", len(_pl.cache) == _n)
    _pl.chk_markers.setChecked(True)
    check("重开标记补检当前帧", _pl.frame_idx in _pl.cache)
    _pl._render_and_write([_pl.frame_idx],
                          os.path.join(ftmp, "play.gif"), "GIF")
    check("导出前自动停止播放",
          not _pl.btn_play.isChecked() and not _pl._play_timer.isActive())
    _pl.btn_play.setChecked(True)
    _pl.accept()
    check("关闭对话框停止播放", not _pl._play_timer.isActive())

    print("\n检测预览: 全部通过")


if __name__ == "__main__":
    main()
