"""2c nine-panel figure: panels 5, 6 and 9 bin the way fig_show_v7_4.m does.

  panel 5  hist(sigma_x, 50)                 50 bins, x limited to the sigma window
  panel 6  histfit(Err_x, 100, 'gamma')      100 bins plus a gamma curve
  panel 9  hist(intensity, 100)              100 bins over the full range

Every axis range follows fig_show_v7_4.m too (operator request 2026-10-16);
the reference numbers below were read off s3's saved rz50 Fig.1 in MATLAB.

Panel 9 used to clip at the 99.5th percentile before binning, which does not
drop the tail but moves it into the last bin and draws a spike the data does
not contain. Panel 5's Gaussian overlay failed silently on real data: a sigma
histogram is cut at its mode by the filter's lower limit, and an unbounded fit
never converges there; iQ_fitGauss1 bounds the centre and so does the port.
"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import matplotlib  # noqa: E402
matplotlib.use("Agg")

import safi_detect as sd  # noqa: E402
import step3_events as s3  # noqa: E402

count = 0


def check(label, condition, detail=""):
    global count
    count += 1
    if not condition:
        raise AssertionError(label + (f": {detail}" if detail else ""))
    print("  ok  " + label)


def bars(ax):
    return [p for p in ax.patches if p.get_width() > 0]


def main():
    # -- the bounded gauss1 fit ------------------------------------------
    # measured on pd-tio2/ar50: the sigma_x counts below fit_max, cut at 100 nm
    counts = np.array([506, 251, 111, 50, 32, 30, 23, 11, 7, 6, 5, 2, 4, 5, 3],
                      float)
    centres = np.linspace(106.7, 293.3, len(counts))
    a, b, c = s3._fit_gauss1(centres, counts)
    check("峰值在左边界时高斯拟合仍收敛（旧的无约束拟合在这里失败）",
          np.isfinite(a) and np.isfinite(b) and np.isfinite(c),
          f"{a}, {b}, {c}")
    check("中心被约束在数据范围内，钉在左端附近",
          centres.min() <= b <= centres.min() + 10, str(b))

    xs = np.linspace(0, 100, 41)
    ys = 80 * np.exp(-((xs - 55) / 12) ** 2)
    a2, b2, c2 = s3._fit_gauss1(xs, ys)
    check("有内部峰值时恢复出真值", abs(b2 - 55) < 0.5 and abs(c2 - 12) < 0.5,
          f"b={b2:.3f}, c={c2:.3f}")
    check("少于 3 点返回 NaN", np.isnan(s3._fit_gauss1([1, 2], [3, 4])[0]))
    check("标准差按 normfit 取 N-1",
          abs(s3._sample_std([1.0, 2.0, 3.0, 4.0])
              - np.std([1.0, 2.0, 3.0, 4.0], ddof=1)) < 1e-12)

    # -- axis ranges: s3's saved rz50 Fig.1 (sgm0 and sgm100), read in MATLAB
    check("自动范围：帧 0.9..67577.7 → [0, 80000]",
          s3._matlab_auto_limits(0.9, 67577.7) == (0.0, 80000.0))
    for top, want in ((49, 50), (363416, 4e5), (264016, 3e5), (4, 4),
                      (2106, 2500), (887, 1000)):
        got = s3._matlab_auto_limits(0, top)
        check(f"自动范围：最高 {top} → [0, {want:g}]", got == (0.0, float(want)),
              str(got))
    check("自动范围：误差 1.8..99.9 → [0, 100]",
          s3._matlab_auto_limits(1.8, 99.9) == (0.0, 100.0))
    e = s3._matlab_numbins_edges(np.array([1.0, 67577.0]), 68578)
    check("histogram(帧, 68578) 的箱边是 0.9 + k*0.9854",
          len(e) == 68579 and abs(e[0] - 0.9) < 1e-9
          and abs((e[1] - e[0]) - 0.9854) < 1e-9, f"{e[0]}, {e[1] - e[0]}")
    e = s3._matlab_numbins_edges(np.array([0.345, 99.99]), 100)
    check("histfit(误差, 100) 的箱边落在 0..100",
          abs(e[0]) < 1e-12 and abs(e[-1] - 100.0) < 1e-9, f"{e[0]}..{e[-1]}")
    span = s3._pcolor_span(s3._matlab_edges(np.array([212.8, 54264.0]), 300.0))
    check("定位密度图：首箱中心到末箱中心",
          np.allclose(span, (62.8, 54362.8)), str(span))
    span = s3._pcolor_span(s3._matlab_edges(np.array([0.196431, 498.771]), 10.0))
    check("σ 二维图同理", np.allclose(span, (-4.80357, 495.196), atol=1e-3),
          str(span))
    ibin = (396815 - 690.371) / ((498.771 - 0.196431) / 10)
    span = s3._pcolor_span(s3._matlab_edges(np.array([690.371, 396815.0]), ibin))
    check("强度二维图的强度轴", np.allclose(span, (-3282.2, 393975), atol=2),
          str(span))
    # s3's window on screen (~1280 px wide): 'spots vs time' stays at the
    # last bin edge, ticked every 2x10^4, rather than rounding out to 80000
    got = s3._matlab_auto_limits(0.9, 67577.66, 4)
    check("屏幕尺寸下 spots vs time 横轴停在末箱 0..67577.66",
          got == (0.0, 67577.66), str(got))
    check("其刻度 0, 2, 4, 6 ×10^4",
          s3._matlab_ticks(0.0, 67577.66, 4).tolist() == [0, 2e4, 4e4, 6e4])
    check("sgm100 误差直方图横轴 1.8..99.9 → [0, 100]",
          s3._matlab_auto_limits(1.8, 99.9, 4) == (0.0, 100.0))
    for lo, hi, most, want in ((0, 500, 4, [0, 200, 400]),
                               (-4.80357, 495.196, 4, [0, 200, 400]),
                               (-4.80357, 495.196, 5, [0, 100, 200, 300, 400]),
                               (0, 298109, 6, [0, 5e4, 1e5, 1.5e5, 2e5, 2.5e5]),
                               (690.371, 396815, 4, [1e5, 2e5, 3e5]),
                               (0, 1.48472e6, 6, [0, 5e5, 1e6])):
        got = s3._matlab_ticks(lo, hi, most).tolist()
        check(f"刻度 [{lo:g}, {hi:g}] 至多 {most} 个 → {want}",
              np.allclose(got, want), str(got))
    fmt = s3._matlab_formatter()
    for locs, want in (([2e4, 4e4, 6e4, 8e4, 1e5], 4), ([0, 1e5, 2.5e5], 5),
                       ([0, 5e5, 1e6], 5), ([0, 500, 2500], 0),
                       ([0, 5e5, 1e6, 1.5e6], 5),
                       ([5e3, 1e4, 2.5e4, 5e4], 4)):
        fmt.locs = locs
        fmt._set_order_of_magnitude()
        check(f"×10^n：最大刻度 {max(locs):g} → n = {want}",
              fmt.orderOfMagnitude == want, str(fmt.orderOfMagnitude))
    # Fig.4's text and binning, against strings in s3's saved Fig.4
    for value, text in ((41263.0203, "41263.0203"), (-27.8202, "-27.8202"),
                        (0.035945, "0.035945"), (0.079046, "0.079046"),
                        (225874223.4364, "225874223.4364"), (-100.363, "-100.363"),
                        (0.0099638, "0.0099638"), (0.05032, "0.05032"),
                        (14993.0, "14993")):
        got = s3._matlab_num2str(value)
        check(f"num2str({value!r}) = {text}", got == text, got)
    got = s3._matlab_hist_centres([0.05, 0.05, 0.1, 0.149, 0.15, 0.4],
                                  [0.05, 0.1, 0.15]).tolist()
    check("hist(x, centres)：中点分界、两端开放、左闭", got == [2, 1, 3], str(got))
    tx = 0.05 * np.arange(1, 20)
    fa, fb = s3._fit_exp1(tx, 1000 * np.exp(-20 * tx))
    check("iQ_fitExp1 的移植在精确指数上还原参数",
          abs(fa - 1000) < 1e-6 and abs(fb + 20) < 1e-9, f"{fa}, {fb}")
    h = s3._hist2d(np.array([1.0, 0.0]), np.array([1.0, 2.0]),
                   np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0]))
    check("hist2d.m：行左开右闭、列左闭右开，落在首行下沿和末列上沿的不计",
          h.tolist() == [[0.0, 1.0], [0.0, 0.0]], str(h.tolist()))

    # -- the figure itself ------------------------------------------------
    rng = np.random.default_rng(0)
    n = 1200
    ev = np.zeros((n, len(sd.COLUMNS)))
    col = sd.COL
    ev[:, col["frame"]] = rng.integers(0, 2000, n)
    ev[:, col["row"]] = rng.uniform(0, 512, n)
    ev[:, col["col"]] = rng.uniform(0, 512, n)
    ev[:, col["x_nm"]] = ev[:, col["col"]] * 106.4
    ev[:, col["y_nm"]] = ev[:, col["row"]] * 106.4
    ev[:, col["sigma_x_nm"]] = 100 + rng.gamma(1.5, 25, n)
    ev[:, col["sigma_y_nm"]] = ev[:, col["sigma_x_nm"]] * rng.uniform(.9, 1.1, n)
    ev[:, col["err_x_nm"]] = rng.gamma(2.0, 9.0, n)
    ev[:, col["err_y_nm"]] = ev[:, col["err_x_nm"]]
    ev[:, col["intensity"]] = rng.lognormal(10, .7, n)
    ev[5, col["intensity"]] = 9.9e5             # one far outlier
    # the TS branch writes NaN for what it could not compute (V3.1)
    ev[7, col["err_x_nm"]] = np.nan
    ev[9, col["intensity"]] = np.nan

    captured = {}
    tmp = tempfile.mkdtemp(prefix="safi_ninepanel_")
    original_dir = s3.store.figure_dir
    original_save = s3.safi_figures.save_figure
    s3.store.figure_dir = lambda *a, **k: tmp
    s3.safi_figures.save_figure = (
        lambda fig, path, dpi=120, matlab_data=False:
        captured.setdefault("fig", fig))
    try:
        s3.nine_panel(ev, "synthetic", 6.0)
    finally:
        s3.store.figure_dir = original_dir
        s3.safi_figures.save_figure = original_save
    fig = captured.get("fig")
    check("含 NaN 的误差/强度不让整张图失败", fig is not None)
    ax = fig.axes
    # axes: 0 density, 1 colorbar, 2 scatter, 3 activity, 4 sigma 2D,
    # 5 sigma hist, 6 error hist, ... ; find them by their x labels instead
    by_label = {}
    for a in ax:
        by_label.setdefault(a.get_xlabel(), []).append(a)
    sigma_label = r"$\sigma_\mathrm{x}$ (nm)"
    p5 = [a for a in by_label.get(sigma_label, []) if bars(a)][0]
    p6 = by_label["Error x (nm)"][0]
    p9 = by_label["intensity (counts)"][-1]

    check("面板 5 是 50 箱", len(bars(p5)) == 50, str(len(bars(p5))))
    lo, hi = p5.get_xlim()
    # xlim([FIL(2,1), FIL(3,1)])：本轮下限到 σ 上限（操作者 2026-10-16 要求
    # 坐标范围与 MATLAB 同算法，取代 2026-09-26 的"一律从 0 起"）
    want = (float(s3.cfg.get("sigma_min")), float(s3.cfg.get("sigma_max")))
    check("面板 5 的横轴是本轮下限到 σ 上限", (lo, hi) == want, f"{lo}, {hi}")
    check("面板 5 画出了拟合曲线", len(p5.lines) >= 1)
    check("面板 6 是 100 箱", len(bars(p6)) == 100, str(len(bars(p6))))
    check("面板 6 有 gamma 拟合曲线", len(p6.lines) >= 1)
    check("面板 9 是 100 箱", len(bars(p9)) == 100, str(len(bars(p9))))
    right = max(p.get_x() + p.get_width() for p in bars(p9))
    check("面板 9 不截断：最右一箱延伸到真实最大值",
          right >= 9.9e5 - 1, f"{right:.0f}")
    check("面板 9 不在末箱堆出假峰", bars(p9)[-1].get_height() <= 2,
          str(bars(p9)[-1].get_height()))

    # panel 3: one step area, not one patch per frame bin (rz50: ~67 000
    # bars took two minutes); counts as hist() gave, bar style kept for .fig
    panel3 = [a for a in fig.axes if a.get_title() == "spots vs time"][0]
    areas = [p for p in panel3.patches if hasattr(p, "matlab_hist")]
    values = areas[0].get_data()[0] if areas else np.zeros(0)
    check("面板 3 是一个阶梯面积，不是逐箱的柱子",
          len(areas) == 1 and len(panel3.patches) == 1, str(len(panel3.patches)))
    check("面板 3 的计数之和等于画入的事件数",
          float(np.sum(values)) == float(np.isfinite(ev[:, col["frame"]]).sum()),
          f"{np.sum(values)}")

    # -- each sgm pass draws with its own lower bound -------------------
    # The sgm0 QC pass keeps sigma < 100 nm; the global sigma_min is 100 for
    # both passes, so reading it inside nine_panel cut the sgm0 figure at
    # 100 nm. On pd-tio2/ar50 that hid 74% of the pass's events.
    low = ev.copy()
    low[:, col["sigma_x_nm"]] = 20 + rng.gamma(3.0, 22.0, n)
    low[:, col["sigma_y_nm"]] = low[:, col["sigma_x_nm"]]
    for sigma_lo in (0.0, 100.0):
        got = {}
        s3.store.figure_dir = lambda *a, **k: tmp
        s3.safi_figures.save_figure = (
            lambda fig, path, dpi=120, matlab_data=False:
            got.setdefault("fig", fig))
        try:
            s3.nine_panel(low, "passes", 6.0, f"_sgm{sigma_lo:g}",
                          sigma_lo=sigma_lo)
        finally:
            s3.store.figure_dir = original_dir
            s3.safi_figures.save_figure = original_save
        if sigma_lo == 0:
            # panels 2 and 8 dot like fig_show_v7_4: plot(x, y, '.',
            # 'MarkerSize', 0.0001) is MATLAB's 0.78 pt floor, plot(sigma_x,
            # intensity, '.') its default 2 pt; the .fig keeps MATLAB's size
            for title, diameter, size in (("2D scatter plot of spot positions", 0.78, 0.0001),
                                          ("intensity v.s.", 2.0, 6.0)):
                axes = [a for a in got["fig"].axes if a.get_title().startswith(title)]
                dots = [ln for a in axes for ln in a.lines if ln.get_marker() == "."]
                ok = (len(dots) == 1
                      and abs(dots[0].get_markersize() / 2 + dots[0].get_markeredgewidth()
                              - diameter) < 1e-9
                      and getattr(dots[0], "matlab_markersize", None) == size)
                check(f"「{title}」的点与 MATLAB 一样大（{diameter} pt）", ok,
                      str([(ln.get_markersize(), ln.get_markeredgewidth()) for ln in dots]))
        panel = [a for a in got["fig"].axes
                 if a.get_xlabel() == r"$\sigma_\mathrm{x}$ (nm)" and bars(a)][0]
        left = min(p.get_x() for p in bars(panel))
        check(f"sgm{sigma_lo:g} 轮横轴从本轮下限起",
              panel.get_xlim()[0] == sigma_lo, str(panel.get_xlim()))
        if sigma_lo == 0:
            check("sgm0 轮 100 nm 以下的柱子都在画面内",
                  left >= panel.get_xlim()[0], f"最左柱 {left:.1f}")

    # Fig.2-4 drawn for real: every title inside its window. Under a x10^n
    # multiplier the nine-panel grid lifts the title clear of it, and Fig.3
    # and Fig.4 did the same -- in a 560x420 window that put the title above
    # the picture (rz50 2026-10-17: both Fig.3s and sgm0's Fig.4 had none)
    import matplotlib.pyplot as plt
    import safi_figures
    from scipy.io import savemat
    sys.path.insert(0, os.path.join(CODE, "tests"))
    import test_analysis_roi_end_to_end as roi_test
    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as figs_tmp:
        folder = os.path.join(figs_tmp, "movie")
        os.makedirs(folder)
        roi_test.movie(folder)
        import safi_io
        h, w = safi_io.open_source(folder).shape[1:]
        n = 30000                     # Fig.4's first bin passes 2x10^4: a x10^4 axis
        table = np.zeros((n, 22))
        table[:, 0] = rng.uniform(1, w, n)
        table[:, 1] = rng.uniform(1, h, n)
        table[:, 2:4] = rng.uniform(0, 5e4, (n, 2))   # Fig.3's Y ticks reach 5x10^4
        table[:, 17] = rng.geometric(0.7, n) * s3.EXP_TIME
        mfolder = os.path.join(figs_tmp, "matlab")
        os.makedirs(mfolder)
        savemat(os.path.join(mfolder, "flt_new_sgm0_th4.mat"), {"flt_new": table})
        drawn = {}

        def capture(fig, path, **_kw):
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            for ax in fig.axes:
                if ax.get_title():
                    box = ax.title.get_window_extent(renderer)
                    drawn[os.path.basename(path).split("_")[0]] = (
                        ax.get_title(), box.y1, fig.bbox.height)
                for line in ax.lines:
                    if line.get_marker() == ".":
                        drawn["dots"] = (line.get_markersize(),
                                         line.get_markeredgewidth())

        saved, figure_dir = safi_figures.save_figure, s3.store.figure_dir
        safi_figures.save_figure = capture
        s3.store.figure_dir = lambda *_a, **_k: figs_tmp
        try:
            s3.matlab_reference_figures("movie", folder,
                                        os.path.join(folder, "mask.tif"),
                                        mfolder, 4.0, 0.0)
        finally:
            safi_figures.save_figure, s3.store.figure_dir = saved, figure_dir
            plt.close("all")
        for name in ("Fig.3", "Fig.4"):
            title, top, height = drawn.get(name, ("", np.inf, 0.0))
            check(f"{name} 的标题在画面内（y 轴带 x10^n 时）",
                  bool(title) and top <= height, f"{title!r}: 顶 {top:.1f} / 画面 {height:.1f}")
        # MATLAB's '.' is a third of its MarkerSize across; matplotlib's point
        # is half its ms plus the edge. Fig.2 draws fig2_marker_size -- 3 by
        # default, a 1 pt dot: MATLAB's own 6 (2 pt) merged rz50's clusters
        # into one sheet (D-036)
        ms, mew = drawn.get("dots", (np.nan, np.nan))
        size = float(s3.cfg.get("fig2_marker_size"))
        check("Fig.2 的点按 fig2_marker_size 的 MATLAB 物理大小画（默认 3，直径 1 pt）",
              size == 3.0 and abs(ms / 2 + mew - max(size / 3, 0.78)) < 1e-9,
              f"MarkerSize {size}, ms {ms}, mew {mew}")
        # the mask's white point is its own 99.9th percentile over
        # fig2_mask_brightness, not the 16-bit maximum: 11-04's mask showed
        # as 31 % grey (D-045)
        field = np.full((32, 32), 20000, np.uint16)
        field[8:10] = 15000                          # a dark rod
        field[20:] = 24000
        top = float(np.percentile(field, 99.9))
        shown, black, white = s3.mask_shown(field, 1.0, 1.0)
        check("Fig.2 的 16 位 mask 以它自己的 99.9 百分位为白点（不是 65535）",
              shown is field and black == 0.0 and abs(white - top) < 1e-9, f"{white} vs {top}")
        check("图 2 底图亮度 2 时白点减半", abs(s3.mask_shown(field, 2.0, 1.0)[2] - top / 2) < 1e-9)
        check("图 2 底图亮度、对比度默认 1",
              float(s3.cfg.get("fig2_mask_brightness")) == 1.0
              and float(s3.cfg.get("fig2_mask_contrast")) == 1.0)
        colour = np.zeros((16, 16, 3), np.uint8)
        colour[..., 0] = 255
        colour[4:, :, 1] = 100
        shown, black, white = s3.mask_shown(colour, 1.0, 1.0)
        check("已用满 255 的 8 位彩色 mask 看起来不变",
              (black, white) == (0.0, 1.0) and np.allclose(shown, colour / 255.0))
        blank = np.ones((16, 16))
        shown, black, white = s3.mask_shown(blank, 0.5, 3.0)
        check("不用 mask 时的空白底不受亮度、对比度影响，仍是白的",
              shown is blank and (black, white) == (0.0, 1.0))
        fig = s3.fig2_overlay(field, [5.0], [5.0], marker_size=3.0)
        check("Fig.2 按这个白点显示 mask（.fig 重建读同一范围）",
              np.allclose(fig.axes[0].images[0].get_clim(), (0.0, top)),
              str(fig.axes[0].images[0].get_clim()))
        plt.close(fig)
        fig = s3.fig2_overlay(field, [5.0], [5.0], marker_size=3.0, contrast=2.0)
        check("对比度进 Fig.2 的显示范围（D-046）",
              np.allclose(fig.axes[0].images[0].get_clim(),
                          s3.safi_mask_tone.display_range(field, 1.0, 2.0)))
        plt.close(fig)

    print(f"\n九宫格分箱: {count} 项全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
