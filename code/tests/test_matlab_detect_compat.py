"""detect_compat: reproduce iQ_pkfnd_th_seg.m's candidate selection exactly.

Measured against a real MATLAB s1 run on 99 frames of pd-tio2/pbs2 with s1's
own defaults (th_all=[7,8], mask_sz=13, seg_sz=[10,50], IM_info=106.4):

    detect_compat   th=7                th=8
    matlab          895/895 candidates  234/234     (zero missed, zero extra)
    fixed           868/895             227/234

and end to end against s1's XYZ_all_combo, 98 of 99 frames have identical
event counts (count correlation 0.9995) with 894 of 895 candidates matched on
their integer peak pixel.

That comparison needs MATLAB and the raw movie, so it cannot live here. What
these checks do instead is pin the three specific behaviours the measurement
attributed the difference to, each on a frame built to isolate it.
"""
from __future__ import annotations

import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_config as cfg  # noqa: E402
import safi_detect as sd  # noqa: E402
import safi_fit as sf  # noqa: E402


def check(label, condition, detail=""):
    if not condition:
        raise AssertionError(f"{label}" + (f": {detail}" if detail else ""))
    print("  ok  " + label)


def main():
    # ---- shipped defaults ----------------------------------------------
    check("detect_compat 出厂默认是 matlab",
          cfg.DEFAULTS["detect_compat"] == "matlab",
          cfg.DEFAULTS["detect_compat"])
    check("fit_kernel 出厂默认是 symmetric",
          cfg.DEFAULTS["fit_kernel"] == "symmetric",
          cfg.DEFAULTS["fit_kernel"])

    # ---- 1. the segment lookup is one block off in MATLAB ---------------
    # A frame whose blocks have very different levels, so the block a pixel is
    # judged against decides whether it passes. row_sz = 10, so MATLAB judges
    # 0-based row 9 against block 1 while computing block 0 from rows 0..9.
    nr, nc, row_sz, col_sz = 40, 50, 10, 50
    frame = np.zeros((nr, nc))
    frame[10:20] = 1000.0            # block 1 is bright, block 0 is flat zero
    th_m, mu_m, _sd_m = sd.segment_threshold(frame, 0.0, (row_sz, col_sz),
                                             compat="matlab")
    th_f, mu_f, _sd_f = sd.segment_threshold(frame, 0.0, (row_sz, col_sz),
                                             compat="fixed")
    check("fixed: 0-based 第 9 行用它自己所在块（块 0）的均值",
          abs(mu_f[9, 0] - mu_f[0, 0]) < 1e-9,
          f"{mu_f[9, 0]} vs {mu_f[0, 0]}")
    check("matlab: 0-based 第 9 行被判到下一块（块 1）",
          abs(mu_m[9, 0] - mu_f[10, 0]) < 1e-9,
          f"{mu_m[9, 0]} vs block1 {mu_f[10, 0]}")
    check("matlab: 两种模式在块内部一致",
          abs(mu_m[4, 0] - mu_f[4, 0]) < 1e-9)
    check("阈值图随均值图一起偏移",
          abs(th_m[9, 0] - th_f[10, 0]) < 1e-9)

    # ---- 2. the last blocks' extents ------------------------------------
    # nr = 45 with row_sz = 10 leaves 5 rows over. subview_mean_std extends
    # the last ROW block to the edge only for non-last columns, and never
    # extends the last COLUMN block.
    nr2, nc2 = 45, 105       # 4 row blocks + 5 spare, 2 col blocks + 5 spare
    f2 = np.zeros((nr2, nc2))
    f2[40:] = 500.0          # only the spare rows are bright
    _th, mu2, _s = sd.segment_threshold(f2, 0.0, (10, 50), compat="matlab")
    _th, mu2f, _s = sd.segment_threshold(f2, 0.0, (10, 50), compat="fixed")
    check("matlab: 最后一行块在非最后列上延伸到边缘（看到了亮行）",
          mu2[35, 0] > 0.0, str(mu2[35, 0]))
    check("matlab: 最后一列块不延伸（看不到亮行）",
          mu2[35, 100] == 0.0, str(mu2[35, 100]))
    check("fixed: 两个方向都延伸", mu2f[35, 0] > 0.0 and mu2f[35, 100] > 0.0,
          f"{mu2f[35, 0]}, {mu2f[35, 100]}")

    # ---- 3. the edge band -----------------------------------------------
    # sz = 13 -> ceil(13/2) = 7, so MATLAB keeps 1-based 8..nc-8, i.e.
    # 0-based 7..nc-9. A window still fits at 0-based nc-8, and "fixed"
    # keeps it.
    sz = 13
    n = 40
    for pos in (7, n - 8, n - 9):
        f3 = np.zeros((n, n))
        f3[pos, pos] = 100.0
        got_m = {tuple(p) for p in sd.candidate_peaks(f3, 1.0, sz,
                                                      compat="matlab")}
        got_f = {tuple(p) for p in sd.candidate_peaks(f3, 1.0, sz,
                                                      compat="fixed")}
        if pos == n - 8:
            check(f"matlab 丢掉最外一圈的 0-based {pos}", not got_m, str(got_m))
            check(f"fixed 保留 0-based {pos}", (pos, pos) in got_f, str(got_f))
        else:
            check(f"两种模式都保留 0-based {pos}",
                  (pos, pos) in got_m and (pos, pos) in got_f,
                  f"{got_m} / {got_f}")

    # ---- 4. plateau ties -------------------------------------------------
    f4 = np.zeros((40, 40))
    f4[20, 20] = f4[20, 21] = 100.0        # two equal adjacent pixels
    got_m = {tuple(p) for p in sd.candidate_peaks(f4, 1.0, sz,
                                                  compat="matlab")}
    got_f = {tuple(p) for p in sd.candidate_peaks(f4, 1.0, sz,
                                                  compat="fixed")}
    check("matlab: 并列的两个像素都被否决（严格大于）", not got_m, str(got_m))
    check("fixed: 并列的像素通过（>=）", len(got_f) == 2, str(got_f))
    # a lone maximum must still pass in both
    f5 = np.zeros((40, 40))
    f5[20, 20] = 100.0
    check("单峰在两种模式下都通过",
          {tuple(p) for p in sd.candidate_peaks(f5, 1.0, sz, compat="matlab")}
          == {(20, 20)}
          == {tuple(p) for p in sd.candidate_peaks(f5, 1.0, sz,
                                                   compat="fixed")})

    # ---- 5. the many-candidate fallback path must agree ------------------
    # candidate_peaks switches to a maximum_filter when the candidate count is
    # high; both branches have to give the same answer.
    rng = np.random.default_rng(11)
    f6 = rng.normal(0, 1, (64, 64))
    yy, xx = np.mgrid[0:64, 0:64]
    for (r, c) in ((20, 20), (20, 44), (44, 20), (44, 44), (32, 32)):
        f6 = f6 + 40.0 * np.exp(-((yy - r) ** 2 + (xx - c) ** 2) / 2.0)
    for compat in ("matlab", "fixed"):
        few = sd.candidate_peaks(f6, 20.0, sz, compat=compat)
        many = sd.candidate_peaks(f6, -1e9, sz, compat=compat)
        check(f"{compat}: 少候选路径找到峰", len(few) >= 5, str(len(few)))
        few_set = {tuple(p) for p in few}
        many_set = {tuple(p) for p in many}
        check(f"{compat}: 高候选数的回退路径包含同样的峰",
              few_set <= many_set,
              str(sorted(few_set - many_set))[:120])

    # ---- 6. detect_frame honours the switch and the config ---------------
    frame7 = np.zeros((64, 64))
    frame7[20, 20] = frame7[20, 21] = 3000.0
    for compat, want in (("matlab", 0), ("fixed", 2)):
        rows, n_raw, _stats = sd.detect_frame(
            frame7, 3.0, sz, 106.4, seg_sz=None, compat=compat)
        check(f"detect_frame(compat={compat}) 候选数 {want}",
              n_raw == want, str(n_raw))
    rows, n_default, _s = sd.detect_frame(frame7, 3.0, sz, 106.4, seg_sz=None)
    check("detect_frame 不传 compat 时用配置里的 matlab", n_default == 0,
          str(n_default))

    # ---- 7. the MATLAB matched-filter kernel -----------------------------
    # _matlab_reflectconv against a literal, slow transcription
    def reference(a1d, f):
        m = len(a1d)
        padded = np.concatenate([a1d[::-1], a1d, a1d[::-1]])
        kern = np.concatenate([f[:m // 2], np.zeros(2 * m), f[m // 2:]])
        out = np.fft.ifft(np.fft.fft(padded) * np.fft.fft(kern)).real
        return out[m:2 * m]

    rng = np.random.default_rng(5)
    a = rng.normal(0, 1, (3, 13, 13))
    axis_fft = np.concatenate([np.arange(0, 7, dtype=float),
                               np.arange(-6, 0, dtype=float)])
    filt = np.exp(-(axis_fft ** 2) / (2.0 * 1.3))
    got = sf._matlab_reflectconv(a, filt, axis=1)
    want = np.stack([np.stack([reference(a[i, :, j], filt)
                               for j in range(13)], axis=1)
                     for i in range(3)])
    check("_matlab_reflectconv 与逐列的字面转写一致",
          np.allclose(got, want, rtol=0, atol=1e-10),
          f"max |diff| = {np.abs(got - want).max()}")

    # The kernel ARRAY is asymmetric: reflectconv assembles it as
    # [f(1:6); zeros(26); f(7:13)], so over DFT offsets it reads
    #   -7 -6 -5 -4 -3 -2 -1  0 +1 +2 +3 +4 +5
    #   g6 g6 g5 g4 g3 g2 g1 g0 g1 g2 g3 g4 g5
    # -- g6 twice on the low side and no tap at +6 at all.
    m = 13
    kern = np.concatenate([filt[:m // 2], np.zeros(2 * m), filt[m // 2:]])
    g = np.exp(-(np.arange(7.0) ** 2) / (2.0 * 1.3))
    check("核在偏移 -7 处有一个 g(6) 抽头", abs(kern[32] - g[6]) < 1e-15,
          f"{kern[32]} vs {g[6]}")
    check("核在偏移 +6 处是 0（抽头被挪走了）", kern[6] == 0.0, str(kern[6]))
    check("核数组本身不对称", abs(kern[32] - kern[6]) > 0,
          f"{kern[32]} vs {kern[6]}")

    # But the 3x reflection puts mirror copies either side, and for a centred
    # spike their contributions restore the symmetry: out[-6] and out[+6] both
    # come out as g6. That is why switching the kernel changes nothing
    # measurable -- on 99 real frames both settings gave the same 894 events
    # and the same fit statistics to the digit.
    spike = np.zeros((1, 13, 13))
    spike[0, 6, 6] = 1.0
    resp = sf._matlab_reflectconv(spike, filt, axis=1)[0, :, 6]
    check("反射填充把中心脉冲的响应补回对称",
          abs(resp[0] - resp[-1]) < 1e-15,
          f"{resp[0]} vs {resp[-1]}")
    check("两端的值正是 g(6)", abs(resp[0] - g[6]) < 1e-15,
          f"{resp[0]} vs {g[6]}")

    # ---- 8. the kernel switch changes nothing by default ------------------
    wins = np.empty((12, 13, 13))
    gy, gx = np.mgrid[-6:7, -6:7]
    for i in range(12):
        x0, y0 = rng.uniform(-1.2, 1.2, 2)
        wins[i] = 30.0 + 500.0 * np.exp(
            -0.5 * (((gx - x0) / 1.5) ** 2 + ((gy - y0) / 1.5) ** 2))
    ctr = np.tile([6, 6], (12, 1))
    p_def, _c, _o = sf.fit_batch_matlab(wins, ctr, 13)
    p_sym, _c, _o = sf.fit_batch_matlab(wins, ctr, 13, kernel="symmetric")
    p_ml, _c, _o = sf.fit_batch_matlab(wins, ctr, 13, kernel="matlab")
    check("不传 kernel 等于 symmetric", np.array_equal(p_def, p_sym))
    check("两种核在干净窗口上给出同一个极小",
          np.allclose(p_sym, p_ml, rtol=0, atol=1e-6),
          f"max |diff| = {np.abs(p_sym - p_ml).max()}")

    # ---- 4. the band-pass Gaussian is fspecial('gaussian', 11, sigma) ----
    # D-054. iQ_pkfnd_th(_seg).m: h = fspecial('gaussian', 11, 100/Pixel_x);
    # imfilter(im, h, 'replicate'). fspecial.m: meshgrid -5..5, exp(-(x^2 +
    # y^2)/(2 sigma^2)), entries below eps*max set to 0, then normalised.
    from scipy import ndimage

    def fspecial_gaussian(size, sigma):
        half = (size - 1) // 2
        x, y = np.meshgrid(np.arange(-half, half + 1), np.arange(-half, half + 1))
        h = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
        h[h < np.finfo(float).eps * h.max()] = 0
        return h / h.sum()

    rng = np.random.default_rng(54)
    frame = rng.normal(500.0, 40.0, (64, 64))
    frame[30:33, 20:23] += 3000.0
    for px in (160.0, 106.7, 106.4, 50.0):
        sigma = 100.0 / px
        smooth = ndimage.correlate(frame, fspecial_gaussian(11, sigma),
                                   mode="nearest")
        local = ndimage.uniform_filter(smooth, size=15, mode="nearest")
        det_ac, fit_ac = sd.bandpass(frame, pixel_nm=px, mode="a-c")
        det_bc, _fit = sd.bandpass(frame, pixel_nm=px, mode="b-c")
        worst = max(np.abs(det_ac - (smooth - local)).max(),
                    np.abs(det_bc - (frame - local)).max(),
                    np.abs(fit_ac - (frame - local)).max())
        check(f"带通高斯核 = MATLAB fspecial 11×11（{px:g} nm，σ={sigma:.3f} px）",
              worst < 1e-9, f"max |diff| = {worst:.3e} counts")
    # 1.5x movies keep their numbers: there the old 5-sigma cut was 11x11 too
    for px in (106.7, 106.4):
        old = ndimage.gaussian_filter(frame, sigma=100.0 / px, truncate=5.0,
                                      mode="nearest")
        old_c = ndimage.uniform_filter(old, size=15, mode="nearest")
        check(f"{px:g} nm 的带通与 D-054 之前逐位相同",
              np.array_equal(sd.bandpass(frame, pixel_nm=px, mode="b-c")[0],
                             frame - old_c)
              and np.array_equal(sd.bandpass(frame, pixel_nm=px, mode="a-c")[0],
                                 old - old_c))

    print("\nMATLAB 检测兼容开关: 全部通过")


if __name__ == "__main__":
    main()
