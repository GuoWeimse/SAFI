"""Pixel size from a calibration grating, after iQ_pixcal.m.

    python pixcal.py x_cal.tif y_cal.tif --lp-per-mm 40
    python pixcal.py grid.tif --axis x --line-um 12.5
    python pixcal.py --selftest

Standalone on purpose: it runs once per optical configuration, not per dataset,
and its answer belongs in the panel's "基准像元" field rather than in the
pipeline. Nothing here is wired into the GUI.

Why it matters: the pixel size linearly scales every result in nm -- the sigma
window, the localisation-error window, the burst-linking Delta, the particle
radius, every distance in a rendered image. The value currently in use (266.7
divided by a 1.5x magnification) is inherited from the group's scripts and has
never been measured. If it is 10% off, every one of those windows is 10% off
and nothing in the analysis will show it, because each step is self-consistent.

Method, following the original: take a few line profiles across the grating,
average them, find where the averaged profile crosses its own mean, and fit a
straight line through (crossing position, index x line spacing). The slope is
um per pixel. Using dozens of crossings in a regression beats measuring one
line width, which is at the mercy of where you put the threshold.

Three things the original does not do, added because each is a silent error:

* the tilt of the grating relative to the scan direction is measured and
  corrected -- a rotated slide stretches the apparent period by 1/cos(theta)
  and biases the pixel size low with no visible symptom;
* the fit residual and a standard error are reported, so "how well does a
  straight line actually describe this" is answerable;
* an independent FFT estimate is printed alongside. If the two disagree the
  crossing detection has gone wrong, most likely on a noisy or clipped image.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safi_console                                          # noqa: E402

# every length this module prints carries µ, which a GBK console cannot encode
safi_console.setup()


def line_profiles(image, axis="x", n=3, smooth=1.0):
    """``n`` intensity profiles across the grating, and where they were taken.

    ``axis='x'`` measures the pixel size along x, so the profiles run along
    rows and the grating lines should be roughly vertical.
    """
    im = np.asarray(image, float)
    if smooth:
        im = ndimage.gaussian_filter(im, smooth)
    if axis == "y":
        im = im.T
    nr = im.shape[0]
    at = [int(round((i + 1) * nr / (n + 1))) for i in range(n)]
    return np.array([im[r] for r in at]), np.array(at)


def crossings(profile, level=None, direction="both"):
    """Sub-pixel positions where ``profile`` crosses ``level``.

    Returns (positions, rising) where ``rising`` is True for upward crossings.
    Linear interpolation between the bracketing samples gives the sub-pixel
    position; a whole-pixel answer would quantise the spacing by up to one part
    in the period, and there are not many periods to spare.

    Successive crossings *of the same direction* are one full period apart --
    two line widths, not one. The original treats every crossing as one line
    width, which is right only if the grating is exactly 50% duty cycle; when it
    is not, up-to-down and down-to-up spacings differ and the assignment is
    wrong for alternate points. Keeping the two directions as separate series
    (see ``calibrate``) uses every crossing without assuming symmetry.
    """
    p = np.asarray(profile, float)
    lv = float(p.mean()) if level is None else float(level)
    d = p - lv
    up = np.flatnonzero((d[:-1] < 0) & (d[1:] >= 0))
    dn = np.flatnonzero((d[:-1] >= 0) & (d[1:] < 0))
    picks = {"both": (up, dn), "up": (up, np.empty(0, int)),
             "down": (np.empty(0, int), dn)}[direction]
    pos, rise = [], []
    for idx, is_up in zip(picks, (True, False)):
        idx = np.asarray(idx, int)
        if len(idx) == 0:
            continue
        frac = -d[idx] / (d[idx + 1] - d[idx])
        pos.append(idx + frac)
        rise.append(np.full(len(idx), is_up))
    if not pos:
        return np.empty(0), np.empty(0, bool)
    pos = np.concatenate(pos)
    rise = np.concatenate(rise)
    o = np.argsort(pos)
    return pos[o], rise[o]


def tilt_deg(image, axis="x", smooth=2.0):
    """Angle between the grating normal and the scan direction, in degrees.

    A rotated slide stretches the apparent period by 1/cos(theta) and biases the
    pixel size low, with nothing in the numbers to show it; the original has no
    check for this at all.

    Measured from the structure tensor -- the dominant gradient direction over
    the whole image. An earlier version followed one fringe between profiles at
    different heights, which broke exactly when it mattered: at 8 degrees the
    fringe drifts further than half a period between the outer profiles, the
    tracking guard fires, and the correction is silently skipped.
    """
    im = ndimage.gaussian_filter(np.asarray(image, float), smooth)
    if axis == "y":
        im = im.T
    gy, gx = np.gradient(im)
    # trim the border, where the gradient of a filtered image is unreliable
    b = max(4, int(3 * smooth))
    gx, gy = gx[b:-b, b:-b], gy[b:-b, b:-b]
    jxx = float((gx * gx).mean())
    jyy = float((gy * gy).mean())
    jxy = float((gx * gy).mean())
    if jxx + jyy <= 0:
        return 0.0, False
    ang = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    # coherence: 1 for a perfect grating, ~0 for an image with no orientation
    coh = np.hypot(jxx - jyy, 2 * jxy) / (jxx + jyy)
    if coh < 0.5:
        return 0.0, False
    return float(np.degrees(ang)), True


def fft_period(profile):
    """Dominant period in pixels, as an independent check on the crossings."""
    p = np.asarray(profile, float)
    p = p - p.mean()
    if len(p) < 8:
        return np.nan
    w = p * np.hanning(len(p))
    mag = np.abs(np.fft.rfft(w))
    mag[0] = 0
    k = int(np.argmax(mag))
    if k == 0:
        return np.nan
    # parabolic refinement of the peak bin
    if 0 < k < len(mag) - 1:
        a, b, c = mag[k - 1], mag[k], mag[k + 1]
        den = a - 2 * b + c
        k = k + (0.5 * (a - c) / den if abs(den) > 1e-12 else 0.0)
    return len(p) / k


def calibrate(image, line_um, axis="x", n_profiles=3, correct_tilt=True):
    """nm per pixel along ``axis``. ``line_um`` is the spacing of one line.

    For a grating quoted as N line pairs per mm, one line pair is a bright plus
    a dark line, so the *line* spacing is half the pair spacing:
    ``line_um = 500 / N``. The original's example, 40 lp/mm -> 12.5 um, follows
    this convention; getting it wrong scales the answer by exactly 2.
    """
    profs, _ = line_profiles(image, axis, n_profiles)
    mean_prof = profs.mean(axis=0)
    xc, rise = crossings(mean_prof)
    res = {"axis": axis, "n_crossings": int(len(xc)), "ok": False}
    if len(xc) < 4:
        res["reason"] = (f"只找到 {len(xc)} 个过零点，至少要 4 个。"
                         f"检查图像是否真的是光栅、对比度是否够，"
                         f"或换一块更密的标定片")
        return res

    step = np.diff(xc)
    if step.min() < 2.0:
        res["reason"] = (f"相邻过零点最近只有 {step.min():.1f} 像素，"
                         f"已接近采样极限，这块标定片对这个放大倍数太密")
        return res

    # Two series, one per crossing direction. Within a series the spacing is a
    # full period = 2 line widths. A shared slope with separate intercepts uses
    # every crossing without assuming the grating is 50% duty cycle.
    period_um = 2.0 * float(line_um)
    n_up, n_dn = int(rise.sum()), int((~rise).sum())
    if n_up < 2 or n_dn < 2:
        rise = np.ones(len(xc), bool)          # fall back to a single series
        period_um = float(line_um)
    dist_um = np.empty(len(xc))
    dist_um[rise] = np.arange(n_up if rise.all() else rise.sum()) * period_um
    if not rise.all():
        dist_um[~rise] = np.arange((~rise).sum()) * period_um
    A = np.column_stack([xc, rise.astype(float), (~rise).astype(float)])
    coef, *_ = np.linalg.lstsq(A, dist_um, rcond=None)
    slope = coef[0]
    fit = A @ coef
    resid = dist_um - fit
    dof = max(len(xc) - A.shape[1], 1)
    s = np.sqrt((resid ** 2).sum() / dof)
    cov = np.linalg.pinv(A.T @ A) * s ** 2
    slope_err = float(np.sqrt(max(cov[0, 0], 0.0)))
    ss_tot = float(((dist_um - dist_um.mean()) ** 2).sum())

    th, th_ok = tilt_deg(image, axis) if correct_tilt else (0.0, False)
    cos = np.cos(np.radians(th)) if th_ok else 1.0
    px_nm = slope * 1000.0 / cos
    per = fft_period(mean_prof)          # in pixels, one full bright+dark cycle
    fft_px_nm = (2.0 * float(line_um) * 1000.0 / per / cos
                 if np.isfinite(per) and per > 0 else np.nan)

    res.update(
        ok=True, px_nm=float(px_nm),
        px_nm_err=float(abs(slope_err) * 1000.0 / cos),
        px_nm_uncorrected=float(slope * 1000.0),
        tilt_deg=float(th) if th_ok else np.nan, tilt_measured=bool(th_ok),
        r2=float(1 - (resid ** 2).sum() / ss_tot) if ss_tot > 0 else np.nan,
        residual_um=float(np.abs(resid).max()),
        mean_step_px=float(step.mean()), step_sd_px=float(step.std(ddof=1)),
        fft_px_nm=float(fft_px_nm), line_um=float(line_um),
        crossings=xc, profile=mean_prof)
    return res


def report(res, log=print):
    a = res["axis"]
    if not res["ok"]:
        log(f"  {a} 轴：{res['reason']}")
        return
    log(f"  {a} 轴：{res['px_nm']:.2f} ± {res['px_nm_err']:.2f} nm/pixel"
        f"   （{res['n_crossings']} 个过零点，r2 = {res['r2']:.6f}）")
    log(f"     过零间距 {res['mean_step_px']:.2f} ± {res['step_sd_px']:.2f} px")
    if res["tilt_measured"]:
        d = res["px_nm"] - res["px_nm_uncorrected"]
        log(f"     光栅倾斜 {res['tilt_deg']:+.2f}°，校正量 {d:+.2f} nm"
            + ("（可忽略）" if abs(d) < 0.5 else "（不可忽略）"))
    else:
        log("     ⚠ 未能测出倾斜角，结果未做倾斜校正——若切片放歪了会系统性偏低")
    if np.isfinite(res["fft_px_nm"]):
        gap = abs(res["fft_px_nm"] - res["px_nm"]) / res["px_nm"]
        log(f"     FFT 独立估计 {res['fft_px_nm']:.2f} nm/pixel"
            f"（相差 {100*gap:.1f}%）"
            + ("" if gap < 0.03 else "  ⚠ 两法不一致，检查图像质量"))
    if res["r2"] < 0.9999:
        log(f"     ⚠ 线性拟合 r2 = {res['r2']:.5f}，最大残差 "
            f"{res['residual_um']:.3f} µm —— 光栅可能不均匀或有畸变")


def plot(path, results, image=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import safi_figures

    live = [r for r in results if r["ok"]]
    if not live:
        return None
    fig, ax = plt.subplots(2, len(live), figsize=(6.4 * len(live), 8.0),
                           squeeze=False)
    for j, r in enumerate(live):
        p = r["profile"]
        ax[0][j].plot(p, lw=.8)
        ax[0][j].axhline(p.mean(), color="k", lw=.7, ls=":")
        ax[0][j].plot(r["crossings"], np.full(len(r["crossings"]), p.mean()),
                      "r|", ms=12)
        ax[0][j].set_xlabel(f"{r['axis']} (px)")
        ax[0][j].set_ylabel("intensity")
        ax[0][j].set_title(f"averaged line profile, {r['n_crossings']} crossings")

        d = np.arange(r["n_crossings"]) * r["line_um"]
        ax[1][j].plot(r["crossings"], d, "o", ms=4)
        xx = np.linspace(r["crossings"][0], r["crossings"][-1], 50)
        ax[1][j].plot(xx, np.polyval(np.polyfit(r["crossings"], d, 1), xx), "r-")
        ax[1][j].set_xlabel(f"{r['axis']} (px)")
        ax[1][j].set_ylabel("distance (µm)")
        ax[1][j].set_title(f"{r['px_nm']:.2f} ± {r['px_nm_err']:.2f} nm/px"
                           f"   r² = {r['r2']:.6f}")
        ax[1][j].grid(alpha=.3)
    fig.tight_layout()
    safi_figures.save_figure(fig, path, dpi=120)
    plt.close(fig)
    return path


def _read(path):
    if path.lower().endswith(".npy"):
        return np.load(path)
    try:
        import tifffile
        return tifffile.imread(path)
    except ImportError:
        pass
    from PIL import Image
    return np.array(Image.open(path))


def synth(px_nm=160.0, line_um=12.5, shape=(512, 512), tilt=0.0, noise=0.02,
          seed=0):
    """A synthetic grating with a known pixel size, for the self-test."""
    rng = np.random.default_rng(seed)
    rr, cc = np.mgrid[0:shape[0], 0:shape[1]].astype(float)
    th = np.radians(tilt)
    u = cc * np.cos(th) + rr * np.sin(th)          # 沿光栅法线的坐标
    period_px = 2.0 * line_um * 1000.0 / px_nm     # 一个明暗周期
    img = 0.5 + 0.4 * np.sin(2 * np.pi * u / period_px)
    return img + rng.normal(0, noise, shape)


def selftest():
    # line_um 5 µm at 160 nm/px gives ~8 periods across 512 px, which is what a
    # usable calibration image looks like; 12.5 µm gives only 3.3 and is on the
    # edge of what the method can do -- included deliberately
    out = []
    for tag, kw in (("常规光栅 5µm", {"line_um": 5.0}),
                    ("低对比+噪声", {"line_um": 5.0, "noise": 0.15}),
                    ("倾斜 8°", {"line_um": 5.0, "tilt": 8.0}),
                    ("倾斜 15°", {"line_um": 5.0, "tilt": 15.0}),
                    ("像元 266.7", {"line_um": 5.0, "px_nm": 266.7}),
                    ("很密 2µm", {"line_um": 2.0}),
                    ("周期少 12.5µm", {"line_um": 12.5})):
        truth = kw.get("px_nm", 160.0)
        r = calibrate(synth(**kw), kw.get("line_um", 12.5), "x")
        out.append((tag, truth, r))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="用标定片测像元尺寸")
    ap.add_argument("images", nargs="*", help="标定片图；给两张则分别当作 x/y")
    ap.add_argument("--lp-per-mm", type=float,
                    help="每毫米线对数，如 40。线间距 = 500/N µm")
    ap.add_argument("--line-um", type=float,
                    help="直接给线间距（半周期），µm。与 --lp-per-mm 二选一")
    ap.add_argument("--axis", choices=["x", "y", "both"], default="both")
    ap.add_argument("--no-tilt", action="store_true", help="不做倾斜校正")
    ap.add_argument("--out", default=".", help="出图目录")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)

    if a.selftest:
        bad = 0
        for tag, truth, r in selftest():
            if not r["ok"]:
                print(f"  FAIL {tag}: {r['reason']}")
                bad += 1
                continue
            err = abs(r["px_nm"] - truth) / truth
            ok = err < 0.01
            bad += not ok
            extra = ""
            if r["tilt_measured"] and abs(r["tilt_deg"]) > 1:
                raw = abs(r["px_nm_uncorrected"] - truth) / truth
                extra = f"  未校正倾斜会偏 {100*raw:.1f}%"
            print(f"  {tag:<16s} 真值 {truth:6.1f} → {r['px_nm']:7.2f} nm/px "
                  f"({100*err:4.2f}%)  {'ok' if ok else 'FAIL'}{extra}")
        return 1 if bad else 0

    if not a.images:
        ap.error("需要至少一张标定片图，或用 --selftest")
    if a.lp_per_mm:
        line_um = 500.0 / a.lp_per_mm
    elif a.line_um:
        line_um = a.line_um
    else:
        ap.error("需要 --lp-per-mm 或 --line-um")
    print(f"线间距 {line_um:g} µm（半周期）")

    results = []
    if len(a.images) >= 2:
        pairs = [(a.images[0], "x"), (a.images[1], "y")]
    else:
        axes = ["x", "y"] if a.axis == "both" else [a.axis]
        pairs = [(a.images[0], ax) for ax in axes]
    for path, ax in pairs:
        img = _read(path)
        r = calibrate(img, line_um, ax, correct_tilt=not a.no_tilt)
        r["source"] = os.path.basename(path)
        print(f"\n{os.path.basename(path)}")
        report(r)
        results.append(r)

    live = [r for r in results if r["ok"]]
    if len(live) == 2:
        gap = abs(live[0]["px_nm"] - live[1]["px_nm"]) / live[0]["px_nm"]
        print(f"\nx / y 相差 {100*gap:.2f}%"
              + ("" if gap < 0.02 else "  ⚠ 超过 2%，像元可能非方形或光路有像散"))
    if live:
        os.makedirs(a.out, exist_ok=True)
        p = plot(os.path.join(a.out, "pixcal.png"), results)
        print(f"\n写出 {p}")
        print(f"\n把结果填进面板「数据」页「采集标定」卡的「基准像元」，并把放大倍数设为 1；"
              f"\n或保持倍数不变、让基准像元 = 实测值 × 倍数。")
    return 0 if live else 1


if __name__ == "__main__":
    sys.exit(main())
