"""Super-resolution rendering, after iQ_ReconImage.m.

A histogram of localisations is limited by its bin size. Rendering each
localisation as a Gaussian instead is limited by the localisation precision,
which on this data is about 37 nm -- against a 178 nm camera pixel. Binning at
the pixel scale throws that away at the very last step.

    RI = reconstruct(x_nm, y_nm, err_nm, px_nm=20)

The default ``mode="matlab"`` reproduces ``iQ_ReconImage``: each localisation
is rounded onto a fine grid and convolved with the same finite sigma=1 render-
pixel kernel. ``mode="precision"`` remains available when the purpose is to
show the uncertainty of each fitted point rather than MATLAB visual parity.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safi_console                                          # noqa: E402
from safi_lazy import lazy                                   # noqa: E402

ndimage = lazy("scipy.ndimage")       # imported on first use (D-071)

# run directly by run_tests.py, and its labels carry µ
safi_console.setup()

# a rendered image is float32; refuse to allocate more than this
MAX_PIXELS = 60_000_000


def grid_count(span, step):
    """Fixed-grid cells covering ``span``, with only ULP-scale integer snaps."""
    span, step = float(span), float(step)
    if not np.isfinite([span, step]).all() or span <= 0 or step <= 0:
        raise ValueError("网格范围和像元尺寸必须是有限正值")
    ratio = span / step
    nearest = int(round(ratio))
    tolerance = 8 * np.spacing(max(1.0, abs(ratio)))
    return max(1, nearest if abs(ratio - nearest) <= tolerance else int(np.ceil(ratio)))


def grid_spec(x_nm, y_nm, px_nm, pad_nm=None, extent=None):
    """(rows, cols, x0, y0) for the render grid.

    ``extent`` fixes the field explicitly as (x0, y0, x1, y1) so two datasets
    can be rendered onto the same canvas and compared pixel for pixel.
    """
    if extent is not None:
        x0, y0, x1, y1 = extent
    else:
        pad = 3 * px_nm if pad_nm is None else pad_nm
        x0, x1 = float(np.min(x_nm)) - pad, float(np.max(x_nm)) + pad
        y0, y1 = float(np.min(y_nm)) - pad, float(np.max(y_nm)) + pad
    nc = grid_count(x1 - x0, px_nm)
    nr = grid_count(y1 - y0, px_nm)
    return nr, nc, x0, y0


def reconstruct(x_nm, y_nm, err_nm=None, px_nm=20.0, mode="precision",
                fixed_sigma_nm=30.0, n_groups=8, extent=None, weights=None):
    """Render localisations as Gaussians on a fine grid.

    ``px_nm`` is the size of a rendered pixel. As a rule of thumb keep it below
    half the localisation precision, otherwise the render pixel, not the data,
    sets the resolution.

    ``mode="matlab"`` reproduces ``iQ_ReconImage``: round onto the fine grid,
    then convolve with a finite 11x11, sigma=1-pixel Gaussian.  It deliberately
    ignores per-event localisation errors. ``mode="precision"`` draws each
    point at its own err_nm; points are grouped
    into ``n_groups`` quantile bins so the whole image needs a handful of
    convolutions rather than one per localisation.

    Returns (image, info). The image sums to the number of localisations, minus
    whatever the Gaussian tails carry off the edge.
    """
    x = np.asarray(x_nm, float)
    y = np.asarray(y_nm, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if err_nm is not None and mode == "precision":
        err = np.asarray(err_nm, float)
        ok &= np.isfinite(err) & (err > 0)
    x, y = x[ok], y[ok]
    w = (np.ones(len(x)) if weights is None
         else np.asarray(weights, float)[ok])
    if len(x) == 0 and extent is None:
        return np.zeros((1, 1), np.float32), {"n": 0, "px_nm": px_nm}
    nr, nc, x0, y0 = grid_spec(x, y, px_nm, extent=extent)
    if nr * nc > MAX_PIXELS:
        raise MemoryError(
            f"渲染网格 {nr}×{nc} = {nr*nc/1e6:.0f}M 像素，超过 "
                f"{MAX_PIXELS/1e6:.0f}M 上限。把「事件筛选」页的「渲染像元」调大 —— "
                f"当前 {px_nm:g} nm，改成 {px_nm*np.sqrt(nr*nc/MAX_PIXELS):.0f} nm 即可")
    if len(x) == 0:
        return np.zeros((nr, nc), np.float32), {
            "n": 0, "px_nm": float(px_nm), "shape": (nr, nc),
            "x0": x0, "y0": y0, "mode": mode, "groups": [], "sum": 0.0,
        }

    grid_x = (x - x0) / px_nm
    grid_y = (y - y0) / px_nm
    if mode == "matlab":
        ci = np.clip(np.rint(grid_x).astype(int), 0, nc - 1)
        ri = np.clip(np.rint(grid_y).astype(int), 0, nr - 1)
    else:
        ci = np.clip(grid_x.astype(int), 0, nc - 1)
        ri = np.clip(grid_y.astype(int), 0, nr - 1)
    flat_shape = nr * nc

    if mode == "matlab":
        img = np.bincount(ri * nc + ci, weights=w,
                          minlength=flat_shape).reshape(nr, nc)
        # iQPALM.m sets mask_size_RI=11, sigma_RI=1, precision_RI=10.
        axis = np.arange(11, dtype=float) - 5.0
        kernel = np.exp(-0.5 * (axis[:, None] ** 2 + axis[None, :] ** 2))
        kernel /= kernel.sum()
        out = ndimage.convolve(img, kernel, mode="constant", cval=0.0)
        groups = [(float(px_nm), len(x))]
    elif mode == "fixed" or err_nm is None:
        img = np.bincount(ri * nc + ci, weights=w,
                          minlength=flat_shape).reshape(nr, nc)
        s = float(fixed_sigma_nm) / px_nm
        out = ndimage.gaussian_filter(img, s, mode="constant")
        groups = [(float(fixed_sigma_nm), len(x))]
    elif mode == "precision":
        e = np.asarray(err_nm, float)[ok]
        # quantile groups: one convolution per group instead of one per point
        qs = np.quantile(e, np.linspace(0, 1, n_groups + 1))
        qs[0] -= 1e-9
        idx = np.clip(np.searchsorted(qs, e, side="left") - 1, 0, n_groups - 1)
        out = np.zeros((nr, nc), float)
        groups = []
        for g in range(n_groups):
            m = idx == g
            if not m.any():
                continue
            sub = np.bincount(ri[m] * nc + ci[m], weights=w[m],
                              minlength=flat_shape).reshape(nr, nc)
            sig_nm = float(np.median(e[m]))
            out += ndimage.gaussian_filter(sub, sig_nm / px_nm, mode="constant")
            groups.append((sig_nm, int(m.sum())))
    else:
        raise ValueError(f"unknown reconstruction mode: {mode}")

    info = {"n": int(len(x)), "px_nm": float(px_nm), "shape": (nr, nc),
            "x0": x0, "y0": y0, "mode": mode, "groups": groups,
            "sum": float(out.sum())}
    return out.astype(np.float32), info


def _scalebar(ax, img, px_nm, nm, frac_y=0.94, frac_x=0.05):
    L = nm / px_nm
    r0, c0 = img.shape[0] * frac_y, img.shape[1] * frac_x
    ax.plot([c0, c0 + L], [r0, r0], "-", color="w", lw=3)
    ax.text(c0 + L / 2, r0 - img.shape[0] * 0.03,
            f"{nm/1000:g} µm" if nm >= 1000 else f"{nm:g} nm",
            color="w", ha="center", fontsize=9)


def busiest(img, win):
    """Centre of the densest ``win``-pixel square -- where a zoom is worth taking."""
    k = max(1, win // 4)
    sm = ndimage.uniform_filter(img.astype(np.float32), k)
    r, c = np.unravel_index(int(np.argmax(sm)), sm.shape)
    r = int(np.clip(r, win // 2, img.shape[0] - win // 2 - 1))
    c = int(np.clip(c, win // 2, img.shape[1] - win // 2 - 1))
    return r, c


def plot(path, img, info, title="", pixel_nm=None, scalebar_nm=10000.0,
         hist_img=None, zoom_nm=3000.0):
    """Full field plus a zoom, because the whole point is invisible at full field.

    At 91 µm across, a 20 nm render pixel and a 178 nm bin both fall well under
    one screen pixel, so the two panels look identical. The zoom is where the
    difference is actually visible, and it is the reason to render at all.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import safi_figures

    px = info["px_nm"]
    has_hist = hist_img is not None
    fig, ax = plt.subplots(2, 2 if has_hist else 1,
                           figsize=(7.0 * (2 if has_hist else 1), 13.4),
                           squeeze=False)

    def show(a, im, ppx, ttl, sb):
        v = np.percentile(im[im > 0], 99.5) if (im > 0).any() else 1.0
        a.imshow(im, cmap="hot", vmin=0, vmax=max(v, 1e-9),
                 interpolation="nearest")
        a.set_title(ttl, fontsize=10)
        a.axis("off")
        _scalebar(a, im, ppx, sb)

    win = max(8, int(round(zoom_nm / px)))
    zr, zc = busiest(img, win)
    zoom = img[zr - win // 2: zr + win // 2, zc - win // 2: zc + win // 2]

    show(ax[0][0], img, px,
         f"{title}\n{info['n']} localisations · {px:g} nm render pixel · "
         f"{info['mode']}", scalebar_nm)
    ax[0][0].add_patch(plt.Rectangle((zc - win // 2, zr - win // 2), win, win,
                                     fill=False, edgecolor="#66ccff", lw=1.2))
    zoom_method = {
        "matlab": "MATLAB fixed Gaussian",
        "precision": "localisation precision",
        "fixed": "fixed physical Gaussian",
    }.get(info["mode"], info["mode"])
    show(ax[1][0], zoom, px,
         f"zoom {zoom_nm/1000:g} µm — {zoom_method}", 500.0)

    if has_hist:
        hpx = float(pixel_nm) if pixel_nm else px
        show(ax[0][1], hist_img, hpx,
             f"histogram at the camera pixel ({hpx:g} nm bins)", scalebar_nm)
        hw = max(4, int(round(zoom_nm / hpx)))
        hr = int(np.clip(round((zr * px) / hpx), hw // 2,
                         hist_img.shape[0] - hw // 2 - 1))
        hc = int(np.clip(round((zc * px) / hpx), hw // 2,
                         hist_img.shape[1] - hw // 2 - 1))
        ax[0][1].add_patch(plt.Rectangle((hc - hw // 2, hr - hw // 2), hw, hw,
                                         fill=False, edgecolor="#66ccff", lw=1.2))
        show(ax[1][1],
             hist_img[hr - hw // 2: hr + hw // 2, hc - hw // 2: hc + hw // 2],
             hpx, f"same {zoom_nm/1000:g} µm, binned — the grid, not the data, "
                  f"sets the resolution", 500.0)

    fig.tight_layout()
    safi_figures.save_figure(fig, path, dpi=140)
    plt.close(fig)
    return path


def selftest(seed=0):
    """Recover known positions and widths from a synthetic localisation set."""
    rng = np.random.default_rng(seed)
    truth = [(2000.0, 3000.0, 20.0), (6000.0, 3000.0, 80.0)]
    xs, ys, es = [], [], []
    for cx, cy, prec in truth:
        n = 4000
        xs.append(rng.normal(cx, prec, n))
        ys.append(rng.normal(cy, prec, n))
        es.append(np.full(n, prec))
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    e = np.concatenate(es)

    img, info = reconstruct(x, y, e, px_nm=10.0,
                            extent=(0.0, 0.0, 8000.0, 6000.0))
    out = []
    for cx, cy, prec in truth:
        # the rendered blob should be sqrt(2) wider than the scatter, because
        # rendering convolves the distribution with a kernel of the same width
        c = int(cx / 10.0)
        r = int(cy / 10.0)
        win = img[r - 40:r + 41, c - 40:c + 41]
        gc = np.arange(win.shape[1]) - 40
        prof = win.sum(axis=0)
        tot = prof.sum()
        mean = (prof * gc).sum() / tot
        sd = np.sqrt((prof * (gc - mean) ** 2).sum() / tot) * 10.0
        out.append((prec, sd, prec * np.sqrt(2)))
    return out, info


if __name__ == "__main__":
    import sys
    rows, info = selftest()
    bad = 0
    print(f"  渲染了 {info['n']} 个定位点，网格 {info['shape']}，"
          f"总和 {info['sum']:.0f}")
    for prec, got, expect in rows:
        err = abs(got - expect) / expect
        ok = err < 0.05
        bad += not ok
        print(f"  定位精度 {prec:5.1f} nm → 渲染宽度 {got:6.1f} nm "
              f"(理论 {expect:6.1f} nm，差 {100*err:4.1f}%)  "
              f"{'ok' if ok else 'FAIL'}")
    sys.exit(1 if bad else 0)
