"""Laser illumination profile, following s0_Laser_spot_Gaussian_fit_20220307.m.

The excitation spot is far from flat -- on this data the mean projection falls
by roughly a third from the centre to the corners. A particle sitting at the
edge sees less light, so it turns over less often for reasons that have nothing
to do with catalysis. Comparing per-particle rates across the field without
correcting for that compares illumination, not activity.

This fits a 2D Gaussian to the mean projection, turns it into a relative
illumination map normalised to 1 at the peak, and divides rates by the value at
each particle's position.

Two cautions, both worth knowing before trusting the correction:

* the fit describes the *excitation* profile only if the mean projection is
  dominated by scattered/background light rather than by the sample. Check the
  residual panel of the figure -- structure there means the sample is leaking in.
* dividing by a small number at the edge inflates both the rate and its noise.
  ``min_rel`` drops particles below a floor rather than reporting a huge rate
  with no error bar.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage, optimize


def _model(p, r, c):
    amp, off, r0, c0, sr, sc = p
    return off + amp * np.exp(-0.5 * (((r - r0) / sr) ** 2 + ((c - c0) / sc) ** 2))


def envelope(image: np.ndarray, block: int = 16, pct: float = 20.0):
    """Coarse grid of block-wise low percentiles: the illumination without the sample.

    Smoothing alone is not enough. Molecules do not sit uniformly -- they turn
    over more where the excitation is brighter -- so blurring them folds a
    sample-shaped term into the very envelope being measured, inflating the
    amplitude and narrowing the width. A low percentile inside each block sees
    only pixels that were dark for most of the movie, so the sample drops out
    by construction. Returns (row centres, col centres, values).
    """
    nr, nc = image.shape
    n_r, n_c = max(1, nr // block), max(1, nc // block)
    r_edges = [i * block for i in range(n_r)] + [nr]
    c_edges = [j * block for j in range(n_c)] + [nc]
    rows = np.array([(r_edges[i] + r_edges[i + 1] - 1) / 2 for i in range(n_r)])
    cols = np.array([(c_edges[j] + c_edges[j + 1] - 1) / 2 for j in range(n_c)])
    vals = np.empty((n_r, n_c))
    for i in range(n_r):
        for j in range(n_c):
            vals[i, j] = np.percentile(
                image[r_edges[i]:r_edges[i + 1], c_edges[j]:c_edges[j + 1]], pct)
    return rows, cols, vals


def fit_profile(image: np.ndarray, block: int = 16, pct: float = 20.0,
                smooth: float = 8.0):
    """Fit an axis-aligned 2D Gaussian to the illumination.

    The fit runs on the block-wise low-percentile envelope (see ``envelope``),
    not on the raw or merely smoothed image. ``smooth`` is used only for the
    display panels.

    Returns a dict with the parameters, the fitted image and the residual.
    """
    image = image.astype(np.float64)
    nr, nc = image.shape
    er, ec, ev = envelope(image, block, pct)
    rs, cs = np.meshgrid(er, ec, indexing="ij")
    zs = ev

    rr, cc = np.mgrid[0:nr, 0:nc]
    lo, hi = np.percentile(ev, [5, 99])
    p0 = [max(hi - lo, 1e-6), lo, nr / 2, nc / 2, nr / 3, nc / 3]
    bounds = ([0, -np.inf, 0, 0, 1.0, 1.0],
              [np.inf, np.inf, nr, nc, 10 * nr, 10 * nc])

    def resid(p):
        return (_model(p, rs, cs) - zs).ravel()

    sol = optimize.least_squares(resid, p0, bounds=bounds, method="trf")
    p = sol.x
    fit = _model(p, rr, cc)
    # r2 is judged against the envelope the fit was given, not against the raw
    # frame -- the molecules are not something this model is meant to explain
    env_fit = _model(p, rs, cs)
    ss_tot = float(np.sum((zs - zs.mean()) ** 2))
    return {
        "params": p,
        "amp": p[0], "offset": p[1], "row0": p[2], "col0": p[3],
        "sigma_row": p[4], "sigma_col": p[5],
        "fit": fit,
        "residual": ndimage.gaussian_filter(image, smooth) - fit,
        "env_residual": zs - env_fit,
        "smoothed": ndimage.gaussian_filter(image, smooth),
        "r2": 1 - float(np.sum((zs - env_fit) ** 2)) / ss_tot if ss_tot > 0
        else np.nan,
    }


def relative_map(profile, shape=None):
    """Illumination relative to the brightest point, in (0, 1].

    The constant offset is excluded: it is camera baseline plus stray light, not
    excitation, and leaving it in would flatten the correction towards 1.
    """
    p = profile["params"]
    if shape is None:
        rel = profile["fit"] - p[1]
    else:
        rr, cc = np.mgrid[0:shape[0], 0:shape[1]]
        rel = _model(p, rr, cc) - p[1]
    peak = rel.max()
    return rel / peak if peak > 0 else np.ones_like(rel)


def correct_rates(rates, rows, cols, rel_map, min_rel: float = 0.3):
    """Divide rates by the local relative illumination.

    Returns (corrected, factor, keep). ``keep`` is False where the illumination
    is below ``min_rel``: there the division amplifies the rate by more than
    1/min_rel and the result is dominated by how well the fit extrapolates into
    a dim corner, which is not something to report as a measurement.
    """
    rates = np.asarray(rates, float)
    r = np.clip(np.round(np.asarray(rows)).astype(int), 0, rel_map.shape[0] - 1)
    c = np.clip(np.round(np.asarray(cols)).astype(int), 0, rel_map.shape[1] - 1)
    factor = rel_map[r, c]
    keep = factor >= min_rel
    out = np.where(factor > 0, rates / np.maximum(factor, 1e-9), np.nan)
    return out, factor, keep


def plot_profile(path, image, profile, pixel_nm=None, centres=None,
                 min_rel=0.3):
    """Four panels: the projection, the fit, the residual and a radial cut."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import safi_figures

    rel = relative_map(profile)
    fig, ax = plt.subplots(2, 2, figsize=(12, 9.5))

    lo, hi = np.percentile(profile["smoothed"], [1, 99.5])
    im0 = ax[0, 0].imshow(profile["smoothed"], cmap="inferno", vmin=lo, vmax=hi)
    ax[0, 0].contour(profile["fit"], levels=6, colors="w", linewidths=.7)
    ax[0, 0].plot(profile["col0"], profile["row0"], "c+", ms=14, mew=2)
    ax[0, 0].set_title("mean projection (smoothed) + fitted contours")
    fig.colorbar(im0, ax=ax[0, 0], fraction=.046)

    im1 = ax[0, 1].imshow(rel, cmap="viridis", vmin=0, vmax=1)
    ax[0, 1].contour(rel, levels=[min_rel], colors="r", linewidths=1.4)
    if centres is not None and len(centres):
        ax[0, 1].plot(centres[:, 1], centres[:, 0], "w.", ms=3, alpha=.7)
    ax[0, 1].set_title(f"relative illumination  (red = {min_rel:g} cutoff"
                       + (", dots = particles)" if centres is not None else ")"))
    fig.colorbar(im1, ax=ax[0, 1], fraction=.046)

    res = profile["env_residual"]
    v = max(np.percentile(np.abs(res), 99), 1e-9)
    im2 = ax[1, 0].imshow(res, cmap="coolwarm", vmin=-v, vmax=v,
                          interpolation="nearest")
    ax[1, 0].set_title(f"envelope residual, per block  (r2 = {profile['r2']:.3f})\n"
                       "a Gaussian is only an approximation to a real spot")
    fig.colorbar(im2, ax=ax[1, 0], fraction=.046)

    # bin radially: the spot is elliptical, so a scatter against plain radius
    # has real spread at every distance and plotting raw points looks like noise
    nr, nc = image.shape
    rr, cc = np.mgrid[0:nr, 0:nc]
    d = np.hypot((rr - profile["row0"]) / profile["sigma_row"],
                 (cc - profile["col0"]) / profile["sigma_col"]).ravel()
    dat, fitv = profile["smoothed"].ravel(), profile["fit"].ravel()
    edges = np.linspace(0, np.percentile(d, 99.5), 45)
    idx = np.clip(np.digitize(d, edges) - 1, 0, len(edges) - 2)
    ctr = 0.5 * (edges[:-1] + edges[1:])
    m_dat = np.array([dat[idx == i].mean() if (idx == i).any() else np.nan
                      for i in range(len(ctr))])
    s_dat = np.array([dat[idx == i].std() if (idx == i).any() else np.nan
                      for i in range(len(ctr))])
    m_fit = np.array([fitv[idx == i].mean() if (idx == i).any() else np.nan
                      for i in range(len(ctr))])
    ax[1, 1].errorbar(ctr, m_dat, yerr=s_dat, fmt="o", ms=4, lw=1, capsize=2,
                      color="tab:blue", alpha=.8, label="data (mean ± sd)")
    ax[1, 1].plot(ctr, m_fit, "-", lw=2, color="crimson", label="fit")
    ax[1, 1].set_xlabel("elliptical radius  (units of sigma)"
                        + (f"   [1 px = {pixel_nm:g} nm]" if pixel_nm else ""))
    ax[1, 1].set_ylabel("counts")
    ax[1, 1].set_title(f"radial profile   sigma {profile['sigma_row']:.0f} x "
                       f"{profile['sigma_col']:.0f} px")
    ax[1, 1].legend(fontsize=8)
    ax[1, 1].grid(alpha=.3)

    fig.tight_layout()
    safi_figures.save_figure(fig, path, dpi=120)
    plt.close(fig)
    return path


def _synthetic(truth, nr=256, nc=256, seed=0, n_mol=300):
    """A Gaussian envelope with noise and single molecules sprinkled on top."""
    rng = np.random.default_rng(seed)
    rr, cc = np.mgrid[0:nr, 0:nc]
    field = _model(truth, rr, cc) + rng.normal(0, 20, (nr, nc))
    for _ in range(n_mol):
        r, c = rng.integers(5, nr - 5), rng.integers(5, nc - 5)
        field[r - 1:r + 2, c - 1:c + 2] += rng.uniform(500, 5000)
    return field


def selftest(seed: int = 0):
    """Two regimes, because they behave very differently.

    Narrow spot (decays inside the field): every parameter is recoverable.
    Wide spot (fills the field): amplitude, baseline and width trade off against
    each other -- a wide Gaussian on a low baseline is nearly indistinguishable
    from a narrow one on a high baseline when you only see the top of it. What
    survives that degeneracy is the *shape*, which is all the correction uses,
    so the map is checked directly rather than the parameters.
    """
    out = []
    for tag, truth in (("窄光斑（在视场内衰减）", [800., 1000., 120., 140., 40., 50.]),
                       ("宽光斑（铺满视场）", [800., 1000., 120., 140., 90., 110.])):
        field = _synthetic(truth, seed=seed)
        p = fit_profile(field)
        got = [p["amp"], p["offset"], p["row0"], p["col0"],
               p["sigma_row"], p["sigma_col"]]
        par = [(n, w, g, abs(g - w) / max(abs(w), 1e-9)) for n, w, g in
               zip(["amp", "offset", "row0", "col0", "sig_r", "sig_c"],
                   truth, got)]

        rr, cc = np.mgrid[0:field.shape[0], 0:field.shape[1]]
        rel_true = _model(truth, rr, cc) - truth[1]
        rel_true /= rel_true.max()
        rel_fit = relative_map(p)
        out.append((tag, par, float(np.abs(rel_fit - rel_true).max())))
    return out


if __name__ == "__main__":
    import sys
    bad = 0
    for tag, par, map_err in selftest():
        print(f"\n=== {tag} ===")
        for name, want, got, rel in par:
            print(f"  {name:8s} 真值 {want:8.1f}  拟合 {got:8.1f}  "
                  f"偏差 {100*rel:5.1f}%")
        ok = map_err < 0.05
        bad += not ok
        print(f"  → 相对分布图最大偏差 {100*map_err:.1f}%  "
              f"{'ok' if ok else 'FAIL'}（这才是校正真正用到的量）")
    sys.exit(1 if bad else 0)
