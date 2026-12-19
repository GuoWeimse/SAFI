"""Fig.2 as event density: where 2c's events gather, at a glance (D-037).

The dot Fig.2 (step3_events.fig2_overlay, MATLAB's look) draws every flt_new
event as an opaque dot, so where tens of thousands of them overlap a busy
site and a quiet one look the same blue. This figure draws the same events
the way the super-resolution reconstruction does: each adds a small Gaussian
to a density map shown in 'hot' on black, so scattered events stay dim red
and the places they pile up glow yellow-white. The optical reference (mask)
sits underneath as grey lines: its slow shading divided out, inverted so the
dark rods of a bright-field image turn light, and everything below its 97th
percentile -- the grain of the image -- left black. The rods reach
``PLATE_CEILING`` times ``fig2_mask_brightness`` grey -- 0.55 until 2026-11-05,
when the operator asked for a brighter mask (D-045) -- and
``fig2_mask_contrast`` sets how the greys between fall off (D-046).

Two rules keep chance from looking like activity:
  * white is never less than ``STACK_FLOOR`` events piled on one spot, so a
    lone event in a sparse, even spread stays red;
  * a site is a spot with at least ``SITE_MIN_EVENTS`` events within 300 nm
    and at least ``SITE_MIN_FOLD`` times what an even spread puts there.
The (up to three) sites are boxed, numbered and enlarged at 20 nm render
pixels on one shared colour scale, each with its count and the count chance
alone would give. Display only: events and mask are left as they are.
"""
import os
import sys

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safi_console  # noqa: E402

# its labels carry µ; 2c and the preview set the console up already, a test
# importing this module alone does not
safi_console.setup()

UP = 2                    # full-field render pixel = camera pixel / 2
SIGMA_FULL_PX = 1.0       # Gaussian per event on the full field, camera px
ZOOM_UM = 3.0
ZOOM_RENDER_NM = 20.0
ZOOM_SIGMA_NM = 30.0      # recon's fixed Gaussian
GAMMA = 0.5               # PowerNorm: low densities stay distinguishable
STACK_FLOOR = 10
SITE_RADIUS_NM = 300.0
SITE_MIN_EVENTS = 10
SITE_MIN_FOLD = 5.0
N_SITES = 3
FIGSIZE_MM = (183.0, 92.0)
DPI = 300                 # 2c's PNG: the 1024-px density grid stays sharp
SITE_COLOUR = "#4fc3f7"
PLATE_CEILING = 0.8       # the mask's brightest grey, at fig2_mask_brightness 1


def density(x_px, y_px, shape, pixel_nm, up=UP, sigma_px=SIGMA_FULL_PX):
    """Events per um^2 on a grid ``up`` times finer than the camera's.

    ``x_px``/``y_px`` are 1-based pixel coordinates (flt_new columns 1, 2):
    camera pixel k spans k - 0.5 .. k + 0.5.
    """
    h, w = shape
    c, _, _ = np.histogram2d((np.asarray(y_px, float) - 0.5) * up,
                             (np.asarray(x_px, float) - 0.5) * up,
                             bins=[h * up, w * up], range=[[0, h * up], [0, w * up]])
    return ndi.gaussian_filter(c, sigma_px * up) / (pixel_nm / up / 1000.0) ** 2


def single_peak(sigma_render_px, render_nm):
    """Peak events/um^2 one isolated event leaves on a render grid."""
    k = int(np.ceil(6 * sigma_render_px)) + 1
    d = np.zeros((2 * k + 1, 2 * k + 1))
    d[k, k] = 1.0
    return float(ndi.gaussian_filter(d, sigma_render_px)[k, k]) / (render_nm / 1000.0) ** 2


def full_vmax(dens, pixel_nm):
    """White on the full field: the densest site, never below STACK_FLOOR events."""
    floor = STACK_FLOOR * single_peak(SIGMA_FULL_PX * UP, pixel_nm / UP)
    return max(float(np.percentile(dens, 99.995)) if dens.size else 0.0, floor)


def _disc_share(region, r, q, radius_px):
    """The share of ``region``'s pixels within ``radius_px`` of pixel (r, q)."""
    k = int(np.ceil(radius_px))
    r0, r1 = max(r - k, 0), min(r + k + 1, region.shape[0])
    q0, q1 = max(q - k, 0), min(q + k + 1, region.shape[1])
    yy, xx = np.mgrid[r0:r1, q0:q1]
    disc = np.hypot(yy - r, xx - q) <= radius_px
    total = int(region.sum())
    return float((region[r0:r1, q0:q1] & disc).sum()) / total if total else 0.0


def find_sites(x_px, y_px, shape, pixel_nm, n=N_SITES, min_sep_px=None,
               region=None):
    """The densest spots that are more than chance, densest first.

    Peaks of a 2-px-smoothed count map, at least a zoom box apart; each must
    hold SITE_MIN_EVENTS events within 300 nm and SITE_MIN_FOLD times the
    count an even spread over the field puts in that disc.

    ``region``: where the events could lie at all -- the analysis ROIs of a ROI
    run (D-061) and/or the near-sample region when 1c keeps only those (D-058/D-059);
    step3_events.site_region builds it. The even spread is then over it, each disc
    counting the region's pixels inside it: over the whole field, 964 events
    kept to 1.3 % of it looked 77 times less likely by chance than they are.
    """
    x_px, y_px = np.asarray(x_px, float), np.asarray(y_px, float)
    if min_sep_px is None:
        min_sep_px = int(np.ceil(ZOOM_UM * 1000.0 / pixel_nm))
    h, w = shape
    radius_px = SITE_RADIUS_NM / pixel_nm
    expected = len(x_px) * np.pi * radius_px ** 2 / (h * w)
    if not len(x_px):
        return []
    region = None if region is None else np.asarray(region, bool)
    c, _, _ = np.histogram2d(y_px - 0.5, x_px - 0.5, bins=[h, w], range=[[0, h], [0, w]])
    work = ndi.gaussian_filter(c, 2.0)
    out = []
    for _ in range(n):
        r, q = np.unravel_index(np.argmax(work), work.shape)
        if work[r, q] <= 0:
            break
        work[max(r - min_sep_px, 0):r + min_sep_px + 1,
             max(q - min_sep_px, 0):q + min_sep_px + 1] = 0
        if region is not None:
            expected = len(x_px) * _disc_share(region, r, q, radius_px)
        count = int((np.hypot(x_px - (q + 1), y_px - (r + 1)) <= radius_px).sum())
        if count < max(SITE_MIN_EVENTS, SITE_MIN_FOLD * expected):
            break                        # the next peaks are weaker still
        out.append({"x_px": float(q + 1), "y_px": float(r + 1),
                    "events_within_300nm": count, "expected_by_chance": float(expected)})
    return out


def plate_lines(reference, black_pct=97.0, white_pct=99.95, flatten_px=8.0):
    """The mask's rods as 0..1 lines on black (see the module docstring)."""
    grey = np.asarray(reference, float)
    if grey.ndim == 3:
        grey = grey[:, :, :3].mean(axis=2)
    blur = ndi.gaussian_filter(grey, flatten_px)
    floor = max(float(np.abs(blur).max()) * 1e-6, 1e-12)
    flat = ndi.gaussian_filter(grey, 0.7) / np.maximum(blur, floor)
    v = -np.nan_to_num(flat)
    lo, hi = np.percentile(v, [black_pct, white_pct])
    if not hi > lo:
        return np.zeros(v.shape)
    return np.clip((v - lo) / (hi - lo), 0.0, 1.0)


def tone_plate(lines, brightness=1.0, contrast=1.0):
    """``plate_lines`` at Fig.2's mask brightness and contrast (D-045, D-046).

    The brightest line is ``PLATE_CEILING`` times ``brightness`` (1 at most);
    the greys between are raised to the power ``contrast``: above 1 the faint
    ones sink and the rods stand out, below 1 they come up. Black stays black.
    """
    ceiling = float(np.clip(PLATE_CEILING * float(brightness), 0.0, 1.0))
    return np.power(lines, contrast if contrast > 0 else 1.0) * ceiling


def mask_plate(reference, black_pct=97.0, white_pct=99.95, ceiling=PLATE_CEILING,
               flatten_px=8.0):
    """The mask as grey lines on black, 0..ceiling (see the module docstring)."""
    return plate_lines(reference, black_pct, white_pct, flatten_px) * ceiling


def blend(grey, dens, vmax, gamma=GAMMA, cmap="hot"):
    """Density in ``cmap`` over the grey plate, opacity rising with density."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import PowerNorm
    norm = PowerNorm(gamma=gamma, vmin=0.0, vmax=vmax, clip=True)
    a = np.ma.filled(norm(dens), 0.0).astype(float)
    rgb = plt.get_cmap(cmap)(a)[..., :3]
    alpha = np.clip(a * 1.6, 0.0, 1.0)[..., None]
    return np.repeat(grey[..., None], 3, axis=2) * (1.0 - alpha) + rgb * alpha, norm


def power_ticks(vmax, gamma=GAMMA, n=4):
    """Round values evenly spaced along a PowerNorm colour bar."""
    out = [0.0]
    for i, v in enumerate(vmax * (np.arange(1, n) / (n - 1)) ** (1.0 / gamma), 1):
        step = 10 ** np.floor(np.log10(v))
        if i == n - 1:                 # top: two significant digits, never above vmax
            step /= 10
            out.append(float(np.floor(v / step) * step))
        else:
            out.append(float(np.round(v / step) * step))
    return sorted(set(out))


def _scale_bar(ax, width_px, pixel_nm, y, fs=5.5):
    """The longest of 20/10/5/2/1/0.5 um that fits in a quarter of the image."""
    for um in (20, 10, 5, 2, 1, 0.5):
        length = um * 1000.0 / pixel_nm
        if length <= 0.25 * width_px:
            break
    x0 = 0.04 * width_px
    ax.plot([x0, x0 + length], [y, y], color="white", lw=1.2, solid_capstyle="butt")
    ax.text(x0 + length / 2, y - 0.012 * width_px,
            f"{um:g} µm" if um >= 1 else f"{um * 1000:g} nm", color="white",
            ha="center", va="bottom", fontsize=fs)


def figure(reference, x_px, y_px, pixel_nm, rois=None, label="", brightness=1.0,
           contrast=1.0, outline=None, region=None, dim=None):
    """(figure, sites) for flt_new's 1-based pixel columns over ``reference``.

    ``brightness`` and ``contrast`` are ``fig2_mask_brightness`` and
    ``fig2_mask_contrast``, the mask's (tone_plate). ``outline`` is the
    near-sample region's edge, ``(x, y)`` (D-058/D-059); ``region`` where the
    events can lie -- the analysis ROIs (D-061) and/or that region when 1c keeps
    only its events -- which the sites' chance count is then over (see
    find_sites); ``dim`` that region when the picture only picks its events
    out: the rest of the field is drawn at safi_sample_mask.DIM brightness.
    """
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    x_px, y_px = np.asarray(x_px, float), np.asarray(y_px, float)
    h, w = np.asarray(reference).shape[:2]
    plate = tone_plate(plate_lines(reference), brightness, contrast)
    dens = density(x_px, y_px, (h, w), pixel_nm)
    vmax = full_vmax(dens, pixel_nm)
    rgb, norm = blend(np.kron(plate, np.ones((UP, UP))), dens, vmax)
    if dim is not None:
        import safi_sample_mask
        rgb[~np.kron(np.asarray(dim, bool), np.ones((UP, UP), bool))] *= safi_sample_mask.DIM
    sites = find_sites(x_px, y_px, (h, w), pixel_nm, region=region)
    half = ZOOM_UM * 1000.0 / pixel_nm / 2

    mm = 1 / 25.4
    fig = plt.figure(figsize=(FIGSIZE_MM[0] * mm, FIGSIZE_MM[1] * mm), facecolor="white")
    ax = fig.add_axes([0.01, 0.04, 0.47, 0.92])
    ax.imshow(rgb, extent=(0.5, w + 0.5, h + 0.5, 0.5), interpolation="nearest")
    if rois:
        import safi_regional
        for roi in rois:
            corners = safi_regional.roi_polygon(roi)
            ring = np.vstack([corners, corners[:1]]) + 1.0     # 1-based like the events
            ax.plot(ring[:, 1], ring[:, 0], "-", color="yellow", lw=0.8)
    if outline is not None and len(outline[0]):
        import safi_sample_mask
        ax.plot(outline[0], outline[1], "-", color=safi_sample_mask.COLOUR,
                lw=safi_sample_mask.LINE_WIDTH)
    ax.set_xlim(0.5, w + 0.5)
    ax.set_ylim(h + 0.5, 0.5)
    ax.set_axis_off()
    head = f"{label}\n" if label else ""
    ax.text(0.012, 0.988, f"{head}{len(x_px):,} events", transform=ax.transAxes,
            color="white", ha="left", va="top", fontsize=5.5)
    _scale_bar(ax, w, pixel_nm, h - 0.035 * h)
    for i, s in enumerate(sites, 1):
        ax.add_patch(Rectangle((s["x_px"] - half, s["y_px"] - half), 2 * half, 2 * half,
                               fill=False, ec=SITE_COLOUR, lw=0.7))
        ax.text(s["x_px"] + half + 0.006 * w, s["y_px"] - half, str(i), color=SITE_COLOUR,
                fontsize=6, ha="left", va="top", fontweight="bold")
    fig.text(0.005, 0.985, "a", fontsize=8, fontweight="bold", va="top")
    cax = fig.add_axes([0.488, 0.30, 0.008, 0.40])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap="hot"), cax=cax,
                      ticks=power_ticks(vmax))
    cb.set_label("events µm$^{-2}$", fontsize=5.5, labelpad=2)
    cb.ax.tick_params(labelsize=5, length=2, width=0.5)
    cb.outline.set_linewidth(0.4)

    if not sites:
        fig.text(0.56, 0.75, f"No spot with ≥ {SITE_MIN_EVENTS} events within 300 nm\n"
                             f"and ≥ {SITE_MIN_FOLD:g}× what an even spread puts there.",
                 fontsize=6, ha="left", va="top", color="0.25")
        return fig, sites

    # the sites enlarged: 20 nm render pixels, the mask bilinear underneath,
    # one colour scale so a busier site looks brighter
    n_px = int(round(ZOOM_UM * 1000.0 / ZOOM_RENDER_NM))
    centres = (np.arange(n_px) + 0.5) * ZOOM_RENDER_NM / pixel_nm
    zooms = []
    for s in sites:
        x0, y0 = s["x_px"] - half, s["y_px"] - half
        sel = (np.abs(x_px - s["x_px"]) <= half + 2) & (np.abs(y_px - s["y_px"]) <= half + 2)
        c, _, _ = np.histogram2d((y_px[sel] - y0) * pixel_nm / ZOOM_RENDER_NM,
                                 (x_px[sel] - x0) * pixel_nm / ZOOM_RENDER_NM,
                                 bins=[n_px, n_px], range=[[0, n_px], [0, n_px]])
        zooms.append(ndi.gaussian_filter(c, ZOOM_SIGMA_NM / ZOOM_RENDER_NM)
                     / (ZOOM_RENDER_NM / 1000.0) ** 2)
    zoom_vmax = max([float(np.percentile(z, 99.9)) for z in zooms]
                    + [STACK_FLOOR * single_peak(ZOOM_SIGMA_NM / ZOOM_RENDER_NM, ZOOM_RENDER_NM)])
    for i, (s, zd) in enumerate(zip(sites, zooms), 1):
        zx = 0.56 + ((i - 1) % 2) * 0.225
        zy = 0.52 - ((i - 1) // 2) * 0.48
        zax = fig.add_axes([zx, zy, 0.2, 0.44])
        rr, cc = np.meshgrid(s["y_px"] - half + centres - 1.0,
                             s["x_px"] - half + centres - 1.0, indexing="ij")
        under = ndi.map_coordinates(plate, [rr, cc], order=1, mode="nearest")
        zrgb, znorm = blend(under, zd, zoom_vmax)
        zax.imshow(zrgb, interpolation="nearest")
        zax.set_axis_off()
        zax.text(0.03, 0.97, f"{i}   {s['events_within_300nm']} events within 300 nm\n"
                             f"     {s['expected_by_chance']:.1f} expected by chance",
                 transform=zax.transAxes, color="white", fontsize=5.5, ha="left", va="top")
        zax.add_patch(Rectangle((0, 0), 1, 1, transform=zax.transAxes, fill=False,
                                ec=SITE_COLOUR, lw=0.8))
        _scale_bar(zax, n_px, ZOOM_RENDER_NM, n_px * 0.92)
        fig.text(zx - 0.006, zy + 0.44, "bcd"[i - 1], fontsize=8, fontweight="bold",
                 va="top", ha="right")
    zcax = fig.add_axes([0.80, 0.24, 0.16, 0.02])      # the empty fourth cell
    zcb = fig.colorbar(mpl.cm.ScalarMappable(norm=znorm, cmap="hot"), cax=zcax,
                       orientation="horizontal", ticks=power_ticks(zoom_vmax))
    panels = "b" if len(sites) == 1 else f"b–{'bcd'[len(sites) - 1]}"
    zcb.set_label(f"events µm$^{{-2}}$ ({panels})", fontsize=5.5, labelpad=2)
    zcb.ax.tick_params(labelsize=5, length=2, width=0.5)
    zcb.outline.set_linewidth(0.4)
    return fig, sites
