"""First look at each movie: projections, intensity trace, noise level.

Read-only with respect to the source data; everything lands in ../output.
"""
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safi_io as sio
import safi_laser
import safi_config as cfg
import safi_store as store
import safi_progress
import safi_figures

OUT = cfg.out_dir()
DATASETS = [(d, int(cfg.get("survey_stride"))) for d in cfg.get("datasets")]


def survey(name, stride):
    folder = store.dataset_path(name)
    ds_out = store.figure_dir("step1", OUT, name)
    # before anything is read: the movie's content proxy is half of what names
    # the product, so a replaced data file cannot land on an old result
    movie = store.movie_id(name)
    # open_source, not list_frames: the panel lets you point at a repacked .npy
    # and this step used to be the one that could not read it
    src = sio.open_source(folder)
    t0 = time.time()
    p = sio.project(src, None, stride=stride)
    print(f"{name}: {len(src)} frames, sampled {p['n']} (stride {stride}) "
          f"in {time.time()-t0:.0f}s")

    # illumination envelope, from s0_Laser_spot_Gaussian_fit. Saved with the
    # survey so step 4 can divide per-particle rates by the local excitation.
    prof = safi_laser.fit_profile(p["mean"])
    rel = safi_laser.relative_map(prof)
    print(f"   laser spot: centre ({prof['row0']:.0f}, {prof['col0']:.0f}) px, "
          f"sigma {prof['sigma_row']:.0f} x {prof['sigma_col']:.0f} px, "
          f"r2 {prof['r2']:.3f}")
    print(f"   relative illumination across the field: "
          f"{rel.min():.2f} at the dimmest corner, "
          f"{(rel < 0.5).mean()*100:.0f}% of pixels below half")

    out = store.save("step1", f"survey_{name}",
                     {"mean": p["mean"], "std": p["std"], "max": p["max"],
                      "min": p["min"], "frame_mean": p["frame_mean"],
                      "stride": stride, "n_total": len(src),
                      "laser_params": prof["params"], "laser_rel": rel},
                     movie=movie, dataset=name)
    print(f"   → {os.path.basename(out)}")
    safi_laser.plot_profile(os.path.join(ds_out, f"laser_{name}.png"),
                            p["mean"], prof, pixel_nm=float(cfg.get("pixel_nm")),
                            min_rel=float(cfg.get("illum_min_rel")))

    fm = p["frame_mean"]
    print(f"   frame mean: {fm.mean():.1f} +- {fm.std():.1f} "
          f"(first {fm[:20].mean():.1f}, last {fm[-20:].mean():.1f})")
    print(f"   pixel std : median {np.median(p['std']):.1f}, "
          f"p99 {np.percentile(p['std'], 99):.1f}, max {p['std'].max():.1f}")
    print(f"   max proj  : median {np.median(p['max']):.0f}, "
          f"p99.9 {np.percentile(p['max'], 99.9):.0f}, max {p['max'].max():.0f}")

    fig, ax = plt.subplots(2, 2, figsize=(11, 10))
    for a, key, title in zip(ax.ravel(), ["mean", "std", "max", "min"],
                             ["Mean projection", "Std projection (activity)",
                              "Max projection", "Min projection"]):
        img = p[key]
        lo, hi = np.percentile(img, [1, 99.8])
        im = a.imshow(img, cmap="inferno", vmin=lo, vmax=hi)
        a.set_title(f"{title}\n[{lo:.0f}, {hi:.0f}]")
        a.axis("off")
        fig.colorbar(im, ax=a, fraction=0.046)
    fig.suptitle(f"{name}  -  {p['n']} of {len(src)} frames", fontsize=13)
    fig.tight_layout()
    safi_figures.save_figure(fig, os.path.join(ds_out, f"survey_{name}.png"), dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.plot(np.arange(p["n"]) * stride, fm, lw=0.7)
    ax.set_xlabel("frame")
    ax.set_ylabel("mean counts")
    ax.set_title(f"{name}: whole-field intensity vs time")
    fig.tight_layout()
    safi_figures.save_figure(fig, os.path.join(ds_out, f"trace_{name}.png"), dpi=110)
    plt.close(fig)
    return p


def compare(results):
    """One figure for the numbers printed above -- the datasets side by side.

    Each dataset already gets its own projection panel; what the text comparison
    was doing and the figures were not is putting them on the same axes.
    """
    cols = ["tab:red", "tab:gray", "tab:blue", "tab:green"]
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))

    for i, (name, p) in enumerate(results.items()):
        c = cols[i % len(cols)]
        fm = p["frame_mean"]
        x = np.arange(p["n"]) * p["stride"]
        ax[0, 0].plot(x, fm, lw=.7, color=c,
                      label=f"{name}: {fm.mean():.1f} +- {fm.std():.1f}")
        # a falling line is photobleaching; a flat one means the in-situ
        # background has nothing to compensate for
        ax[0, 0].plot(x, np.poly1d(np.polyfit(x, fm, 1))(x), lw=1.6, ls="--",
                      color=c, alpha=.8)

        s = p["std"].ravel()
        ax[0, 1].hist(s, bins=np.linspace(0, np.percentile(s, 99.9) * 1.5, 120),
                      histtype="step", lw=1.4, color=c, label=name)
        ax[0, 1].axvline(np.median(s), color=c, lw=.8, ls=":")

        m = p["max"].ravel()
        ax[1, 0].hist(m, bins=np.linspace(m.min(), np.percentile(m, 99.9) * 1.4,
                                          120),
                      histtype="step", lw=1.4, color=c, label=name)
        ax[1, 0].axvline(np.percentile(m, 99.9), color=c, lw=.8, ls=":")

        # survival curve: what fraction of pixels ever got brighter than x.
        # This is where turnovers show up -- the bulk of the histogram is
        # background and looks identical for substrate and buffer.
        srt = np.sort(m)
        frac = 1.0 - np.arange(len(srt)) / len(srt)
        keep = frac > 1e-6
        ax[1, 1].loglog(srt[keep], frac[keep], lw=1.5, color=c, label=name)

    ax[0, 0].set_xlabel("frame")
    ax[0, 0].set_ylabel("whole-field mean (counts)")
    ax[0, 0].set_title("illumination stability  (dashed = linear trend)")
    ax[0, 0].legend(fontsize=8)
    ax[0, 0].grid(alpha=.3)

    ax[0, 1].set_yscale("log")
    ax[0, 1].set_xlabel("per-pixel temporal std (counts)")
    ax[0, 1].set_ylabel("pixels")
    ax[0, 1].set_title("pixel noise  (dotted = median)")
    ax[0, 1].legend(fontsize=8)

    ax[1, 0].set_yscale("log")
    ax[1, 0].set_xlabel("max projection (counts)")
    ax[1, 0].set_ylabel("pixels")
    ax[1, 0].set_title("brightest value each pixel ever reached\n"
                       "(dotted = p99.9)")
    ax[1, 0].legend(fontsize=8)

    ax[1, 1].set_xlabel("max projection (counts)")
    ax[1, 1].set_ylabel("fraction of pixels above")
    ax[1, 1].set_title("upper tail -- where turnovers live\n"
                       "separation here is the first sign of real signal")
    ax[1, 1].legend(fontsize=8)
    ax[1, 1].grid(alpha=.3, which="both")

    fig.tight_layout()
    out = os.path.join(store.figure_dir("step1", OUT), "survey_compare.png")
    safi_figures.save_figure(fig, out, dpi=120)
    plt.close(fig)
    print(f"\nwrote {out}")

    # the same comparison in words, so the figure is not the only record
    names = list(results)
    if len(names) >= 2:
        a, b = results[names[0]], results[names[1]]
        pa, pb = np.percentile(a["max"], 99.9), np.percentile(b["max"], 99.9)
        print(f"  max proj p99.9: {names[0]} {pa:.0f} vs {names[1]} {pb:.0f} "
              f"({pa/max(pb,1e-9):.2f}x)")
        print(f"  单个最大值 {a['max'].max():.0f} / {b['max'].max():.0f} "
              f"只是一个像素，通常是热点或宇宙线，别拿它下结论")


def main():
    os.makedirs(OUT, exist_ok=True)
    store.warn_legacy(OUT)
    results = {}
    for i, (name, stride) in enumerate(DATASETS, 1):
        p = survey(name, stride)
        p["stride"] = stride
        results[name] = p
        safi_progress.emit(i, len(DATASETS), "数据集", name)
    if len(results) > 1:
        compare(results)


if __name__ == "__main__":
    try:
        main()
    except (store.MissingProduct, store.MissingMovie) as e:
        store.report(e)
        sys.exit(2)
