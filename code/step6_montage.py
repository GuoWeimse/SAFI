"""Look at the detected spots.

A detection pipeline can produce a confident-looking catalogue out of hot pixels
and cosmic rays. This crops the brightest accepted events and, for contrast, an
equal number of random positions from the same frames, so the two can be compared
side by side. A real PSF is a round blob a couple of pixels across; a hot pixel is
a single bright pixel; a cosmic ray is a streak.
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safi_io as sio
import safi_detect as sd
import safi_config as cfg
import safi_store as store
import safi_progress
import safi_figures

OUT = cfg.out_dir()
BKG_BACK, BKG_FWD, HALF = int(cfg.get("bkg_back")), int(cfg.get("bkg_fwd")), 6
DATASETS = list(dict.fromkeys(str(x) for x in (cfg.get("datasets") or []) if x))
C = sd.COL


def crops(dataset, events, n=48, seed=0):
    """Return (event crops, control crops) as (n, 13, 13) arrays."""
    src = sio.open_source(store.dataset_path(dataset))     # folder or .npy
    rng = np.random.default_rng(seed)

    order = np.argsort(events[:, C["intensity"]])[::-1]
    pick = events[order[:n * 4]]
    pick = pick[rng.choice(len(pick), min(n, len(pick)), replace=False)]

    ev_crops, ct_crops = [], []
    for row in pick:
        f = int(row[C["frame"]])
        lo, hi = f - BKG_BACK, f + BKG_FWD + 1
        if lo < 0 or hi > len(src):
            continue
        stack = src.read_range(lo, hi)
        corrected, _ = sio.insitu_background(stack, BKG_BACK, BKG_FWD)
        frame = corrected[0]
        r, c = int(round(row[C["peak_row"]])), int(round(row[C["peak_col"]]))
        ev_crops.append(frame[r - HALF:r + HALF + 1, c - HALF:c + HALF + 1])
        rr = rng.integers(HALF + 2, frame.shape[0] - HALF - 2)
        cc = rng.integers(HALF + 2, frame.shape[1] - HALF - 2)
        ct_crops.append(frame[rr - HALF:rr + HALF + 1, cc - HALF:cc + HALF + 1])
    return np.array(ev_crops), np.array(ct_crops)


def panel(ax, arr, title, vmax):
    grid = int(np.ceil(np.sqrt(len(arr))))
    tile = np.full((grid * 14, grid * 14), np.nan)
    for i, cr in enumerate(arr):
        r, c = divmod(i, grid)
        tile[r * 14:r * 14 + 13, c * 14:c * 14 + 13] = cr
    ax.imshow(tile, cmap="inferno", vmin=-vmax * 0.2, vmax=vmax)
    ax.set_title(title)
    ax.axis("off")


def montage_dataset(ds):
    k = cfg.k_for_dataset(ds)
    movie = store.movie_id(ds)
    z, _ = store.load("step3", f"events_{ds}_th{k:g}", movie=movie,
                      dataset=ds)
    with z:
        ev = z["events"]
    print(f"{len(ev)} accepted events; cropping the brightest")
    e, c = crops(ds, ev)
    print(f"cropped {len(e)} events and {len(c)} random controls")

    # the crops are the product: re-drawing the montage should not mean reading
    # a hundred frames off the movie again, and a saved crop stack is what makes
    # "these are the spots that were judged" auditable later
    path = store.save("step6", f"montage_{ds}",
                      {"event_crops": e, "control_crops": c,
                       "half_width_px": HALF},
                      movie=movie, dataset=ds)
    print(f"  → {os.path.basename(path)}")

    vmax = np.percentile(e, 99)
    fig, ax = plt.subplots(1, 2, figsize=(13, 6.6))
    panel(ax[0], e, f"detected events ({len(e)})", vmax)
    panel(ax[1], c, f"random positions, same frames ({len(c)})", vmax)
    fig.suptitle(f"{ds}: are the detections real point spread functions?",
                 fontsize=13)
    fig.tight_layout()
    # the output folder is flat: without the dataset in the name each dataset
    # of a batch overwrote the last one's figures (D-049)
    ds_out = store.figure_dir("step6", OUT, ds)
    names = (f"spot_montage_{ds}_th{k:g}.png", f"spot_radial_profile_{ds}_th{k:g}.png")
    safi_figures.save_figure(fig, os.path.join(ds_out, names[0]), dpi=130)

    # radial profile: a PSF falls off, a hot pixel does not
    yy, xx = np.mgrid[-HALF:HALF + 1, -HALF:HALF + 1]
    rad = np.round(np.hypot(yy, xx)).astype(int)
    prof_e = [e[:, rad == d].mean() for d in range(HALF + 1)]
    prof_c = [c[:, rad == d].mean() for d in range(HALF + 1)]
    fig2, a = plt.subplots(figsize=(6, 4))
    a.plot(range(HALF + 1), prof_e, "o-", label="detected events")
    a.plot(range(HALF + 1), prof_c, "s--", label="random positions")
    a.set_xlabel("distance from centre (pixels)")
    a.set_ylabel("mean counts")
    a.set_title("radial profile")
    a.legend()
    a.grid(alpha=.3)
    fig2.tight_layout()
    safi_figures.save_figure(fig2, os.path.join(ds_out, names[1]), dpi=130)

    print("centre-to-edge contrast: events %.0f -> %.0f, random %.0f -> %.0f"
          % (prof_e[0], prof_e[-1], prof_c[0], prof_c[-1]))
    print(f"wrote {names[0]} and {names[1]}")


def main():
    os.makedirs(OUT, exist_ok=True)
    store.warn_legacy(OUT)
    safi_progress.emit(0, len(DATASETS), "数据集", "斑点核验")
    for i, ds in enumerate(DATASETS, 1):
        print(f"\n=== {ds}: spot validation ===", flush=True)
        montage_dataset(ds)
        safi_progress.emit(i, len(DATASETS), "数据集", ds)


if __name__ == "__main__":
    try:
        main()
    except (store.MissingProduct, store.MissingMovie) as e:
        store.report(e)
        sys.exit(2)
