"""Threshold sweep and PSF diagnostics, on the substrate movie and the control.

Mirrors the training session: raise k until detections collapse, then read the
PSF width, localisation error and intensity off the surviving events.
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safi_detect as sd
import safi_run
import safi_config as cfg
import safi_store as store
import safi_progress
import safi_figures

OUT = cfg.out_dir()
# Below k=5 the candidate count explodes into the thousands per frame and the
# fitting cost blows up without telling us anything new -- that regime is noise.
START, STOP = int(cfg.get("sweep_start")), int(cfg.get("sweep_stop"))
THRESHOLDS = [float(t) for t in cfg.get("thresholds")]
DATASETS = cfg.get("datasets")
CONTROL = cfg.get("control")
C = sd.COL


def contrast_series(passed_rates, rows, control_state, control):
    """One sample/control curve per acquisition; repeated concentrations stay separate."""
    if control_state != "with_control" or control not in passed_rates:
        return []
    roles = {row.get("name"): row.get("role") for row in (rows or [])}
    denominator = np.asarray(passed_rates[control], float)
    floor = denominator <= 0
    safe = np.maximum(denominator, 1e-9)
    out = []
    for name, values in passed_rates.items():
        if name == control or roles.get(name, "sample") == "control":
            continue
        out.append((name, (np.asarray(values, float) / safe).tolist(), floor.copy()))
    return out


def psf_working_thresholds(datasets, thresholds, cfg_dict=None):
    """Nearest swept threshold to each dataset's configured working k."""
    return {ds: min(thresholds,
                    key=lambda value: abs(value - cfg.k_for_dataset(ds, cfg_dict)))
            for ds in datasets}


def main():
    os.makedirs(OUT, exist_ok=True)
    store.warn_legacy(OUT)
    rates, passed, kept = {}, {}, {}
    for ds in DATASETS:
        print(f"\n=== {ds}  frames {START}-{STOP} ===", flush=True)
        movie = store.movie_id(ds)
        checkpoint_key = cfg.fingerprint("step2", movie=movie)
        rates[ds], passed[ds] = [], []
        # one movie read for the whole sweep, like s1's th_all loop
        results = safi_run.run_multi(ds, THRESHOLDS, START, STOP,
                                     checkpoint_key=checkpoint_key,
                                     checkpoint_root=OUT)
        for k in THRESHOLDS:
            ev, info = results[float(k)]
            keep = sd.apply_filter(ev)
            rates[ds].append(info["raw_candidates"] / info["frames"])
            passed[ds].append(keep.sum() / info["frames"])
            kept[(ds, k)] = ev[keep]
            done = DATASETS.index(ds) * len(THRESHOLDS) + THRESHOLDS.index(k) + 1
            safi_progress.emit(done, len(DATASETS) * len(THRESHOLDS),
                               "数据集×阈值", f"{ds} k={k:g}")
            if keep.sum() > 20:
                g = ev[keep]
                print(f"          sigma_x {np.median(g[:, C['sigma_x_nm']]):5.0f} nm | "
                      f"err_x {np.median(g[:, C['err_x_nm']]):5.0f} nm | "
                      f"int {np.median(g[:, C['intensity']]):7.0f} | "
                      f"snr {np.median(g[:, C['snr']]):4.1f} | "
                      f"ring {np.median(g[:, C['ring_ratio']]):4.2f}", flush=True)
        arrays = {"columns": np.array(sd.COLUMNS),
                  "thresholds": np.array(THRESHOLDS),
                  "raw_rate": np.array(rates[ds]),
                  "pass_rate": np.array(passed[ds])}
        # :g so k=7.0 lands in "th7", matching the names step3 writes
        arrays.update({f"th{k:g}": kept[(ds, k)] for k in THRESHOLDS})
        p = store.save("step2", f"sweep_{ds}", arrays, movie=movie,
                       columns=sd.COLUMNS, dataset=ds)
        print(f"  → {os.path.basename(p)}")

    # --- summary figure -----------------------------------------------------
    # styles cycle: the dataset list is user-editable and need not be a pair
    styles = ["o-", "s--", "^:", "d-."]
    cols = ["tab:blue", "tab:orange", "tab:green", "tab:red"]

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    for i, ds in enumerate(DATASETS):
        style = styles[i % len(styles)]
        ax[0].semilogy(THRESHOLDS, np.maximum(rates[ds], 1e-3), style,
                       label=f"{ds} (raw)")
        ax[0].semilogy(THRESHOLDS, np.maximum(passed[ds], 1e-3), style,
                       alpha=.5, label=f"{ds} (filtered)")
    ax[0].set_xlabel("threshold k   (frame mean + k x sigma)")
    ax[0].set_ylabel("events per frame")
    ax[0].set_title("Detection rate collapses with k")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=.3)

    # the whole point of the sweep: pick k where signal and control separate
    roles = [{"name": name, "role": "control" if name == CONTROL else "sample"}
             for name in DATASETS]
    contrasts = contrast_series(passed, roles, str(cfg.get("control_state")), CONTROL)
    if contrasts:
        for i, (name, ratio, lower) in enumerate(contrasts):
            ax[1].plot(THRESHOLDS, ratio, styles[i % len(styles)],
                       color=cols[i % len(cols)], label=f"{name}/{CONTROL}")
            if np.any(lower):
                print(f"  ★ {name}/{CONTROL}: 对照在部分阈值为 0，对应比值只是下界")
        ax[1].axhline(1, color="k", lw=.8, ls=":")
        ax[1].set_ylabel(f"sample / {CONTROL}")
        ax[1].legend(fontsize=8)
    else:
        reason = ("no control: contrast analysis skipped"
                  if str(cfg.get("control_state")) == "without_control"
                  else f"need control {CONTROL} in the dataset list")
        ax[1].text(.5, .5, reason,
                   ha="center", va="center", transform=ax[1].transAxes)
    ax[1].set_xlabel("threshold k")
    ax[1].set_title("Signal-to-control contrast")
    ax[1].grid(alpha=.3)

    # show the PSF widths at whichever swept k is closest to the operating one
    k_show = psf_working_thresholds(DATASETS, THRESHOLDS)
    for i, ds in enumerate(DATASETS):
        selected = k_show[ds]
        g = kept[(ds, selected)]
        if len(g):
            ax[2].hist(g[:, C["sigma_x_nm"]], bins=np.arange(80, 780, 25),
                       alpha=.55, color=cols[i % len(cols)],
                       label=f"{ds}, k={selected:g} (n={len(g)})")
    ax[2].set_xlabel("fitted sigma_x (nm)")
    ax[2].set_ylabel("events")
    unique_k = sorted(set(k_show.values()))
    ax[2].set_title(f"PSF width at k={unique_k[0]:g}" if len(unique_k) == 1
                    else "PSF width at each dataset's working k")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    figure = os.path.join(store.figure_dir("step2", OUT), "threshold_sweep.png")
    safi_figures.save_figure(fig, figure, dpi=125)
    print("\nwrote", figure)

    for ds in DATASETS:
        # :g not :d -- thresholds come from the config as floats, and a
        # non-integer k like 6.5 is perfectly legal
        print(f"\n{ds:12s} k:      " + "".join(f"{k:>9g}" for k in THRESHOLDS))
        print(f"{'':12s} raw/frm:" + "".join(f"{r:9.2f}" for r in rates[ds]))
        print(f"{'':12s} pass/fr:" + "".join(f"{r:9.3f}" for r in passed[ds]))


if __name__ == "__main__":
    try:
        main()
    except (store.MissingProduct, store.MissingMovie) as e:
        store.report(e)
        sys.exit(2)
