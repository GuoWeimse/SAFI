"""Temporal and distance-dependent burst cross-correlation (step 9)."""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safi_config as cfg
import safi_figures
import safi_progress
import safi_store as store
import safi_traj as st


def load_step4(dataset, table):
    """Resolve exactly the step-4 product used by this frozen particle table."""
    k = cfg.k_for_dataset(dataset)
    return store.load("step4", f"bursts_{dataset}_th{k:g}",
                      extra_upstream={"particle_master": table["hash"]},
                      movie=store.movie_id(dataset), dataset=dataset)


def analyse_step4(product, table, *, exp_time, pixel_nm, time_bin_s=5.,
                  max_dt_s=45., distance_bin_um=1., shuffles=200,
                  bootstrap=1000, seed=0, min_events=20):
    """Turn an accepted step-4 burst table into a reproducible step-9 result."""
    bursts = np.asarray(product["bursts"], float)
    centres = np.asarray(product["centres"], float)
    ids = np.asarray(product["particle_ids"], int)
    if len(centres) != len(ids):
        raise ValueError("step4 particle centres and IDs have different lengths")
    master_ids = np.asarray(table["ids"], int)
    master_centres = np.asarray(table["centres"], float)
    locations = {int(pid): master_centres[i] for i, pid in enumerate(master_ids)}
    if any(int(pid) not in locations for pid in ids):
        raise ValueError("step4 particle IDs are absent from the frozen particle master")
    owner = st.assign_to_particles(bursts[:, 2], bursts[:, 3],
                                   centres[:, ::-1] * float(pixel_nm),
                                   float(cfg.get("particle_nm"))) if len(bursts) else np.empty(0, int)
    series, starts_all, waits_all, offsets = [], [], [], [0]
    for i, pid in enumerate(ids):
        selected = bursts[owner == i]
        order = np.argsort(selected[:, 0], kind="stable") if len(selected) else np.empty(0, int)
        selected = selected[order]
        starts = selected[:, 0] * float(exp_time)
        _, waits, _ = st.burst_intervals(selected[:, 0], selected[:, 1], exp_time)
        series.append({"particle": int(pid), "starts": starts, "waits": waits})
        starts_all.extend(starts[:len(waits)])
        waits_all.extend(waits)
        offsets.append(len(starts_all))
    coordinates = np.array([locations[int(pid)][::-1] for pid in ids], float)
    # The frozen master is stored row/column in pixels; numerical core bins um.
    coordinates *= float(pixel_nm) / 1000.
    result = st.interparticle_crosscorr(
        series, coordinates, time_bin_s=time_bin_s, max_dt_s=max_dt_s,
        distance_bin=distance_bin_um, shuffles=shuffles, bootstrap=bootstrap,
        seed=seed, min_events=min_events, frame_period_s=exp_time)
    result.update({"status": "ok" if result["ok"] else "insufficient_data",
                   "particle_ids": ids, "coordinates_um": coordinates,
                   "series_offsets": np.asarray(offsets, int),
                   "series_start_s": np.asarray(starts_all, float),
                   "series_wait_s": np.asarray(waits_all, float),
                   "duration_s": float(product["duration"])})
    return result


def payload(result):
    """NPZ-safe raw and binned arrays; omit unavailable curves on insufficiency."""
    out = {"status": np.array(result["status"]),
           "reason": np.array(result.get("reason", "")),
           "additional_frames": np.array(result["additional_frames"]),
           "n_particles": np.array(result["n_particles"]),
           "n_eligible_particles": np.array(result["n_eligible_particles"]),
           "particle_ids": result["particle_ids"],
           "coordinates_um": result["coordinates_um"],
           "event_count_per_particle": result["event_count_per_particle"],
           "series_offsets": result["series_offsets"],
           "series_start_s": result["series_start_s"],
           "series_wait_s": result["series_wait_s"],
           "duration_s": np.array(result["duration_s"]),
           "rng_seed": np.array(result["rng_seed"]),
           "shuffle_count": np.array(result["shuffle_count"]),
           "bootstrap_count": np.array(result["bootstrap_count"]),
           "temporal_edges": result["temporal_edges"],
           "temporal_usable_pair_count": result["temporal_usable_pair_count"],
           "temporal_event_pair_count": result["temporal_event_pair_count"],
           "distance_edges": result["distance_edges"],
           "distance_usable_pair_count": result["distance_usable_pair_count"],
           "distance_event_pair_count": result["distance_event_pair_count"]}
    for key in ("temporal_count", "temporal_pair_count",
                "temporal_corr", "temporal_null", "temporal_ci_lo", "temporal_ci_hi",
                "pair_distance", "pair_corr", "distance_edges", "distance_pair_count",
                "distance_event_count", "distance_corr", "distance_null",
                "distance_ci_lo", "distance_ci_hi"):
        if result["ok"] and key in result:
            out[key] = result[key]
    return out


def plot(result, path):
    """Only plot statistically supported curves; callers guard ``result['ok']``."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, prefix, xlabel in ((axes[0], "temporal", "delay to later burst (s)"),
                               (axes[1], "distance", "particle separation (µm)")):
        edges = result[f"{prefix}_edges"]
        centres = (edges[:-1] + edges[1:]) / 2
        corr = result[f"{prefix}_corr"]
        null = result[f"{prefix}_null"]
        valid = np.isfinite(corr)
        if valid.any():
            lo = np.array([np.percentile(null[np.isfinite(null[:, i]), i], 2.5)
                           if np.isfinite(null[:, i]).any() else np.nan
                           for i in range(len(centres))])
            hi = np.array([np.percentile(null[np.isfinite(null[:, i]), i], 97.5)
                           if np.isfinite(null[:, i]).any() else np.nan
                           for i in range(len(centres))])
            ax.fill_between(centres, lo, hi, color="#999", alpha=.25,
                            label="within-particle shuffle 95%")
            ax.plot(centres, corr, "o-", color="#1565c0", label="observed")
            ax.errorbar(centres, corr,
                        yerr=[corr - result[f"{prefix}_ci_lo"], result[f"{prefix}_ci_hi"] - corr],
                        fmt="none", ecolor="#1565c0", capsize=2,
                        label="pair-bootstrap 95%")
        else:
            ax.text(.5, .5, "not enough non-degenerate\nparticle-pair samples",
                    ha="center", va="center", transform=ax.transAxes, color="#777")
        ax.axhline(0, color="black", lw=.7, ls=":")
        ax.set(xlabel=xlabel, ylabel="waiting-time Pearson r",
               title=("temporal inter-particle correlation" if prefix == "temporal"
                      else "distance-dependent pair correlation"))
        ax.grid(alpha=.25)
        ax.legend(fontsize=7)
    fig.tight_layout()
    safi_figures.save_figure(fig, path, dpi=120)
    plt.close(fig)


def main():
    out = cfg.out_dir()
    os.makedirs(out, exist_ok=True)
    store.warn_legacy(out)
    table = store.particle_table()
    if (table["centres"] is None or not table["hash"]
            or table.get("source") != "master"):
        print("步骤 5b（交叉相关）需要冻结的颗粒主表；先运行步骤 3（配准与固定颗粒），"
              "在「颗粒与配准」页点「编辑…」并「冻结为主表」，再重跑步骤 4（动力学）。")
        return 2
    options = {"exp_time": float(cfg.get("exp_time")), "pixel_nm": float(cfg.get("pixel_nm")),
               "time_bin_s": cfg.get("corr_time_bin_s"), "max_dt_s": cfg.get("corr_max_dt_s"),
               "distance_bin_um": cfg.get("corr_distance_bin_um"),
               "shuffles": cfg.get("corr_shuffles"), "bootstrap": cfg.get("corr_bootstrap"),
               "seed": cfg.get("corr_random_seed"), "min_events": cfg.get("corr_min_events")}
    for number, dataset in enumerate(cfg.get("datasets") or [], 1):
        z, _ = load_step4(dataset, table)
        with z:
            # each dataset's own exposure (D-052)
            result = analyse_step4(z, table, **dict(
                options, exp_time=cfg.exp_time_for(dataset)))
        k = cfg.k_for_dataset(dataset)
        saved = store.save("step9", f"crosscorr_{dataset}_th{k:g}", payload(result),
                           extra_upstream={"particle_master": table["hash"]},
                           movie=store.movie_id(dataset), dataset=dataset, k=k)
        print(f"\n=== {dataset} ===\n  {result['status']}: {result['reason'] or 'cross-correlation saved'}")
        print(f"  {result['n_eligible_particles']}/{result['n_particles']} particles reach the waiting-time guard")
        print(f"  → {os.path.basename(saved)}")
        if result["ok"]:
            # named like the product: the output folder is flat, and one name
            # for every dataset kept only the last one's figure (D-049)
            plot(result, os.path.join(store.figure_dir("step9", out, dataset),
                                      f"crosscorr_{dataset}_th{k:g}.png"))
        else:
            print(f"  no figure: estimated additional frames {result['additional_frames']}")
        safi_progress.emit(number, len(cfg.get("datasets") or []), "dataset", dataset)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main() or 0)
    except (store.MissingProduct, store.MissingMovie) as exc:
        store.report(exc)
        sys.exit(2)
