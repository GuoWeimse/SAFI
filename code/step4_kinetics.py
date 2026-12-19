"""Burst kinetics from the event catalogue.

Rather than thresholding intensity traces, this links detected events across
consecutive frames the way resid_time.m does -- two events in adjacent frames
within Delta of each other are the same molecule -- and reads the residence time
off the chain length. That avoids a per-trajectory intensity threshold entirely,
which matters here: an adaptively chosen threshold silently equalises the
substrate and control rates, because it keeps lowering itself until it finds
events, and noise always obliges.

Waiting times come from the gaps between bursts assigned to the same particle.
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safi_detect as sd
import safi_laser as sl
import safi_traj as st
import safi_config as cfg
import safi_store as store
import safi_progress
import safi_figures

OUT = cfg.out_dir()
EXP_TIME = float(cfg.get("exp_time"))
DELTA_NM = float(cfg.get("delta_nm"))        # same-molecule radius
PARTICLE_NM = float(cfg.get("particle_nm"))  # particle assignment radius
DATASETS = cfg.get("datasets")
# Particle picking: read from config, never hardcoded. Steps 4 and 5 and the
# panel's editor must agree, or the centres you preview are not the centres
# that get analysed.
PICK_PCT = float(cfg.get("particle_pick_percentile"))
PICK_SEP = int(cfg.get("particle_min_sep_px"))
PICK_MIN = int(cfg.get("particle_min_count"))
C = sd.COL


def link_bursts(events, delta_nm=DELTA_NM, passed=None):
    """Thin adapter: pull the columns and hand them to the kinetics core.

    The algorithm lives in safi_traj so it can be unit-tested on three-line
    cases instead of hand-built 21-column arrays. See test_kinetics.py.

    Returns the legacy array layout [frame_start, n_frames, x, y, intensity]
    plus the per-burst filter status.
    """
    if len(events) == 0:
        return np.empty((0, 5)), np.empty(0, bool), np.empty(0, int)
    b = st.link_bursts(events[:, C["frame"]], events[:, C["x_nm"]],
                       events[:, C["y_nm"]], events[:, C["intensity"]],
                       delta_nm, passed)
    arr = np.column_stack([b["frame_start"], b["n_frames"], b["x_nm"],
                           b["y_nm"], b["intensity_sum"]]).astype(float)
    return arr, b["first_pass"], b["n_pass"]


def assign_to_particles(bursts, centres_nm, radius_nm=PARTICLE_NM):
    """Index of the nearest particle within radius, or -1."""
    if len(bursts) == 0:
        return np.full(len(bursts), -1, int)
    return st.assign_to_particles(bursts[:, 2], bursts[:, 3], centres_nm,
                                  radius_nm)


def analyse(ds, table):
    """Statistics for one dataset.

    ``table`` is the particle list resolved once for the whole run (see
    ``safi_store.particle_table``). One list for every dataset is the whole
    point: letting each pick its own hot spots looks reasonable and is badly
    misleading, because the control map is far sparser, so its "top" particles
    are its most active ones and the per-particle rates come out equal no
    matter what the real contrast is.
    """
    k = cfg.k_for_dataset(ds)
    movie = store.movie_id(ds)
    z, _ = store.load("step3", f"events_{ds}_th{k:g}", movie=movie,
                      dataset=ds)
    with z:
        density = z["density"]
        n_frames = int(z["frames"])
        # link over every fitted detection, then let the first event's filter
        # status decide which bursts count -- the order iQ_ProtnCount_v9.m:219
        # uses, and the only one that does not chop a burst at a marginal
        # middle frame. A catalogue without events_fitted cannot reach here any
        # more: it would be a pre-fingerprint product, which store.load refuses.
        ev, mask = z["events_fitted"], z["filter_pass"].astype(bool)
    exp_time = cfg.exp_time_for(ds)         # this movie's own (D-052)
    duration = n_frames * exp_time

    all_bursts, first_pass, n_pass = link_bursts(ev, passed=mask)
    bursts = all_bursts[first_pass]
    dwell = bursts[:, 1] * exp_time
    print(f"\n=== {ds} ===")
    print(f"  曝光 {exp_time * 1000:g} ms")
    print(f"  {len(ev)} 个拟合事件（{int(mask.sum())} 个过筛）"
          f" → {len(all_bursts)} 个 burst，其中首事件过筛的 {len(bursts)} 个"
          f"，覆盖 {duration:.0f} s")
    print(f"  burst_rate {st.burst_rate(len(bursts), duration):.3f} /s"
          f" across the whole field")
    # A control movie with no surviving burst is a result, not a failure: it is
    # the outcome the control exists to produce. Reducing over the empty array
    # used to raise (dwell.max()), which reported the cleanest possible negative
    # control as a crash. Report it as zero and carry on to save an empty
    # product, so the paired comparison still has something to read.
    if len(bursts) == 0:
        print("  没有 burst 通过筛选 —— 对照组出现这个结果是正常的，"
              "不是故障；本数据集将写出零速率的空产物")
    else:
        print(f"  residence time: median {np.median(dwell)*1000:.0f} ms, "
              f"mean {dwell.mean()*1000:.0f} ms, "
              f"max {dwell.max()*1000:.0f} ms")
        for n in (1, 2, 3):
            print(f"    {(bursts[:,1]==n).sum():6d} bursts lasting {n} frame(s) "
                  f"({100*(bursts[:,1]==n).mean():.1f}%)")
        print(f"    {(bursts[:,1]>=4).sum():6d} bursts lasting >=4 frames "
              f"({100*(bursts[:,1]>=4).mean():.1f}%)")

    if table["centres"] is None:
        # an all-zero density map has no positive pixels, and np.percentile over
        # the empty selection raises IndexError -- the same empty-control case
        # the burst statistics above have to survive
        posd = density[density > 0]
        thr = (max(PICK_MIN, int(np.percentile(posd, PICK_PCT)))
               if posd.size else PICK_MIN)
        centres = st.pick_particles(density, min_count=thr, min_sep=PICK_SEP,
                                    max_particles=int(cfg.get("n_particles")))
        pids = np.arange(len(centres))
        # each dataset picked its own: the same id is not the same particle in
        # another dataset (D-064, recorded below)
        master_hash, shift_used = "", np.zeros(2)
    else:
        # the registration maps the reference field onto this dataset's; the
        # reference itself is registered to itself, so its entry is (0, 0)
        if ds not in table["registration"]:
            raise store.MissingProduct(
                f"固定颗粒表缺少数据集 {ds!r} 的配准。\n"
                "  不能按零位移继续：这会把 burst 分给错误的物理颗粒。\n"
                "  请确认每个浓度都有 1c 结果，再用当前全部浓度重跑步骤 3（配准与固定颗粒）。\n"
                "  用的是冻结主表时还要重新冻结：在「颗粒与配准」页清空「主表文件」，"
                "再点「编辑…」冻结——旧主表里的配准不会跟着更新。")
        shift = np.array(table["registration"][ds][:2], float)
        master_hash, shift_used = str(table.get("hash") or ""), shift
        centres = table["centres"] - shift
        pids = np.asarray(table["ids"], int)
        print(f"  共用颗粒，本片移回参考视场的配准平移 "
              f"({shift[0]:g}, {shift[1]:g})")
    centres_nm = centres[:, ::-1] * sd.PIXEL_NM      # (row,col) -> (x,y) in nm
    owner = assign_to_particles(bursts, centres_nm)
    burst_count_all = np.bincount(owner[owner >= 0], minlength=len(centres))
    burst_rate_all = burst_count_all.astype(float) / duration
    pct = f"{100*(owner>=0).mean():.0f}%" if len(owner) else "—"
    print(f"  {len(centres)} particles; "
          f"{(owner>=0).sum()}/{len(bursts)} bursts within {PARTICLE_NM:.0f} nm of one "
          f"({pct})")

    # How much more often bursts land near a real particle than near a random
    # one. The hit fraction above cannot answer the question on its own: 1% of
    # bursts within 300 nm sounds low, but if random points score 0.03% then the
    # events are strongly localised on the particles. This is the measurement
    # that separates "the control is weak catalysis" from "the control is
    # non-specific false signal", so it belongs next to the rate, not in a
    # one-off script -- it was in the original analysis, then got lost.
    enrich = st.spatial_enrichment(
        bursts[:, 2], bursts[:, 3], centres_nm, PARTICLE_NM,
        density.shape, sd.PIXEL_NM, min_sep_px=PICK_SEP,
        n_draws=int(cfg.get("enrich_draws")), seed=int(cfg.get("enrich_seed")))
    if enrich["ok"]:
        lo, hi = enrich["enrichment_lo"], enrich["enrichment_hi"]
        print(f"    相对随机颗粒位置富集 {enrich['enrichment']:.1f}x "
              f"[{lo:.1f}, {hi:.1f}]（随机位置 5–95% 包络）  "
              f"（观测 {100*enrich['observed']:.2f}% vs 随机中位 "
              f"{100*enrich['null_median']:.2f}%，随机化 p="
              f"{enrich['randomization_p']:.3g}，{enrich['n_draws']} 次抽样）")
        if enrich["draws_short"]:
            print(f"    ⚠ {enrich['draws_short']} 次抽样未能布满 {len(centres)} 个点，"
                  f"随机对照的密度偏低，富集被高估")
    else:
        print(f"    富集未计算：{enrich['reason']}")

    # [particle, n_bursts, burst_rate, mean_tau_on, mean_tau_off]
    # column 0 is the particle *id*, not its position in the list: with a frozen
    # master the ids are the stable names the editor assigned, and a figure that
    # cites particle 17 must keep meaning the same object after an edit
    per_particle, waits, s2s_all, rows = [], [], [], []
    for i in range(len(centres)):
        m = owner == i
        if m.sum() < 3:
            continue
        # tau_off is end-to-start, not start-to-start -- the previous inline
        # np.diff(start_frames) computed the latter and reported it as the
        # waiting time, which overstates it by one burst's tau_on
        tau_on, tau_off, s2s = st.burst_intervals(bursts[m, 0], bursts[m, 1],
                                                  exp_time)
        per_particle.append([pids[i], m.sum(),
                             st.burst_rate(int(m.sum()), duration),
                             tau_on.mean(),
                             tau_off.mean() if len(tau_off) else np.nan])
        rows.append(i)
        waits.append(tau_off)
        s2s_all.append(s2s)
    pp = np.array(per_particle) if per_particle else np.empty((0, 5))
    pos = np.array(rows, int)
    allgaps = np.concatenate(waits) if waits else np.empty(0)
    all_s2s = np.concatenate(s2s_all) if s2s_all else np.empty(0)
    # the names travel with the table; the illumination branch below appends two
    # columns, and a saved header that stops at five silently mislabels them
    pp_cols = ["particle", "n_bursts", "burst_rate", "mean_tau_on",
               "mean_tau_off"]

    # divide the turnover rate by the local excitation: a particle at the edge
    # of the laser spot fires less often for optical reasons, not chemical ones
    if cfg.get("use_illum_norm") and len(pp):
        # the declared conditional edge step1 -> step4: with the correction on,
        # the illumination map is a real input and is resolved by fingerprint
        # like any other upstream, so a survey from a different run cannot be
        # picked up by accident
        z2, _ = store.load("step1", f"survey_{ds}", movie=movie,
                           dataset=ds)
        with z2:
            rel = z2["laser_rel"]
        corr, factor, keep = sl.correct_rates(
            pp[:, 2], centres[pos, 0], centres[pos, 1], rel,
            float(cfg.get("illum_min_rel")))
        print(f"  光照归一: 相对光强 {factor.min():.2f}~{factor.max():.2f}，"
              f"速率中位数 {np.median(pp[:,2]):.4f} -> "
              f"{np.median(corr[keep]):.4f} /s，"
              f"{(~keep).sum()}/{len(keep)} 颗粒因太暗被剔除")
        # the corrected value takes over column 2 so the summary, the histogram
        # and the saved table all report the same number the log just announced;
        # the raw rate is kept alongside it
        pp = np.column_stack([pp, pp[:, 2], factor])
        pp[:, 2] = corr
        pp = pp[keep]
        pp_cols += ["burst_rate_raw", "illum_factor"]

    if len(pp):
        print(f"  {len(pp)} particles with >=3 bursts")
        print(f"    turnover rate  median {np.median(pp[:,2]):.4f} /s")
        print(f"    <tau_on>       median {np.median(pp[:,3])*1000:.0f} ms")
        print(f"    <tau_off>      median {np.median(pp[:,4]):.2f} s")
    path = store.save(
        "step4", f"bursts_{ds}_th{k:g}",
        {"bursts": bursts, "per_particle": pp,
         "per_particle_columns": np.array(pp_cols),
         "tau_off": allgaps, "start_to_start": all_s2s,
         # every burst, including those whose first event was filtered out, so a
         # different burst-acceptance rule can be tried without re-running step 3
         "all_bursts": all_bursts, "first_pass": first_pass, "n_pass": n_pass,
         "centres": centres, "particle_ids": pids, "duration": duration,
         # Aligned to particle_ids and deliberately includes zero-event
         # particles.  Dropping zeros would bias paired comparisons upward.
         "burst_count_all": burst_count_all,
         "burst_rate_all": burst_rate_all,
         "particle_source": np.array(table["source"]),
         # which master the ids belong to and how this field was moved onto
         # it (D-064): a browser follows one id across datasets only when the
         # master is the same; "" = particles picked per dataset
         "particle_master_hash": np.array(master_hash),
         "registration_shift": np.asarray(shift_used, float),
         # stored as its own dict rather than flattened into scalars: the
         # "not computed, and here is why" case has to survive the round trip,
         # otherwise a missing enrichment reads as an enrichment of zero
         "enrichment": np.array(enrich, dtype=object)},
        extra_upstream={"particle_master": table["hash"]}, movie=movie,
        columns=pp_cols, dataset=ds, k=k)
    print(f"  → {os.path.basename(path)}")

    # The MATLAB side of the particle kinetics. Both ends run this analysis, so
    # the group's chain has to be able to start from Python's particles and
    # Python's per-particle events: Pick_par for s3_Pick_par_events / s4_K_fit,
    # Pick_par_events for Autocorr_on_off_time, and the duration CSV for
    # Cross-correlation's readmatrix.
    product_dir = os.path.dirname(path)
    try:
        import safi_matlab_export as mex
        if not os.path.isdir(product_dir):
            # store.save is stubbed (a test) or the product did not land --
            # the bridge belongs beside a real product, not at a path that
            # only exists as a string
            raise FileNotFoundError(product_dir)
        bridge = os.path.join(product_dir, f"bursts_{ds}_th{k:g}_MATLAB")
        mex.export_pick_par(bridge, centres, pixel_nm=sd.PIXEL_NM)
        blocks = mex.bursts_to_pick_par_rows(
            bursts, owner, len(centres), start=0, exp_time=exp_time)
        mex.export_pick_par_events(bridge, [blocks])
        mex.export_particle_durations_csv(
            os.path.join(bridge, "particle_durations.csv"),
            [block[:, 17] for block in blocks])
        print(f"  → MATLAB 颗粒动力学桥接：{os.path.basename(bridge)}")
    except FileNotFoundError:
        pass                          # no product directory: nothing to sit beside
    except Exception as exc:                          # noqa: BLE001
        # a bridge failure must not throw away the Python product just saved
        print(f"  ⚠ MATLAB 桥接导出失败（Python 产物已保存）：{exc}")

    return {"bursts": bursts, "pp": pp, "waits": allgaps, "duration": duration,
            "density": density, "centres": centres, "particle_ids": pids,
            "burst_count_all": burst_count_all,
            "burst_rate_all": burst_rate_all}


def main():
    os.makedirs(OUT, exist_ok=True)
    store.warn_legacy(OUT)
    # One particle list for the whole run: a frozen master if there is one,
    # otherwise step 5's shared pick, otherwise each dataset's own hot spots.
    # Its content hash is what step 4's fingerprint carries as
    # extra_upstream["particle_master"], so which of the three was used is part
    # of the product's identity rather than a silent difference.
    table = store.particle_table()

    res = {}
    for i, ds in enumerate(DATASETS, 1):
        res[ds] = analyse(ds, table)
        safi_progress.emit(i, len(DATASETS), "数据集", ds)

    if str(cfg.get("control_state")) == "without_control":
        print("\n★ 无零浓度对照：以下 burst_rate 是绝对动力学；"
              "不执行样品/对照配对检验。")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    colours = plt.cm.tab10(np.linspace(0, 1, max(1, len(DATASETS))))
    for ds, col in zip(DATASETS, colours):
        b = res[ds]["bursts"]
        n = np.arange(1, 9)
        frac = [(b[:, 1] == i).mean() for i in n]
        ax[0].semilogy(n * cfg.exp_time_for(ds) * 1000, np.maximum(frac, 1e-5), "o-",
                       color=col, label=ds)
    ax[0].set_xlabel("residence time (ms)")
    ax[0].set_ylabel("fraction of bursts")
    ax[0].set_title("burst duration")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=.3)

    for ds, col in zip(DATASETS, colours):
        w = res[ds]["waits"]
        if len(w) > 20:
            hi = np.percentile(w, 97)
            ax[1].hist(w[w <= hi], bins=35, density=True, alpha=.55, color=col,
                       label=f"{ds} (median {np.median(w):.1f} s)")
    ax[1].set_xlabel("waiting time between bursts (s)")
    ax[1].set_ylabel("density")
    ax[1].set_title("off-time distribution")
    # an empty panel is normal on a short frame range: no particle collected
    # enough bursts to have gaps. Say so instead of drawing an empty legend.
    if ax[1].get_legend_handles_labels()[0]:
        ax[1].legend(fontsize=8)
    else:
        ax[1].text(.5, .5, "no particle collected enough bursts\n"
                           "widen the frame range", ha="center", va="center",
                   transform=ax[1].transAxes, color="#888")

    for ds, col in zip(DATASETS, colours):
        pp = res[ds]["pp"]
        if len(pp):
            ax[2].hist(pp[:, 2], bins=25, alpha=.55, color=col,
                       label=f"{ds} (n={len(pp)})")
    ax[2].set_xlabel("per-particle turnover rate (1/s)")
    ax[2].set_ylabel("particles")
    ax[2].set_title("turnover rate")
    if ax[2].get_legend_handles_labels()[0]:
        ax[2].legend(fontsize=8)
    else:
        ax[2].text(.5, .5, "no particle with >=3 bursts", ha="center",
                   va="center", transform=ax[2].transAxes, color="#888")
    fig.tight_layout()
    safi_figures.save_figure(
        fig, os.path.join(store.figure_dir("step4", OUT), "kinetics.png"),
        dpi=120)

    sig, ctl = cfg.get("signal"), cfg.get("control")
    if str(cfg.get("control_state")) == "without_control":
        return
    if sig not in res or ctl not in res:
        print(f"\n跳过对比：样品组 {sig} 或对照组 {ctl} 不在数据集列表里")
        return
    a, b = res[sig], res[ctl]
    exp_sig, exp_ctl = cfg.exp_time_for(sig), cfg.exp_time_for(ctl)
    if exp_sig != exp_ctl:
        # the operator's call: remind, convert each with its own (D-052)
        print(f"\n⚠ 样品 {sig} 曝光 {exp_sig * 1000:g} ms，对照 {ctl} 曝光 "
              f"{exp_ctl * 1000:g} ms：/s 速率与时间已各自换算；但曝光不同时每帧信号和"
              "能检出的最短事件都不同，下面的对比只能参考。逐颗粒配对检验比的是 burst "
              f"次数，两组时长分别是 {a['duration']:.0f} s 和 {b['duration']:.0f} s")
    ra, rb = len(a["bursts"]) / a["duration"], len(b["bursts"]) / b["duration"]
    print(f"\nfield burst rate: {sig} {ra:.3f} /s vs {ctl} {rb:.3f} /s "
          f"({ra/max(rb, 1e-9):.1f}x)")
    if len(a["waits"]) > 20 and len(b["waits"]) > 20:
        print(f"median waiting time: {sig} {np.median(a['waits']):.2f} s "
              f"vs {ctl} {np.median(b['waits']):.2f} s")

    # Primary paired endpoint: linked-localisation burst counts for every
    # frozen particle, including zeros.  trace_rate in step 5 remains QC only.
    ids = np.intersect1d(a["particle_ids"], b["particle_ids"])
    ia = {int(v): i for i, v in enumerate(a["particle_ids"])}
    ib = {int(v): i for i, v in enumerate(b["particle_ids"])}
    ca = np.array([a["burst_count_all"][ia[int(v)]] for v in ids], int)
    cb = np.array([b["burst_count_all"][ib[int(v)]] for v in ids], int)
    if len(ids) and np.any(ca != cb):
        _, p = stats.wilcoxon(ca, cb)
    else:
        p = 1.0
    print(f"paired burst counts: {sig} median {np.median(ca) if len(ca) else np.nan:g} "
          f"vs {ctl} {np.median(cb) if len(cb) else np.nan:g}; "
          f"higher/equal/lower {(ca > cb).sum()}/{(ca == cb).sum()}/"
          f"{(ca < cb).sum()}, Wilcoxon p={p:.3g} (n={len(ids)})")
    manual = {
        "control_movie": cfg.content_proxy(store.movie_id(ctl)),
        "signal_step4": cfg.fingerprint(
            "step4", {"particle_master": table["hash"]}, movie=store.movie_id(sig)),
        "control_step4": cfg.fingerprint(
            "step4", {"particle_master": table["hash"]}, movie=store.movie_id(ctl)),
    }
    pair_path = store.save(
        "step4", "paired_burst",
        {"particle_ids": ids, "burst_count_signal": ca,
         "burst_count_control": cb,
         "duration_signal": np.array(a["duration"]),
         "duration_control": np.array(b["duration"]),
         "wilcoxon_p": np.array(p),
         "signal": np.array(sig), "control": np.array(ctl)},
        extra_upstream={"particle_master": table["hash"]},
        movie=store.movie_id(sig), manual=manual)
    print(f"  -> {os.path.basename(pair_path)}")


if __name__ == "__main__":
    try:
        main()
    except (store.MissingProduct, store.MissingMovie) as e:
        store.report(e)
        sys.exit(2)
