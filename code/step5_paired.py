"""Register every concentration to one reference field and pick particles once.

The stored shift is the sub-pixel translation applied to a dataset image to
align it with the reference. Consequently, coordinates in that dataset are
``reference_centres - shift``. Step 4 and the frozen particle table use this
same convention.
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage, stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safi_io as sio
import safi_detect as sd
import safi_traj as st
import safi_config as cfg
import safi_drift as drift
import safi_store as store
import safi_progress
import safi_figures

OUT = cfg.out_dir()
EXP_TIME = float(cfg.get("exp_time"))
MASK_SZ = int(cfg.get("mask_sz"))
BKG_BACK, BKG_FWD = int(cfg.get("bkg_back")), int(cfg.get("bkg_fwd"))
BKG_MODE, BKG_REF_N = str(cfg.get("bkg_mode")), int(cfg.get("bkg_ref_n"))
SIGNAL, CONTROL = cfg.get("signal"), cfg.get("control")
DATASETS = list(cfg.get("datasets") or [])
CONTROL_STATE = str(cfg.get("control_state") or "with_control")
HAS_CONTROL = CONTROL_STATE == "with_control" and bool(CONTROL)
# The dataset whose event-density map defines the particles; every other movie
# registers onto it. The frozen spec is explicit that this must be chosen, not
# guessed ("GUI 必须显式选择，空值不可运行 step5 ... 不暗中按列表顺序猜测"),
# and until 2026-08-07 this module never read the key at all -- it silently used
# SIGNAL, which is exactly the guess the spec forbids. See check_reference().
REFERENCE = str(cfg.get("reference_dataset") or "")
# Particle picking: read from config, never hardcoded -- steps 4 and 5 and the
# panel's editor must agree, or the centres you preview are not the ones
# analysed. STEP_INPUTS already lists these as step 5's dependencies; before
# this they were declared and then ignored, which is worse than not declaring.
PICK_PCT = float(cfg.get("particle_pick_percentile"))
PICK_SEP = int(cfg.get("particle_min_sep_px"))
PICK_MIN = int(cfg.get("particle_min_count"))
TRACE_SCALE = float(cfg.get("trace_threshold_scale"))
TRACE_MIN_ON = int(cfg.get("trace_min_on"))
MIN_CORR = float(cfg.get("registration_min_corr"))
REGISTRATION_SAMPLES = 256
C = sd.COL


class RegistrationError(ValueError):
    """One dataset cannot be registered safely to the chosen reference."""


def stabilised_projection(frames, frame_drift):
    """Average raw frames after moving each into step 3's stable coordinates."""
    frames = np.asarray(frames)
    offsets = np.asarray(frame_drift, float)
    if frames.ndim != 3 or offsets.shape != (len(frames), 2):
        raise ValueError("frames and frame_drift must be (n,h,w) and (n,2)")
    if not len(frames) or not np.all(np.isfinite(offsets)):
        raise ValueError("registration projection needs finite sampled frames")
    total = np.zeros(frames.shape[1:], np.float64)
    for image, (dr, dc) in zip(frames, offsets):
        total += ndimage.shift(image.astype(float, copy=False), (-dr, -dc),
                               order=1, mode="nearest", prefilter=False)
    return total / len(frames)


def registration_projection(dataset, max_frames=REGISTRATION_SAMPLES):
    """Structural mean in the same drift-stable coordinates as step 3 events."""
    k = cfg.k_for_dataset(dataset)
    z, _ = store.load("step3", f"events_{dataset}_th{k:g}",
                      movie=store.movie_id(dataset), dataset=dataset)
    with z:
        start, stop = int(z["start"]), int(z["stop"])
        saved_drift = np.asarray(z["drift"], float).copy()
    if stop <= start:
        raise ValueError(f"{dataset} has an empty 1c frame range")
    if len(saved_drift) and saved_drift.shape != (stop - start, 2):
        raise ValueError(f"{dataset} drift length does not match the 1c frame range")
    if cfg.get("use_drift") and not len(saved_drift):
        raise ValueError(f"{dataset} 1c product has no saved drift; "
                         "run 1b, then rerun 1c")

    n = min(int(max_frames), stop - start)
    indices = np.unique(np.linspace(start, stop - 1, n, dtype=int))
    frames = sio.open_source(store.dataset_path(dataset)).read_indices(indices)
    offsets = (saved_drift[indices - start] if len(saved_drift)
               else np.zeros((len(indices), 2), float))
    return stabilised_projection(frames, offsets)


def registration_from_images(reference, moving, upsample=20):
    """Return the sub-pixel shift that aligns ``moving`` to ``reference``.

    Registration removes broad illumination before phase correlation. Absolute
    correlation is used for quality, so a fixed object may be bright in one
    concentration and dark in another. The projection averages many frames,
    so isolated frame noise is suppressed before this calculation.
    """
    def texture(image):
        image = np.asarray(image, float)
        highpass = image - ndimage.gaussian_filter(image, 4.0)
        return highpass

    a, b = texture(reference), texture(moving)
    # phase_shift reports how moving is displaced from reference; storage uses
    # the inverse: the shift applied to moving to bring it back to reference.
    align = -np.asarray(drift.phase_shift(a, b, upsample=upsample), float)
    moved = ndimage.shift(b, align, order=1, mode="constant", cval=0.0,
                          prefilter=False)
    valid = ndimage.shift(np.ones(b.shape, dtype=np.uint8), align, order=0,
                          mode="constant", cval=0, prefilter=False).astype(bool)
    if valid.sum() < 16:
        return tuple(float(x) for x in align), float("nan")
    corr = abs(float(np.corrcoef(a[valid], moved[valid])[0, 1]))
    return tuple(float(x) for x in align), corr


def registration_shift(a_name, b_name):
    """Sub-pixel (row, col) shift that maps dataset ``b`` onto ``a``."""
    return registration_from_images(registration_projection(a_name),
                                    registration_projection(b_name))


def register_datasets(reference, datasets, min_corr=MIN_CORR,
                      registration_fn=None):
    """Register every named dataset to ``reference`` or refuse the whole set."""
    registration_fn = registration_fn or registration_shift
    registration = {str(reference): [0.0, 0.0, 1.0]}
    for name in dict.fromkeys(str(x) for x in datasets):
        if name == reference:
            continue
        shift, corr = registration_fn(reference, name)
        print(f"registration: {name} -> {reference} shift "
              f"({shift[0]:.3f}, {shift[1]:.3f}), structural correlation {corr:.3f}")
        if not np.isfinite(corr) or corr < min_corr:
            raise RegistrationError(
                f"{name} → {reference} 的配准相关系数为 {corr:.3f}，低于 "
                f"registration_min_corr={min_corr:g}。这片可能不是同一视野，"
                "或背景/照明差异仍未去除；未生成颗粒主表。")
        registration[name] = [float(shift[0]), float(shift[1]), float(corr)]
    return registration


def rates_at(dataset, centres, start, stop, threshold_scale=TRACE_SCALE,
             frame_drift=None):
    """On-run count per second at each centre, from box-sum trajectories."""
    src = sio.open_source(store.dataset_path(dataset))    # folder or .npy
    if BKG_MODE == "insitu":
        if frame_drift is None:
            lo, hi = max(0, start - BKG_BACK), min(len(src), stop + BKG_FWD)
            raw = st.box_sums(src, None, centres, MASK_SZ, progress=3000,
                              lo=lo, hi=hi)
        else:
            # Step 3 stores drift only for its analysed interval.  Use that
            # measured interval and discard both temporal-background margins;
            # inventing drift outside it by endpoint extrapolation would make a
            # longer but scientifically weaker trace.
            raw = st.box_sums(src, None, centres, MASK_SZ, progress=3000,
                              lo=start, hi=stop, offsets=frame_drift)
        traces, _ = st.insitu_correct_traces(raw, BKG_BACK, BKG_FWD)
    elif BKG_MODE in ("first", "last", "none"):
        traces = st.box_sums(src, None, centres, MASK_SZ, progress=3000,
                             lo=start, hi=stop, offsets=frame_drift)
        if BKG_MODE != "none":
            lo, hi = sio.reference_range(len(src), BKG_MODE, BKG_REF_N)
            ref = sio.static_background(src, lo, hi)
            half = MASK_SZ // 2
            fixed = np.floor(np.asarray(centres, float) + 0.5).astype(int)
            ref_sum = np.array([
                ref[r-half:r+half+1, c-half:c+half+1].sum()
                for r, c in fixed
            ])
            traces = traces - ref_sum[None, :]
    else:
        raise ValueError(f"unsupported bkg_mode: {BKG_MODE!r}")

    noise = np.median(np.abs(traces - np.median(traces, axis=0)), axis=0) * 1.4826
    exp_time = cfg.exp_time_for(dataset)    # this movie's own (D-052)
    duration = len(traces) * exp_time
    rates, means_on = np.empty(len(centres)), np.full(len(centres), np.nan)
    # the raw on-run count, kept alongside the rate. The paired test must run on
    # this, not on the rate -- see the comment at the wilcoxon call.
    counts = np.empty(len(centres), dtype=np.int64)
    for j in range(len(centres)):
        on, off, _ = st.digitise(traces[:, j], threshold_scale * noise[j],
                                 min_on=TRACE_MIN_ON)
        counts[j] = len(on)
        rates[j] = len(on) / duration
        if len(on):
            means_on[j] = on.mean() * exp_time
    return rates, means_on, traces, noise, duration, counts


def load_frame_drift(dataset, start, stop):
    """Load the exact step-3 row/column drift aligned to ``[start, stop)``."""
    k = cfg.k_for_dataset(dataset)
    z, _ = store.load("step3", f"events_{dataset}_th{k:g}",
                      movie=store.movie_id(dataset), dataset=dataset)
    with z:
        saved_start, saved_stop = int(z["start"]), int(z["stop"])
        values = np.asarray(z["drift"], float).copy()
    if values.ndim != 2 or values.shape[1] != 2 or not len(values):
        raise ValueError(
            f"{dataset} 的 1c 产物没有逐帧漂移；请在「漂移校正」页勾选"
            "「启用漂移校正」，运行 1b 后重跑 1c")
    if len(values) != saved_stop - saved_start:
        raise ValueError(
            f"{dataset} 的漂移长度 {len(values)} 与 1c 产物帧范围 "
            f"[{saved_start}, {saved_stop}) 不一致")
    if start < saved_start or stop > saved_stop:
        raise ValueError(
            f"{dataset} 的漂移只覆盖 [{saved_start}, {saved_stop})，"
            f"配准与固定颗粒（步骤 3）请求 [{start}, {stop})")
    return values[start - saved_start:stop - saved_start]


def check_reference():
    """Validate reference_dataset. Returns an error string, or None if usable.

    Checked *before* any frame is read. The old behaviour wasted two minutes of
    I/O on both movies before anything could go wrong; a configuration error
    should cost a second, not a coffee.
    """
    names = list(DATASETS)
    if not REFERENCE:
        return ("未指定参考数据集（reference_dataset）。\n"
                "  颗粒是在参考数据集的事件密度图上挑的，其他影片配准到它。\n"
                f"  在面板「数据」页选中一行点「设为配准参考」，或在「颗粒与配准」页的"
                f"「参考数据集」里选一个；也可设 SAFI_REFERENCE_DATASET。\n"
                f"  当前数据集: {names}\n"
                "  不默认替你挑：挑哪一片当参考会改变整批颗粒，"
                "这个选择必须留痕。")
    if REFERENCE not in names:
        return (f"reference_dataset={REFERENCE!r} 不在 datasets 里。\n"
                f"  当前数据集: {names}")
    if HAS_CONTROL and REFERENCE == CONTROL:
        # Trap 2 in PROJECT.md: picking particles on the control means picking
        # its most active spots, which flattens the very difference being
        # measured. Not refused -- there are legitimate reasons -- but it must
        # never happen silently.
        print(f"  ★ 参考数据集就是对照组 {CONTROL}——颗粒会挑在对照组最活跃的点上，"
              f"这会抹平两组差异（见 PROJECT.md 第 5 节陷阱 2）")
    required = [SIGNAL] + ([CONTROL] if HAS_CONTROL else [])
    missing = [x for x in required if not x or x not in names]
    if missing:
        return f"样品/对照不在 datasets 中: {missing}；当前数据集: {names}"
    return None


def main():
    os.makedirs(OUT, exist_ok=True)
    err = check_reference()
    if err:
        print("\n" + "─" * 68)
        print("步骤 3（配准与固定颗粒）无法运行：" + err)
        print("─" * 68)
        return 2
    store.warn_legacy(OUT)
    try:
        registration = register_datasets(REFERENCE, DATASETS)
    except RegistrationError as e:
        print(f"  ★ {e}")
        return 2
    safi_progress.emit(1, 3, "阶段", "多浓度配准")

    reference_k = cfg.k_for_dataset(REFERENCE)
    z, _ = store.load("step3", f"events_{REFERENCE}_th{reference_k:g}",
                      movie=store.movie_id(REFERENCE), dataset=REFERENCE)
    with z:
        start, stop = int(z["start"]), int(z["stop"])
        density = z["density"]
    # empty selection -> np.percentile raises; see the same guard in step 4
    posd = density[density > 0]
    thr = (max(PICK_MIN, int(np.percentile(posd, PICK_PCT)))
           if posd.size else PICK_MIN)
    centres = st.pick_particles(density, min_count=thr, min_sep=PICK_SEP,
                                max_particles=250)   # 步骤 5 的上限，见面板标注
    # Keep only particles whose measurement box stays inside every registered
    # movie. One shared table means the admissible set is the intersection.
    edge = max(10, MASK_SZ // 2 + 1)
    ok = np.ones(len(centres), bool)
    for name in DATASETS:
        xy = centres - np.asarray(registration[name][:2], float)
        ok &= ((xy[:, 0] > edge) & (xy[:, 0] < density.shape[0] - edge)
               & (xy[:, 1] > edge) & (xy[:, 1] < density.shape[1] - edge))
    centres = centres[ok]
    if not len(centres):
        print("  ★ 配准后没有颗粒能在全部浓度中保留完整测量窗口，未生成主表")
        return 2
    safi_progress.emit(2, 3, "阶段", "固定颗粒草稿")
    print(f"{len(centres)} particles carried into all {len(DATASETS)} movies")

    # Registration and one fixed particle draft are useful with or without a
    # control. Paired traces are a separate QC branch, not a prerequisite for
    # absolute burst kinetics.
    if not HAS_CONTROL:
        manual = store.step5_manual()
        reference_movie = store.movie_id(REFERENCE)
        path = store.save(
            "step5", "paired_comparison",
            {"centres": centres,
             "registration_json": np.array(json.dumps(
                 registration, ensure_ascii=False, sort_keys=True)),
             "reference_dataset": np.array(REFERENCE),
             "has_control": np.array(False),
             "analysis_label": np.array("absolute_kinetics_no_zero_control")},
            movie=reference_movie, manual=manual)
        source_hash = cfg.fingerprint("step5", movie=reference_movie, manual=manual)
        draft = store.save_particle_draft(centres, source_hash, registration, out=OUT)
        print("  ★ 无零浓度对照：已跳过 trace_rate 配对与 Wilcoxon；"
              "后续 burst_rate 是绝对动力学。")
        print(f"wrote {os.path.basename(path)}")
        print(f"wrote {os.path.basename(draft)} (fixed particle ids 0..{len(centres)-1})")
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.imshow(np.log1p(density), cmap="inferno")
        ax.plot(centres[:, 1], centres[:, 0], "o", mfc="none", mec="cyan",
                ms=6, mew=.8)
        ax.set_title(f"{REFERENCE}: {len(centres)} fixed particles\nno zero-control QC")
        ax.axis("off")
        fig.tight_layout()
        figure = os.path.join(store.figure_dir("step5", OUT),
                              "particle_draft_no_control.png")
        safi_figures.save_figure(fig, figure, dpi=120)
        plt.close(fig)
        print("wrote", figure)
        safi_progress.emit(3, 3, "阶段", "无对照流程完成")
        return 0

    centres_sig = centres - np.asarray(registration[SIGNAL][:2], float)
    centres_ctrl = centres - np.asarray(registration[CONTROL][:2], float)
    trace_particle_index = np.arange(len(centres), dtype=np.int64)
    use_drift = bool(cfg.get("use_drift"))
    drift_sig = load_frame_drift(SIGNAL, start, stop) if use_drift else None
    drift_ctl = load_frame_drift(CONTROL, start, stop) if use_drift else None
    if use_drift:
        shape_sig = sio.open_source(store.dataset_path(SIGNAL)).spec.shape
        shape_ctl = sio.open_source(store.dataset_path(CONTROL)).spec.shape
        trace_ok = (st.moving_boxes_fit(centres_sig, drift_sig, shape_sig, MASK_SZ)
                    & st.moving_boxes_fit(centres_ctrl, drift_ctl, shape_ctl,
                                          MASK_SZ))
        if not np.all(trace_ok):
            print(f"  漂移后有 {(~trace_ok).sum()} 个边缘颗粒无法保留完整取样框，"
                  "只从 trace_rate 质控样本剔除；固定颗粒主表保持不变")
            trace_particle_index = trace_particle_index[trace_ok]
            centres_sig = centres_sig[trace_ok]
            centres_ctrl = centres_ctrl[trace_ok]
        if not len(trace_particle_index):
            print("  ★ 漂移后没有颗粒能在样品和对照中保留完整取样框")
            return 2
    if use_drift and BKG_MODE == "insitu":
        print(f"  漂移轨迹质控：逐帧亚像素移动取样框；为避免外推漂移，"
              f"首尾各舍弃 {BKG_BACK}/{BKG_FWD} 帧背景边缘")

    print(f"measuring {SIGNAL} ...", flush=True)
    r_sig, on_sig, tr_sig, n_sig, dur, c_sig = rates_at(
        SIGNAL, centres_sig, start, stop, frame_drift=drift_sig)
    print(f"measuring {CONTROL} ...", flush=True)
    r_ctl, on_ctl, tr_ctl, n_ctl, dur_ctl, c_ctl = rates_at(CONTROL, centres_ctrl,
                                                            start, stop,
                                                            frame_drift=drift_ctl)
    exp_sig, exp_ctl = cfg.exp_time_for(SIGNAL), cfg.exp_time_for(CONTROL)
    if exp_sig != exp_ctl:
        # the operator's call: remind, convert each with its own (D-052)
        print(f"\n⚠ 样品 {SIGNAL} 曝光 {exp_sig * 1000:g} ms，对照 {CONTROL} 曝光 "
              f"{exp_ctl * 1000:g} ms：trace_rate 已各自换算；但曝光不同时每帧信号和"
              "能检出的最短事件都不同，对比只能参考。配对检验比的是同一段帧里的次数，"
              f"两组实际时长分别是 {dur:.0f} s 和 {dur_ctl:.0f} s")

    # On the integer on-run counts, NOT on the rates. Both members of a pair are
    # divided by the same duration, so the two tests are mathematically the same
    # -- but not in floating point, and the difference is not cosmetic:
    #
    #   rate_s - rate_c  subtracts two separately-rounded quotients, so genuine
    #   ties in the count difference stop being exact ties. Measured on this
    #   data: the count differences take 29 distinct |values|, while the
    #   subtracted rates take 52 (at 50 ms) or 55 (at 30 ms). Wilcoxon assigns
    #   midranks to ties, so the tie correction was being skipped on ~half the
    #   ties, and *which* ones survived depended on the exposure -- p moved
    #   1.52e-36 -> 1.39e-36 when only exp_time changed.
    #
    # On counts, p is exact and identical at both exposures (1.367e-36). The
    # shift is far below any threshold that matters here; the point is that a
    # statistic must not move when an unrelated constant does.
    stat, p = stats.wilcoxon(c_sig, c_ctl)
    # a control median of exactly zero is the good case, not a divide-by-zero to
    # paper over: printing 1/1e-9 as "333333333x" reads like a measurement
    m_sig, m_ctl = np.median(r_sig), np.median(r_ctl)
    ratio = m_sig / m_ctl if m_ctl > 0 else np.inf
    # figure text stays English -- matplotlib's default font has no CJK glyphs
    # and would draw tofu boxes; the console line can say it properly
    ratio_txt = f"{ratio:.2f}x" if np.isfinite(ratio) else "对照组中位数为 0，比值无穷"
    ratio_plot = f"{ratio:.2f}x" if np.isfinite(ratio) else "control median = 0"
    # trace_rate, not burst_rate: this counts on-runs in a thresholded intensity
    # trace, which is a different measurement from the linked-localisation rate
    # step 4 reports. Quality control only -- never fed to the Langmuir fit.
    print(f"\ntrace_rate per particle over {dur:.0f} s  （质控指标，非主速率）:")
    print(f"  {SIGNAL:12s} median {np.median(r_sig):.3f} /s   "
          f"IQR [{np.percentile(r_sig,25):.3f}, {np.percentile(r_sig,75):.3f}]")
    print(f"  {CONTROL:12s} median {np.median(r_ctl):.3f} /s   "
          f"IQR [{np.percentile(r_ctl,25):.3f}, {np.percentile(r_ctl,75):.3f}]")
    print(f"  ratio {ratio_txt}, Wilcoxon signed-rank p = {p:.3g} "
          f"(n = {len(r_sig)} paired particles)")
    if len(r_sig) < 6:
        print(f"  ⚠ 只有 {len(r_sig)} 对颗粒，Wilcoxon 检验最小可能 p 值是 "
              f"{2**-len(r_sig):.3g}，再显著也说明不了问题；加长分析帧范围")
    print(f"  higher with substrate: {(r_sig > r_ctl).sum()}/{len(r_sig)} particles")
    print(f"  trace noise: {SIGNAL} {np.median(n_sig):.0f} vs "
          f"{CONTROL} {np.median(n_ctl):.0f} counts")

    # named trace_rate_* so a downstream reader cannot mistake these for the
    # burst_rate step 4 reports; the two count different things
    manual = store.step5_manual()
    reference_movie = store.movie_id(REFERENCE)
    control_shift = registration[CONTROL][:2]
    control_corr = registration[CONTROL][2]
    path = store.save(
        "step5", "paired_comparison",
        {"centres": centres,
         # Keep the two legacy fields for old readers; registration_json is the
         # authoritative all-concentration record.
         "shift": np.array(control_shift),
         # step 4 folds the shift and this correlation into the content hash of
         # the particle table it uses, so both have to be saved, not just printed
         "registration_corr": np.array(control_corr),
         "registration_json": np.array(json.dumps(
             registration, ensure_ascii=False, sort_keys=True)),
         "reference_dataset": np.array(REFERENCE),
         "has_control": np.array(True),
         "analysis_label": np.array("paired_control_qc"),
         "trace_particle_index": trace_particle_index,
         "trace_rate_signal": r_sig, "trace_rate_control": r_ctl,
         # the integers the paired test actually ran on. Saved so the p value
         # can be recomputed without re-deriving counts from rounded rates.
         "on_count_signal": c_sig, "on_count_control": c_ctl,
         "on_signal": on_sig, "on_control": on_ctl,
         "noise_signal": n_sig, "noise_control": n_ctl,
         "trace_signal": tr_sig, "trace_control": tr_ctl,
         "trace_units": np.array("background-corrected integrated camera counts"),
         "duration": dur, "p_value": p,
         "trace_drift_corrected": np.array(use_drift),
         "trace_start": np.array(start + (BKG_BACK if use_drift and BKG_MODE == "insitu" else 0)),
         "trace_stop": np.array(stop - (BKG_FWD if use_drift and BKG_MODE == "insitu" else 0))},
        movie=reference_movie, manual=manual)
    print(f"\nwrote {os.path.basename(path)}")
    source_hash = cfg.fingerprint("step5", movie=reference_movie, manual=manual)
    draft = store.save_particle_draft(centres, source_hash, registration, out=OUT)
    print(f"wrote {os.path.basename(draft)} (fixed particle ids 0..{len(centres)-1})")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    hi = max(r_sig.max(), r_ctl.max()) * 1.05
    ax[0].plot([0, hi], [0, hi], "k:", lw=.8)
    ax[0].plot(r_ctl, r_sig, "o", ms=4, alpha=.55)
    ax[0].set_xlabel(f"trace_rate in {CONTROL} (1/s)")
    ax[0].set_ylabel(f"trace_rate in {SIGNAL} (1/s)")
    ax[0].set_title(f"same particle, both movies (trace_rate, QC only)\n"
                    f"median ratio {ratio_plot}, p={p:.2g}")

    bins = np.linspace(0, np.percentile(np.r_[r_sig, r_ctl], 99), 30)
    ax[1].hist(r_ctl, bins=bins, alpha=.6, label=CONTROL, color="tab:gray")
    ax[1].hist(r_sig, bins=bins, alpha=.6, label=SIGNAL, color="tab:red")
    ax[1].set_xlabel("trace_rate (1/s)")
    ax[1].set_ylabel("particles")
    ax[1].legend()
    ax[1].set_title("trace_rate distribution")

    ax[2].imshow(np.log1p(density), cmap="inferno")
    ax[2].plot(centres[:, 1], centres[:, 0], "o", mfc="none", mec="cyan",
               ms=6, mew=.8)
    ax[2].set_title(f"{REFERENCE}: {len(centres)} master particles, "
                    f"{len(trace_particle_index)} trace QC")
    ax[2].axis("off")
    fig.tight_layout()
    figure = os.path.join(store.figure_dir("step5", OUT),
                          "paired_comparison.png")
    safi_figures.save_figure(fig, figure, dpi=120)
    print("\nwrote", figure)
    safi_progress.emit(3, 3, "阶段", "配对质控完成")


if __name__ == "__main__":
    try:
        # main() returns 2 when the configuration is unusable. Returning rather
        # than raising keeps the message readable, but the exit code still has
        # to carry it -- the panel and smoke.py both judge by returncode, and a
        # step that printed "无法运行" and exited 0 would read as success.
        sys.exit(main() or 0)
    except (store.MissingProduct, store.MissingMovie) as e:
        store.report(e)
        sys.exit(2)
