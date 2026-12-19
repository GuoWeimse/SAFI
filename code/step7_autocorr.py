"""Waiting-time autocorrelation and residence-time statistics, per particle.

Consumes step 4's burst table and nothing else -- it never re-links bursts.

The scientific claim this step supports is "this particle remembers": if
consecutive waiting times are correlated, the catalytic site is restructuring
between turnovers rather than resetting. That claim is only as good as the
estimator, so the autocorrelation is computed **per particle and then averaged**,
never on the pooled sequence. Concatenating particles end to end splices
unrelated series together and manufactures correlation at the joins; the check
in test_kinetics/this module's selftest exists to keep that from creeping back.

Refuses to draw a curve it cannot support: too few particles or too short a
series returns a structured reason and a suggested frame count instead.
"""

import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safi_traj as st
import safi_config as cfg
import safi_store as store
import safi_progress
import safi_figures

OUT = cfg.out_dir()
EXP_TIME = float(cfg.get("exp_time"))
DATASETS = cfg.get("datasets")
MIN_EVENTS = int(cfg.get("autocorr_min_events"))
MAX_LAG = int(cfg.get("autocorr_max_lag"))
MIN_FIT = int(cfg.get("exp_fit_min_events"))
MIN_PARTICLES = int(cfg.get("autocorr_min_particles"))


def per_particle_series(z, exp_time=None):
    """(tau_on, tau_off) sequences for each particle that has enough bursts.

    ``exp_time``: the dataset's own exposure (D-052); None, the panel's."""
    exp_time = EXP_TIME if exp_time is None else exp_time
    bursts = z["bursts"]
    centres = z["centres"]
    if len(bursts) == 0 or len(centres) == 0:
        return []
    owner = st.assign_to_particles(bursts[:, 2], bursts[:, 3],
                                   centres[:, ::-1] * float(cfg.get("pixel_nm")),
                                   float(cfg.get("particle_nm")))
    out = []
    for i in range(len(centres)):
        m = owner == i
        if m.sum() < 2:
            continue
        tau_on, tau_off, _ = st.burst_intervals(bursts[m, 0], bursts[m, 1],
                                                exp_time)
        out.append({"particle": i, "n": int(m.sum()),
                    "tau_on": tau_on, "tau_off": tau_off,
                    "n_frames": bursts[m, 1].astype(int)})
    return out


def mean_autocorr(series, key, max_lag, min_events, min_particles=1):
    """Average the per-particle ACFs, with the spread across particles.

    Weighting by sequence length would let one long-lived particle dominate the
    result; an unweighted mean over particles answers "does a typical particle
    show memory", which is the question being asked.

    ``min_particles`` guards the error bar rather than the curve: the spread is
    estimated across particles, so with three of them the standard error is not
    a quantity anyone should read a significance off.
    """
    curves = []
    for s in series:
        v = s[key]
        if len(v) < min_events:
            continue
        c = st.waiting_autocorr(v, max_lag)
        if len(c):
            curves.append(c[:, 1])
    if len(curves) < max(min_particles, 1):
        return None
    n = min(len(c) for c in curves)
    arr = np.array([c[:n] for c in curves])
    return {"lag": np.arange(n), "mean": arr.mean(axis=0),
            "sem": arr.std(axis=0, ddof=1) / np.sqrt(len(arr))
            if len(arr) > 1 else np.zeros(n),
            "n_particles": len(arr), "curves": arr}


def analyse(ds, table):
    # step 4's burst table, resolved by fingerprint. Reported per dataset
    # rather than raised: one dataset having no usable step-4 result is a
    # normal state of a half-finished run, and the other one can still be
    # analysed -- but the reason is the full diff, never a shrug.
    exp_time = cfg.exp_time_for(ds)             # this movie's own (D-052)
    try:
        k = cfg.k_for_dataset(ds)
        z, _ = store.load("step4", f"bursts_{ds}_th{k:g}",
                          extra_upstream={"particle_master": table["hash"]},
                          movie=store.movie_id(ds), dataset=ds)
    except store.MissingProduct as e:
        return {"ok": False, "dataset": ds, "reason": str(e)}
    with z:
        duration = float(z["duration"])
        series = per_particle_series(z, exp_time)
    n_frames_all = np.concatenate([s["n_frames"] for s in series]) if series \
        else np.empty(0, int)

    res = {"ok": True, "dataset": ds, "n_particles": len(series),
           "duration": duration}

    # residence time, with the frame-count discretisation removed
    if len(n_frames_all) >= MIN_FIT:
        lo, hi = st.dwell_tau_bracket(n_frames_all, exp_time)
        res["tau_on_lo"], res["tau_on_hi"] = lo, hi
        res["tau_on_naive"] = float(n_frames_all.mean()) * exp_time
        res["n_bursts"] = int(len(n_frames_all))
    else:
        res["tau_on_reason"] = (
            f"只有 {len(n_frames_all)} 个 burst，少于 {MIN_FIT} 个，不做驻留统计")

    # Waiting times: tau by maximum likelihood, and whether one tau is even the
    # right description. tau_on cannot support this -- 80% of bursts are a
    # single frame, so its distribution is the frame grid, not the kinetics --
    # but tau_off spans many frames and is where a single-exponential claim can
    # actually be tested.
    #
    # Two samples on purpose. Pooling waiting times across particles inflates CV
    # whenever the particles differ in rate, which would read as memory inside
    # one particle when it is only spread between particles. The per-particle
    # median says what a typical single particle looks like; the pooled value
    # minus that difference is the heterogeneity.
    waits_all = np.concatenate([s["tau_off"] for s in series]) if series \
        else np.empty(0)
    if len(waits_all) >= MIN_FIT:
        res["tau_off_pooled"] = st.exponential_test(waits_all)
        per = [st.exponential_test(s["tau_off"]) for s in series
               if len(s["tau_off"]) >= MIN_EVENTS]
        per = [p for p in per if p]
        if per:
            res["tau_off_per_particle"] = {
                "n_particles": len(per),
                "tau_median": float(np.median([p["tau"] for p in per])),
                "cv_median": float(np.median([p["cv"] for p in per])),
                "n_single": sum(1 for p in per if p["single_exponential"]),
            }
    else:
        res["tau_off_reason"] = (
            f"只有 {len(waits_all)} 个等待时间，少于 {MIN_FIT} 个，不做指数检验")

    # autocorrelation, per particle then averaged
    long_enough = sum(1 for s in series if len(s["tau_off"]) >= MIN_EVENTS)
    if long_enough == 0:
        need = MIN_EVENTS + 1
        rate = (len(n_frames_all) / duration / max(len(series), 1)
                if series and duration > 0 else 0)
        res["acf_ok"] = False
        res["acf_reason"] = (
            f"没有颗粒的等待时间序列达到 {MIN_EVENTS} 个。"
            f"当前每颗粒平均 {rate*duration:.1f} 个 burst；"
            + (f"按现在的速率约需 {need/max(rate,1e-9):.0f} 秒 "
               f"（{need/max(rate,1e-9)/exp_time:.0f} 帧）才够一个颗粒"
               if rate > 0 else "事件率过低，无法估算所需帧数"))
        res["n_long_enough"] = 0
    elif long_enough < MIN_PARTICLES:
        res["acf_ok"] = False
        res["n_long_enough"] = long_enough
        res["acf_reason"] = (
            f"只有 {long_enough} 个颗粒的序列达到 {MIN_EVENTS} 个，"
            f"少于 {MIN_PARTICLES} 个。曲线本身能画，但跨颗粒的标准误是由这"
            f"几条曲线估的，据此判断显著性没有意义")
    else:
        res["acf_ok"] = True
        res["n_long_enough"] = long_enough
        for key in ("tau_off", "tau_on"):
            m = mean_autocorr(series, key, MAX_LAG, MIN_EVENTS, MIN_PARTICLES)
            if m:
                res[f"acf_{key}"] = m
    res["series"] = series
    return res


def report(r, log=print):
    ds = r["dataset"]
    log(f"\n=== {ds} ===")
    if not r["ok"]:
        log(f"  {r['reason']}")
        return
    log(f"  {r['n_particles']} 个颗粒有 >=2 个 burst")
    if "tau_on_lo" in r:
        log(f"  驻留时间 tau_on: {r['tau_on_lo']*1000:.1f}–"
            f"{r['tau_on_hi']*1000:.1f} ms"
            f"（{r['n_bursts']} 个 burst）")
        log(f"    对比：朴素的 平均帧数×曝光 会给出 "
            f"{r['tau_on_naive']*1000:.1f} ms —— 那是数帧数的地板，不是测量值")
    else:
        log(f"  {r['tau_on_reason']}")

    p = r.get("tau_off_pooled")
    if p:
        log(f"  等待时间 tau_off: {p['tau']:.2f} s"
            f"  95% CI [{p['tau_ci'][0]:.2f}, {p['tau_ci'][1]:.2f}]"
            f"（{p['n']} 个，最大似然 = 样本均值）")
        log(f"    形状: CV {p['cv']:.2f}，单指数下应落在 "
            f"{p['cv_null'][0]:.2f}–{p['cv_null'][1]:.2f} → {p['shape']}")
        q = r.get("tau_off_per_particle")
        if q:
            log(f"    逐颗粒（{q['n_particles']} 颗够长）: tau 中位 "
                f"{q['tau_median']:.2f} s，CV 中位 {q['cv_median']:.2f}，"
                f"{q['n_single']}/{q['n_particles']} 颗与单指数相容")
            if p["cv"] > q["cv_median"] + 0.15:
                log(f"    ★ 合并样本的 CV 明显高于单颗粒中位数 —— 这是颗粒之间"
                    f"速率不同，不是单个颗粒有记忆。合并统计会把前者读成后者")
    elif "tau_off_reason" in r:
        log(f"  {r['tau_off_reason']}")

    if not r.get("acf_ok"):
        log(f"  自相关：{r['acf_reason']}")
        log("    → 不输出曲线（样本不足时的拟合只会是噪声）")
        return
    log(f"  自相关：{r['n_long_enough']} 个颗粒的序列够长")
    for key, name in (("tau_off", "等待时间"), ("tau_on", "驻留时间")):
        m = r.get(f"acf_{key}")
        if not m:
            continue
        c1 = m["mean"][1] if len(m["mean"]) > 1 else np.nan
        sem = m["sem"][1] if len(m["sem"]) > 1 else np.nan
        # two-sided: a significantly negative C(1) is a finding too -- shorter
        # waits tending to follow longer ones is anti-correlation, not "nothing"
        if c1 - 1.96 * sem > 0:
            verdict = "正相关，有记忆效应"
        elif c1 + 1.96 * sem < 0:
            verdict = "负相关（反记忆），同样是一个发现"
        else:
            verdict = "与无记忆不可区分"
        log(f"    {name} C(1) = {c1:+.3f} ± {sem:.3f}  "
            f"[{c1-1.96*sem:+.3f}, {c1+1.96*sem:+.3f}]  ({verdict})")


def plot(results, path):
    live = [r for r in results if r.get("acf_ok")]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))

    for r, col in zip(results, ["tab:red", "tab:gray", "tab:blue"]):
        if not r.get("ok"):
            continue
        nf = np.concatenate([s["n_frames"] for s in r["series"]]) \
            if r["series"] else np.empty(0, int)
        if len(nf):
            b = np.arange(0.5, nf.max() + 1.5)
            ax[0].hist(nf, bins=b, alpha=.55, color=col, label=r["dataset"])
    ax[0].set_yscale("log")
    ax[0].set_xlabel("burst length (frames)")
    ax[0].set_ylabel("bursts")
    ax[0].set_title("residence time is quantised by the exposure")
    ax[0].legend(fontsize=8)

    for r, col in zip(live, ["tab:red", "tab:gray", "tab:blue"]):
        m = r.get("acf_tau_off")
        if not m:
            continue
        ax[1].plot(m["lag"], m["mean"], "-", color=col,
                   label=f"{r['dataset']} (n={m['n_particles']})")
        ax[1].fill_between(m["lag"], m["mean"] - 1.96 * m["sem"],
                           m["mean"] + 1.96 * m["sem"], color=col, alpha=.2)
        # every particle's own curve, so a mean driven by one outlier is visible
        for c in m["curves"]:
            ax[2].plot(m["lag"], c, "-", lw=.5, alpha=.35, color=col)
    for a, t in ((ax[1], "waiting-time autocorrelation\n(per particle, then averaged)"),
                 (ax[2], "individual particles")):
        a.axhline(0, color="k", lw=.8, ls=":")
        a.set_xlabel("lag m")
        a.set_ylabel(r"$C_{\tau,off}(m)$")
        a.set_title(t)
        a.set_ylim(-0.6, 1.05)
        a.grid(alpha=.3)
    if live:
        ax[1].legend(fontsize=8)
    else:
        for a in (ax[1], ax[2]):
            a.text(.5, .5, "not enough events per particle\n"
                           "see the log for the frame count needed",
                   ha="center", va="center", transform=a.transAxes,
                   color="#888")
    fig.tight_layout()
    safi_figures.save_figure(fig, path, dpi=120)
    plt.close(fig)
    return path


def main():
    os.makedirs(OUT, exist_ok=True)
    store.warn_legacy(OUT)
    # the same particle table step 4 used; its content hash is what makes
    # step 4's fingerprint, and therefore step 7's upstream, resolvable
    table = store.particle_table()
    results = []
    for i, ds in enumerate(DATASETS, 1):
        results.append(analyse(ds, table))
        safi_progress.emit(i, len(DATASETS), "数据集", ds)
    for r in results:
        report(r)
    if not any(r.get("ok") for r in results):
        print("\n没有任何数据集有可用的步骤 4 结果，未出图。")
        return 2

    for r in results:
        if not r.get("ok"):
            continue
        payload = {"n_particles": r["n_particles"], "duration": r["duration"],
                   "acf_ok": r.get("acf_ok", False)}
        for k in ("tau_on_lo", "tau_on_hi", "tau_on_naive", "n_bursts",
                  "n_long_enough"):
            if k in r:
                payload[k] = r[k]
        for k in ("tau_on_reason", "acf_reason"):
            if k in r:
                payload[k] = np.array(r[k])
        for key in ("tau_off", "tau_on"):
            m = r.get(f"acf_{key}")
            if m:
                payload[f"acf_{key}_lag"] = m["lag"]
                payload[f"acf_{key}_mean"] = m["mean"]
                payload[f"acf_{key}_sem"] = m["sem"]
                payload[f"acf_{key}_curves"] = m["curves"]
        k = cfg.k_for_dataset(r["dataset"])
        p = store.save("step7", f"autocorr_{r['dataset']}_th{k:g}", payload,
                       extra_upstream={"particle_master": table["hash"]},
                       movie=store.movie_id(r["dataset"]),
                       dataset=r["dataset"], k=k)
        print(f"  → {os.path.basename(p)}")

    out = plot(results, os.path.join(store.figure_dir("step7", OUT),
                                     "autocorr.png"))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main() or 0)
    except (store.MissingProduct, store.MissingMovie) as e:
        store.report(e)
        sys.exit(2)
