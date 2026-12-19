"""Single-particle Langmuir-Hinshelwood kinetics, after s4_K_fit_fluo_rxn.m.

Fits each particle's turnover rate against substrate concentration:

    v = v0 + k * K * [S] / (1 + K * [S])

and reports v0 (the substrate-independent background), k (the saturated
turnover rate, 1/s) and K (the adsorption equilibrium constant, 1/concentration)
with confidence intervals. The Langmuir term is Eq. 1 of
Nat. Nanotechnol. 2012, 7, 237.

Standalone on purpose -- it needs a concentration series, which the panel's
pipeline does not produce yet:

    python langmuir_fit.py rates.csv --duration 600 --out fits/
    python langmuir_fit.py rates.csv --duration 600,600,300 --conc 0,1,2
    python langmuir_fit.py --selftest

Input: a CSV whose first row is the concentrations and whose remaining rows are
one particle each, holding that particle's rate at each concentration -- the
transpose-free form of the MATLAB ``v_par`` cell.

--------------------------------------------------------------------- method

``--duration`` is what the rates were measured over, in seconds. Give it: the
primary fit is nonlinear least squares weighted by the Poisson counting error
sqrt(max(N,1))/T with ``absolute_sigma=True``. Without it the code falls back to
unweighted least squares and says so, because a rate with no observation time
carries no information about its own uncertainty.

This is the frozen reporting rule: fit
``v = v0 + k*K*[S]/(1 + K*[S])`` with k and K non-negative and v0 free. A
significantly negative v0 is reported as a warning instead of being hidden by a
boundary constraint. Zero-concentration subtraction remains a sensitivity
analysis, not the main result.

Poisson MLE/profile intervals remain available with ``--method mle`` and
``--compare``. They are useful at very low counts, but changing the primary
estimator requires an explicit methodological decision rather than an automatic
switch. The synthetic comparison below explains why the comparison is retained:

    每点计数     估计量                k 中位数         名义 95% 区间的实际覆盖
    12 ~ 162    sqrt(N) 加权最小二乘   0.303 ( +0.9%)   96.3%
                泊松最大似然           0.304 ( +1.2%)   94.0%
     1 ~  16    sqrt(N) 加权最小二乘   0.321 ( +7.1%)   91.7%
                泊松最大似然           0.308 ( +2.5%)   91.9%
     0 ~   5    sqrt(N) 加权最小二乘   0.334 (+11.5%)   78.0%
                泊松最大似然           0.310 ( +3.4%)   95.6%

Read the top row first: with adequate counts the two estimators are effectively
equivalent. At very low counts the MLE/profile interval can be more reliable;
that is reported by the comparison and is a reason to collect longer movies,
not permission for ``auto`` to silently change the primary analysis.

Three deliberate differences from the MATLAB, each explained where it happens:
k is derived rather than read off the wrong parameter, the background is a
fitted parameter rather than an arbitrary subtraction, and saturation is checked
and reported instead of assumed.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import safi_figures
from scipy import optimize, stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safi_console                                          # noqa: E402

# the saturation and background warnings are prefixed with ⚠
safi_console.setup()

# deviance rise for a 95% interval on one parameter: chi2.ppf(0.95, 1)
CRIT = 3.8414588206941236


def model(conc, v0, k, K):
    """v = v0 + k*K*[S] / (1 + K*[S])."""
    conc = np.asarray(conc, float)
    return v0 + k * K * conc / (1.0 + K * conc)


def _deviance(mu, n):
    """Poisson deviance, 2*sum(mu - n + n*ln(n/mu)). The n=0 term is 2*mu."""
    mu = np.maximum(np.asarray(mu, float), 1e-12)
    out = mu - n
    nz = n > 0
    out[nz] += n[nz] * np.log(n[nz] / mu[nz])
    return 2.0 * float(out.sum())


def _start(conc, rate):
    """v0 from the lowest concentration, k from the top, K from the half point."""
    lo = conc.min()
    v0 = max(float(rate[conc == lo].mean()), 0.0)
    k = max(float(rate.max()) - v0, 1e-9)
    half = conc[np.argmin(np.abs(rate - v0 - k / 2))]
    return [v0, k, 1.0 / max(float(half), 1e-9)]


def _pack(p, fit_v0, v0_fixed=0.0):
    return list(p) if fit_v0 else [v0_fixed] + list(p)


def _mle(conc, n, dur, p0, fit_v0):
    """Maximise the Poisson likelihood. Returns (params, deviance, ok)."""
    bounds = [(0.0, None), (0.0, None), (1e-9, None)]
    if not fit_v0:
        bounds, p0 = bounds[1:], p0[1:]

    def obj(q):
        p = _pack(q, fit_v0)
        return _deviance(model(conc, *p) * dur, n)

    r = optimize.minimize(obj, p0, method="L-BFGS-B", bounds=bounds)
    return np.array(_pack(r.x, fit_v0)), float(r.fun), bool(r.success)


def _profile_ci(conc, n, dur, best, d0, idx, fit_v0):
    """Profile-likelihood interval for parameter ``idx`` of (v0, k, K).

    Walks outwards from the estimate until the deviance has risen by CRIT, then
    brackets the crossing. A side that never crosses is genuinely unbounded --
    zero below, infinity above -- and is reported as such rather than as a
    failure, which is the honest answer when three parameters are fitted to a
    handful of points.
    """
    free = [j for j in range(3) if j != idx and (fit_v0 or j != 0)]
    bounds = [(0.0, None) if j < 2 else (1e-9, None) for j in free]

    def prof(val):
        def obj(q):
            p = list(best)
            p[idx] = val
            for j, v in zip(free, q):
                p[j] = v
            return _deviance(model(conc, *p) * dur, n)

        if not free:
            return obj([]) - d0 - CRIT
        r = optimize.minimize(obj, [best[j] for j in free], method="L-BFGS-B",
                              bounds=bounds)
        return float(r.fun) - d0 - CRIT

    c = float(best[idx])
    scale = c if c > 0 else 1e-6
    # 0.1% of the estimate is plenty for an interval bound -- the bound's own
    # statistical uncertainty dwarfs that -- and every brentq iteration costs a
    # nested optimisation, so a tighter tolerance buys nothing but runtime
    tol = scale * 1e-3
    lo, x = 0.0, c
    for _ in range(40):
        x *= 0.55
        if x < scale * 1e-6:
            break
        if prof(x) > 0:
            lo = float(optimize.brentq(prof, x, c, xtol=tol, rtol=1e-4))
            break
    hi, x = np.inf, c
    for _ in range(40):
        x = x * 1.8 + scale * 1e-9
        if x > scale * 1e6:
            break
        if prof(x) > 0:
            hi = float(optimize.brentq(prof, c, x, xtol=tol, rtol=1e-4))
            break
    return lo, hi


def fit_one(conc, rate, duration=None, fit_v0=True, baseline="none",
            ci_for=(0, 1, 2), method="auto"):
    """Fit one particle. Returns a dict with v0, k, K and profile intervals.

    ``duration`` (seconds, scalar or per concentration) turns the rates back
    into counts and supplies the Poisson standard error sqrt(max(N,1))/T.
    Without it the fit is unweighted least squares and ``method`` says so.

    ``method`` picks the estimator:

    ``"mle"``
        Poisson likelihood on the counts, profile-likelihood intervals. Needs
        ``duration``.
    ``"ls"``
        Non-linear least squares weighted by sqrt(N)/T with
        ``absolute_sigma=True`` -- Poisson counting errors are known in absolute
        units, so rescaling the covariance by the residual spread would throw
        that knowledge away. This is the originally frozen method, kept so the
        two can be run on the same particles rather than compared only through
        this module's synthetic benchmark. Without ``duration`` there is nothing
        to weight by and it degrades to unweighted.
    ``"auto"`` (default)
        Poisson-weighted ``ls`` when a duration is available, unweighted ``ls``
        when not.  ``mle`` remains available as an explicit comparison.

    Which is better depends on the counts, and not in one direction -- see the
    table at the top of this module. Above ~10 events per point they are
    equivalent and the least squares is marginally the better of the two; below
    that its interval degrades badly while the profile interval holds.

    ``baseline`` reproduces the MATLAB's ``bkg_sub = 0.95*min(y)`` for a
    sensitivity check. It is not a measured quantity -- it is a knob that moves
    both k and K -- so it is off by default, and fitting v0 is the replacement.

    ``ci_for`` selects which of (v0, k, K) get a profile interval. Each one
    costs a walk of nested optimisations, so a simulation that only reads k can
    ask for ``(1,)`` and run three times faster; the intervals not requested
    come back as (nan, nan) rather than silently as zeros.
    """
    conc = np.asarray(conc, float)
    rate = np.asarray(rate, float)
    if np.any(np.isfinite(conc) & (conc < 0)):
        return {"ok": False, "reason": "concentrations must be non-negative"}
    if np.any(np.isfinite(rate) & (rate < 0)):
        return {"ok": False, "reason": "raw rates must be non-negative"}
    ok = np.isfinite(conc) & np.isfinite(rate)
    dur = None
    if duration is not None:
        try:
            dur = np.broadcast_to(np.asarray(duration, float), conc.shape)[ok]
        except ValueError:
            return {"ok": False, "reason": "duration shape does not match concentrations"}
        if np.any(~np.isfinite(dur)) or np.any(dur <= 0):
            return {"ok": False, "reason": "duration must be finite and positive"}
    conc, rate = conc[ok], rate[ok]

    off = 0.0
    if baseline == "min" and len(rate):
        off = 0.95 * float(rate.min())      # the MATLAB's factor, kept for parity
    elif baseline == "zero" and (conc == 0).any():
        off = float(rate[conc == 0].mean())
    y = rate - off

    n_par = 3 if fit_v0 else 2
    if len(conc) < n_par + 1:
        return {"ok": False,
                "reason": f"只有 {len(conc)} 个浓度点，拟合 {n_par} 个参数至少要 "
                          f"{n_par + 1} 个"}
    if not np.any(y > 0):
        return {"ok": False, "reason": "速率全部非正，无法拟合"}

    if method not in ("auto", "mle", "ls"):
        return {"ok": False, "reason": f"未知的 method: {method!r}"}
    if method == "mle" and dur is None:
        return {"ok": False,
                "reason": "泊松似然需要观测时长，请给 --duration，或用 --method ls"}
    use_mle = method == "mle"

    p0 = _start(conc, y)
    if not use_mle:
        # Weighted when the exposure time is known: sigma = sqrt(N)/T is the
        # Poisson counting error in absolute units, so absolute_sigma=True --
        # letting curve_fit rescale the covariance by the residual spread would
        # discard the one thing we do know about the error bars. Without a
        # duration there is nothing to weight by, and then False is right,
        # because the scale of the error genuinely is unknown.
        sigma = None
        if dur is not None:
            n_obs = np.maximum(np.round(rate * dur), 1.0)  # N=0 has no sqrt(N)
            sigma = np.sqrt(n_obs) / dur
        try:
            f = ((lambda c, a, b, C: model(c, a, b, C)) if fit_v0
                 else (lambda c, b, C: model(c, 0.0, b, C)))
            p, cov = optimize.curve_fit(
                f, conc, y, p0=p0 if fit_v0 else p0[1:], sigma=sigma,
                absolute_sigma=sigma is not None,
                bounds=([-np.inf, 0.0, 1e-9] if fit_v0 else [0.0, 1e-9],
                        [np.inf] * n_par), maxfev=40000)
        except Exception as e:                              # noqa: BLE001
            return {"ok": False, "reason": f"拟合不收敛: {e}"}
        best = np.array(_pack(p, fit_v0))
        err = (np.sqrt(np.diag(cov)) if np.all(np.isfinite(cov))
               else np.full(n_par, np.nan))
        err = np.array(_pack(err, fit_v0, np.nan))
        # with sigma known absolutely the covariance is already the true one and
        # the quantile is normal; with sigma unknown it was estimated from the
        # residuals, which is what Student's t is for
        crit = (1.959963985 if sigma is not None
                else stats.t.ppf(0.975, max(len(conc) - n_par, 1)))
        ci = {j: (best[j] - crit * err[j], best[j] + crit * err[j])
              if j == 0 else
              (max(best[j] - crit * err[j], 0.0), best[j] + crit * err[j])
              for j in range(3)}
        label = ("泊松加权最小二乘 + Wald 区间（原冻结口径）" if sigma is not None
                 else "无权重最小二乘（没有曝光时长，区间仅供参考）")
        dev = np.nan
    else:
        n = np.round(y * dur)
        n[n < 0] = 0.0
        best, dev, conv = _mle(conc, n, dur, p0, fit_v0)
        if not conv:
            return {"ok": False, "reason": "泊松似然未收敛"}
        ci = {j: (_profile_ci(conc, n, dur, best, dev, j, fit_v0)
                  if j in ci_for else (np.nan, np.nan))
              for j in range(3) if fit_v0 or j != 0}
        ci.setdefault(0, (0.0, 0.0))
        err = np.full(3, np.nan)
        label = "泊松最大似然 + 剖面似然区间"

    v0, k, K = best
    resid = y - model(conc, v0, k, K)
    dof = max(len(conc) - n_par, 1)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "ok": True, "v0": v0, "k": k, "K": K,
        "v0_ci": ci[0], "k_ci": ci[1], "K_ci": ci[2],
        "k_err": err[1], "K_err": err[2],
        "kK": k * K,                     # the initial slope, dv/d[S] at [S]=0
        "method": label, "is_mle": use_mle, "deviance": dev,
        "baseline": off, "n": len(conc), "dof": dof, "fit_v0": fit_v0,
        "rmse": float(np.sqrt(np.sum(resid ** 2) / dof)),
        "r2": 1 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 0 else np.nan,
        # saturation matters: with no point past 1/K the plateau is extrapolated
        # and k is only as good as that extrapolation
        "max_KS": K * conc.max(),
        # a background indistinguishable from zero is worth knowing: it means
        # the zero-concentration detections are consistent with none at all
        # both read an interval, so both are unknowable when it was not computed
        "v0_at_zero": (bool(ci[0][0] <= 0.0 <= ci[0][1])
                       if fit_v0 and np.isfinite(ci[0][0]) else None),
        "v0_negative": (bool(ci[0][1] < 0.0)
                        if fit_v0 and np.isfinite(ci[0][1]) else None),
        "k_unbounded": (bool(ci[1][1] == np.inf)
                        if not np.isnan(ci[1][1]) else None),
    }


def fit_all(conc, rates, duration=None, fit_v0=True, baseline="none",
            method="auto"):
    """One fit per row of ``rates``."""
    return [fit_one(conc, row, duration, fit_v0, baseline, method=method)
            for row in np.asarray(rates, float)]


def compare_methods(conc, rates, duration, fit_v0=True, baseline="none",
                    log=print):
    """Fit the same particles both ways and show where the two disagree.

    The synthetic benchmark at the top of this module says the two are
    equivalent above ~10 events per point and diverge below it. That is a
    statement about simulated data; this runs both estimators on the real
    particles so the question "does it matter for *my* counts" has an answer
    that does not depend on believing the simulation.
    """
    a = fit_all(conc, rates, duration, fit_v0, baseline, method="mle")
    b = fit_all(conc, rates, duration, fit_v0, baseline, method="ls")
    both = [(x, y) for x, y in zip(a, b) if x.get("ok") and y.get("ok")]
    if not both:
        log("  两种方法都没有成功拟合的颗粒，无法比较")
        return a, b, {}

    ka = np.array([x["k"] for x, _ in both])
    kb = np.array([y["k"] for _, y in both])
    wa = np.array([x["k_ci"][1] - x["k_ci"][0] for x, _ in both])
    wb = np.array([y["k_ci"][1] - y["k_ci"][0] for _, y in both])
    finite = np.isfinite(wa) & np.isfinite(wb)
    # counts per point are what decides which regime these data are in
    n_pts = np.round(np.asarray(rates, float)
                     * np.broadcast_to(np.asarray(duration, float),
                                       np.shape(rates)))
    n_pts = n_pts[np.isfinite(n_pts)]

    log(f"\n{len(both)}/{len(a)} 个颗粒两种方法都拟合成功")
    log(f"  每个数据点的事件计数: 中位 {np.median(n_pts):.0f}，"
        f"四分位 [{np.percentile(n_pts,25):.0f}, {np.percentile(n_pts,75):.0f}]")
    log(f"    ★ 合成基准里，>10 时两法等价；<5 时加权最小二乘的 95% 区间"
        f"实际只覆盖 78%")
    log(f"  k 中位数:  似然 {np.median(ka):.4g}   加权最小二乘 {np.median(kb):.4g}"
        f"   相对差 {100*np.median((kb-ka)/np.maximum(ka,1e-12)):+.1f}%")
    if finite.any():
        log(f"  k 区间宽度中位数: 似然 {np.median(wa[finite]):.4g}   "
            f"加权最小二乘 {np.median(wb[finite]):.4g}")
    unb = sum(1 for x, _ in both if x.get("k_unbounded"))
    if unb:
        log(f"  ⚠ {unb}/{len(both)} 个颗粒的似然给出无穷上界 —— 平台未被测到。"
            f"最小二乘对这些颗粒仍会报一个有限区间，那个有限性是假的")
    return a, b, {"k_mle": ka, "k_ls": kb, "w_mle": wa, "w_ls": wb}


def summarise(fits, log=print):
    good = [f for f in fits if f.get("ok")]
    log(f"\n{len(good)}/{len(fits)} 个颗粒拟合成功")
    for f in fits:
        if not f.get("ok"):
            log(f"  跳过: {f['reason']}")
    if not good:
        return {}
    k = np.array([f["k"] for f in good])
    K = np.array([f["K"] for f in good])
    v0 = np.array([f["v0"] for f in good])
    unsat = sum(1 for f in good if f["max_KS"] < 1.0)
    unb = sum(1 for f in good if f["k_unbounded"])
    zero_bg = sum(1 for f in good if f["v0_at_zero"])
    neg_bg = sum(1 for f in good if f.get("v0_negative"))
    log(f"  方法: {good[0]['method']}")
    log(f"  k  中位 {np.median(k):.4g} /s      "
        f"IQR [{np.percentile(k,25):.4g}, {np.percentile(k,75):.4g}]")
    log(f"  K  中位 {np.median(K):.4g} /单位浓度  "
        f"IQR [{np.percentile(K,25):.4g}, {np.percentile(K,75):.4g}]")
    if good[0]["fit_v0"]:
        log(f"  v0 中位 {np.median(v0):.4g} /s   "
            f"{zero_bg}/{len(good)} 个颗粒的背景与 0 无法区分")
        if neg_bg:
            log(f"  WARNING: {neg_bg}/{len(good)} particles have a significantly "
                "negative v0; check whether the zero-concentration condition "
                "is representative")
    log(f"  r2 中位 {np.median([f['r2'] for f in good]):.3f}")
    if unsat:
        log(f"  ⚠ {unsat}/{len(good)} 个颗粒最高浓度仍未过半饱和 (K·[S]max < 1)，"
            f"它们的 k 是外推出来的，不可当测量值")
    if unb:
        log(f"  ⚠ {unb}/{len(good)} 个颗粒的 k 上界是无穷：数据只给出下界，"
            f"平台位置未被测到")
    return {"k": k, "K": K, "v0": v0, "n_ok": len(good),
            "n_unsaturated": unsat, "n_unbounded": unb}


def plot(fits, conc, rates, path, max_panels=25):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    good = [(i, f) for i, f in enumerate(fits) if f.get("ok")]
    n = min(len(good), max_panels)
    if n == 0:
        return None
    side = int(np.ceil(np.sqrt(n)))
    fig, ax = plt.subplots(side, side, figsize=(3.1 * side, 2.7 * side),
                           squeeze=False)
    xs = np.linspace(0, max(conc) * 1.05, 400)
    for panel, (i, f) in enumerate(good[:n]):
        a = ax[panel // side][panel % side]
        a.plot(conc, rates[i], "o", ms=4, color="tab:orange")
        a.plot(xs, model(xs, f["v0"], f["k"], f["K"]) + f["baseline"], "-",
               lw=1.5, color="tab:orange")
        a.axhline(f["v0"] + f["k"] + f["baseline"], color="#999", lw=.7, ls=":")
        if f["v0"] > 0:
            a.axhline(f["v0"] + f["baseline"], color="tab:blue", lw=.7, ls="--")
        hi = f["k_ci"][1]
        ktxt = f"k={f['k']:.3g}" + ("+" if not np.isfinite(hi) else "")
        a.set_title(f"par {i+1}   {ktxt}  K={f['K']:.3g}\n"
                    f"r2={f['r2']:.2f}"
                    + ("  未饱和" if f["max_KS"] < 1 else ""), fontsize=8)
        a.tick_params(labelsize=7)
    for j in range(n, side * side):
        ax[j // side][j % side].axis("off")
    fig.supxlabel("substrate concentration")
    fig.supylabel("turnover rate (1/s)")
    fig.tight_layout()
    safi_figures.save_figure(fig, path, dpi=110)
    plt.close(fig)
    if len(good) > n:
        print(f"  （只画了前 {n} 个颗粒，共 {len(good)} 个）")
    return path


def summary_figure(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    ax[0].hist(res["k"], bins=20, color="tab:orange", alpha=.8)
    ax[0].set_xlabel("k  (1/s)")
    ax[0].set_ylabel("particles")
    ax[0].set_title(f"saturated turnover rate\nmedian {np.median(res['k']):.3g}")
    ax[1].hist(res["K"], bins=20, color="tab:blue", alpha=.8)
    ax[1].set_xlabel("K  (1/concentration)")
    ax[1].set_title(f"adsorption constant\nmedian {np.median(res['K']):.3g}")
    ax[2].loglog(res["K"], res["k"], "o", ms=5, alpha=.7)
    ax[2].set_xlabel("K")
    ax[2].set_ylabel("k")
    # the classic single-particle question: do avid binders also turn over fast?
    if len(res["k"]) > 3:
        rho, p = stats.spearmanr(res["K"], res["k"])
        ax[2].set_title(f"k vs K per particle\nSpearman {rho:.2f}, p={p:.2g}")
    fig.tight_layout()
    safi_figures.save_figure(fig, path, dpi=120)
    plt.close(fig)
    return path


def load_csv(path):
    """First row = concentrations, remaining rows = one particle each."""
    arr = np.genfromtxt(path, delimiter=",")
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError("需要至少两行：第一行浓度，之后每行一个颗粒")
    return arr[0], arr[1:]


# ------------------------------------------------------------------ selftest

CONC_T = np.array([0, 1, 2, 5, 10, 20, 50, 100.])
TRUTH = (0.02, 0.30, 0.05)          # v0, k, K


def _synth(rng, T, truth=TRUTH, conc=CONC_T):
    """Poisson counts from the model, returned as rates."""
    mu = model(conc, *truth) * T
    return rng.poisson(mu) / T


def selftest(seed=0, reps=50):
    """Recovery, interval coverage, and the comparison that chose the estimator.

    The coverage number is the load-bearing one: an estimator whose 95% interval
    covers the truth 60% of the time is worse than useless, because every
    downstream claim inherits that interval.
    """
    rng = np.random.default_rng(seed)
    out = {"recover": [], "coverage": {}, "bias": {}}

    # 1. recover known parameters from a long, well-sampled series.
    #    Only saturated cases carry a tight tolerance: with K = 0.01 the half
    #    point sits at [S] = 100, which is the highest concentration measured,
    #    so k is pure extrapolation and no estimator can return it to 10%.
    #    What that case must do instead is *say so* -- hence the K*[S]max check.
    for truth in ((0.02, 0.50, 0.05), (0.00, 0.20, 0.20), (0.05, 1.00, 0.01)):
        v = _synth(rng, 4000.0, truth)
        f = fit_one(CONC_T, v, duration=4000.0)
        out["recover"].append((truth, f))

    # 2. coverage and bias at two count levels, MLE vs sqrt(N)-weighted LS
    for T, tag in ((600.0, "计数 12~162"), (20.0, "计数 0~5")):
        cov, ks, ls_ks = 0, [], []
        mu = model(CONC_T, *TRUTH) * T
        for _ in range(reps):
            n = rng.poisson(mu).astype(float)
            f = fit_one(CONC_T, n / T, duration=T, ci_for=(1,), method="mle")
            if f["ok"]:
                ks.append(f["k"])
                cov += f["k_ci"][0] <= TRUTH[1] <= f["k_ci"][1]
            # the estimator this replaced, on the same draw
            try:
                p, _ = optimize.curve_fit(
                    model, CONC_T, n / T, p0=list(TRUTH),
                    sigma=np.sqrt(np.maximum(n, 1)) / T, absolute_sigma=True,
                    bounds=([0, 0, 1e-9], [np.inf] * 3), maxfev=40000)
                ls_ks.append(p[1])
            except Exception:                               # noqa: BLE001
                pass
        out["coverage"][tag] = cov / max(len(ks), 1)
        out["bias"][tag] = (np.median(ks) if ks else np.nan,
                            np.median(ls_ks) if ls_ks else np.nan)
    return out


def _run_selftest():
    res = selftest()
    bad = 0
    for truth, f in res["recover"]:
        if not f["ok"]:
            print(f"  FAIL {f['reason']}")
            bad += 1
            continue
        ev = abs(f["v0"] - truth[0])
        ek = abs(f["k"] - truth[1]) / truth[1]
        eK = abs(f["K"] - truth[2]) / truth[2]
        sat = f["max_KS"] >= 2.0
        if sat:
            ok, why = (ek < 0.10 and eK < 0.20 and ev < 0.02), ""
        else:
            # unsaturated by construction: the requirement is that it is
            # flagged, not that the extrapolated plateau happens to be right
            ok = f["max_KS"] < 1.5
            why = f"  未饱和(K·[S]max={f['max_KS']:.2f})，只要求被标出"
        bad += not ok
        print(f"  v0 {truth[0]:.3f}->{f['v0']:.3f}  "
              f"k {truth[1]:6.3f}->{f['k']:6.3f} ({100*ek:4.1f}%)  "
              f"K {truth[2]:6.3f}->{f['K']:6.3f} ({100*eK:4.1f}%)  "
              f"{'ok' if ok else 'FAIL'}{why}")
    # the frozen method must stay reachable and stay weighted -- an unweighted
    # fallback wearing its name would make any comparison meaningless
    rng = np.random.default_rng(11)
    v = _synth(rng, 4000.0)
    f_ls = fit_one(CONC_T, v, duration=4000.0, method="ls")
    f_ml = fit_one(CONC_T, v, duration=4000.0, method="mle")
    f_auto = fit_one(CONC_T, v, duration=4000.0)
    c_neg = np.array([1, 2, 5, 10, 20, 50, 100], float)
    y_neg = model(c_neg, -0.02, 0.50, 0.05)
    f_neg = fit_one(c_neg, y_neg, duration=1e6)
    for name, ok in (
            ("auto defaults to the frozen Poisson-weighted least squares",
             f_auto["ok"] and not f_auto["is_mle"]),
            ("--method ls 走加权最小二乘（原冻结口径）",
             f_ls["ok"] and not f_ls["is_mle"] and "加权" in f_ls["method"]),
            ("--method mle 走似然", f_ml["ok"] and f_ml["is_mle"]),
            ("计数充足时两法的 k 相差 <5%",
             abs(f_ls["k"] - f_ml["k"]) / f_ml["k"] < 0.05),
            ("--method mle 缺时长时明确拒绝",
             not fit_one(CONC_T, v, method="mle")["ok"]),
            ("未知 method 明确拒绝",
             not fit_one(CONC_T, v, duration=4000.0, method="lsq")["ok"]),
            ("没有时长时最小二乘退回无权重并说明",
             "无权重" in fit_one(CONC_T, v, method="ls")["method"]),
            ("v0 is unconstrained and may fit below zero",
             f_neg["ok"] and f_neg["v0"] < 0),
            ("zero duration is rejected",
             not fit_one(CONC_T, v, duration=0)["ok"]),
            ("negative raw rate is rejected",
             not fit_one(CONC_T, -np.abs(v), duration=4000)["ok"])):
        bad += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {name}")

    for tag, cov in res["coverage"].items():
        ml, ls = res["bias"][tag]
        ok = 0.90 <= cov <= 0.99
        bad += not ok
        print(f"  {tag}: MLE profile 95% coverage {100*cov:5.1f}%  "
              f"（k 中位 似然 {ml:.3f} vs 加权最小二乘 {ls:.3f}，"
              f"真值 {TRUTH[1]:.3f}）  {'ok' if ok else 'FAIL'}")
    print(f"  {'所有自检通过' if not bad else f'{bad} 项未通过'}")
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="单颗粒 Langmuir 动力学拟合")
    ap.add_argument("csv", nargs="?", help="第一行浓度，其余每行一个颗粒")
    ap.add_argument("--conc", help="逗号分隔的浓度，覆盖 CSV 第一行")
    ap.add_argument("--duration", help="每个浓度的观测时长（秒）。一个数或逗号"
                                       "分隔的一串。给了才可按泊松误差加权")
    ap.add_argument("--out", default=".", help="输出目录")
    ap.add_argument("--no-v0", action="store_true",
                    help="不拟合背景，强制 v0=0（浓度点很少时用）")
    ap.add_argument("--baseline", choices=["none", "min", "zero"],
                    default="none",
                    help="敏感性检查用：none=不扣(默认，改为拟合 v0); "
                         "min=扣 0.95*最小值(原版做法); zero=扣零浓度点")
    ap.add_argument("--method", choices=["auto", "mle", "ls"], default="auto",
                    help="auto=泊松加权最小二乘(默认); mle=泊松最大似然+剖面区间; "
                         "ls=最小二乘（有时长则泊松加权）")
    ap.add_argument("--compare", action="store_true",
                    help="两种方法都跑一遍并对照，看这批数据上差别有多大")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)

    if a.selftest:
        return _run_selftest()

    if not a.csv:
        ap.error("需要一个 CSV，或用 --selftest")
    conc, rates = load_csv(a.csv)
    if a.conc:
        conc = np.array([float(x) for x in a.conc.split(",")], float)
    if len(conc) != rates.shape[1]:
        ap.error(f"浓度点 {len(conc)} 个，但每行有 {rates.shape[1]} 个速率")

    dur = None
    if a.duration:
        dur = np.array([float(x) for x in a.duration.split(",")], float)
        if dur.size == 1:
            dur = float(dur[0])
        elif dur.size != len(conc):
            ap.error(f"--duration 给了 {dur.size} 个，浓度点有 {len(conc)} 个")
    else:
        print("⚠ 没给 --duration：退回无权重最小二乘，置信区间只能当参考。"
              "把每个浓度的观测时长填上就能走泊松似然")
    if dur is None and (a.method == "mle" or a.compare):
        ap.error("--method mle 和 --compare 都需要 --duration")

    os.makedirs(a.out, exist_ok=True)
    print(f"{rates.shape[0]} 个颗粒 × {len(conc)} 个浓度"
          + (f"，基线处理: {a.baseline}" if a.baseline != "none" else ""))
    if a.compare:
        # the comparison writes nothing: it exists to answer "does the choice
        # matter here", and the answer belongs on screen next to the counts
        compare_methods(conc, rates, dur, not a.no_v0, a.baseline)
        print("\n（--compare 只做对照，不出图不写表；确定用哪个之后再跑一次）")
        return 0
    fits = fit_all(conc, rates, dur, not a.no_v0, a.baseline, a.method)
    res = summarise(fits)
    if not res:
        return 1

    plot(fits, conc, rates, os.path.join(a.out, "langmuir_per_particle.png"))
    summary_figure(res, os.path.join(a.out, "langmuir_summary.png"))
    hdr = ("particle,v0,v0_lo,v0_hi,k,k_lo,k_hi,K,K_lo,K_hi,kK,r2,rmse,n,"
           "K_Smax,baseline")
    rows = [[i + 1, f["v0"], f["v0_ci"][0], f["v0_ci"][1],
             f["k"], f["k_ci"][0], f["k_ci"][1],
             f["K"], f["K_ci"][0], f["K_ci"][1],
             f["kK"], f["r2"], f["rmse"], f["n"], f["max_KS"], f["baseline"]]
            for i, f in enumerate(fits) if f.get("ok")]
    np.savetxt(os.path.join(a.out, "langmuir_fit.csv"), np.array(rows),
               delimiter=",", header=hdr, comments="", fmt="%.6g")
    print(f"\n写出 {a.out}/langmuir_fit.csv, langmuir_per_particle.png, "
          f"langmuir_summary.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
