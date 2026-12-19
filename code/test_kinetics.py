"""Batch 2: the kinetics core, migrated out of step4 and now testable.

    python test_kinetics.py

link_bursts had no test coverage while living in a step script, and it is the
function every kinetics number rests on. The cases below pin the behaviour that
was previously only implicit: which metric, which boundary, what happens on a
tie, and whether the answer depends on the order the caller passed the events.
"""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import safi_traj as st        # noqa: E402

checks = []


def ck(name, ok, note=""):
    checks.append((name, bool(ok), note))


def raises(fn, kind=Exception):
    try:
        fn()
    except kind:
        return True
    except Exception:
        return False
    return False


def lb(frames, xs, ys, inten=None, delta=100.0, passed=None):
    return st.link_bursts(frames, xs, ys, inten, delta, passed)


# --- degenerate inputs ----------------------------------------------------
b = lb([], [], [])
ck("空输入返回空结果", all(len(b[f]) == 0 for f in st.BURST_FIELDS))
ck("空输入字段齐全", set(b) == set(st.BURST_FIELDS))

b = lb([5], [100.0], [200.0], [7.0])
ck("单个事件 → 一个单帧 burst",
   len(b["frame_start"]) == 1 and b["n_frames"][0] == 1
   and b["frame_start"][0] == 5 and b["intensity_sum"][0] == 7.0)

# --- chaining and gaps ----------------------------------------------------
b = lb([3, 4, 5, 6], [100.0] * 4, [200.0] * 4, [1.0, 2.0, 3.0, 4.0])
ck("连续四帧链成一个 burst",
   len(b["n_frames"]) == 1 and b["n_frames"][0] == 4
   and b["frame_start"][0] == 3 and b["intensity_sum"][0] == 10.0)

b = lb([3, 4, 6, 7], [100.0] * 4, [200.0] * 4)
ck("中间缺帧必须断链",
   list(b["frame_start"]) == [3, 6] and list(b["n_frames"]) == [2, 2])

b = lb([3, 4], [100.0, 100.0 + 500], [200.0, 200.0])
ck("超出 delta 的相邻帧不连", len(b["n_frames"]) == 2)

# --- the distance metric and its boundary --------------------------------
D = 100.0
ck("逐轴切比雪夫：对角 (99,99) 连得上",
   len(lb([1, 2], [0.0, 99.0], [0.0, 99.0], delta=D)["n_frames"]) == 1)
ck("欧氏距离会算成 140 而这里仍连 → 确认不是欧氏",
   np.hypot(99.0, 99.0) > D)
ck("恰好等于 delta 不连（严格小于）",
   len(lb([1, 2], [0.0, D], [0.0, 0.0], delta=D)["n_frames"]) == 2)
ck("略小于 delta 连得上",
   len(lb([1, 2], [0.0, D - 1e-9], [0.0, 0.0], delta=D)["n_frames"]) == 1)
ck("单轴超出即断，即使另一轴为零",
   len(lb([1, 2], [0.0, 0.0], [0.0, D + 1], delta=D)["n_frames"]) == 2)

# --- one detection joins one chain ---------------------------------------
# two chains, one candidate in the next frame: exactly one may take it
b = lb([1, 1, 2], [0.0, 50.0, 25.0], [0.0, 0.0, 0.0], delta=D)
ck("两链争一个候选：只有一条接上",
   sorted(b["n_frames"].tolist()) == [1, 2])
ck("竞争后总事件数守恒", int(b["n_frames"].sum()) == 3)

# two chains, two candidates: each chain takes one, nobody doubles up
b = lb([1, 1, 2, 2], [0.0, 60.0, 5.0, 65.0], [0.0] * 4, delta=D)
ck("两链两候选：各接一条",
   sorted(b["n_frames"].tolist()) == [2, 2] and int(b["n_frames"].sum()) == 4)

# one chain, two candidates: it takes the nearer one and the other starts fresh
b = lb([1, 2, 2], [0.0, 10.0, 90.0], [0.0] * 3, delta=D)
ck("一链两候选：取更近的，另一个另起一条",
   sorted(b["n_frames"].tolist()) == [1, 2]
   # x_nm is the chain's *first* detection, so the joined one (10) never
   # appears here -- the old `10.0 in x_nm` was false and was being held up
   # by a trailing `or True`, which made the whole assertion vacuous.
   # What actually proves the claim: the burst left alone is the far one.
   and b["x_nm"][b["n_frames"] == 1].tolist() == [90.0])
ck("接上的是更近的那个",
   b["n_frames"][np.argmin(np.abs(b["x_nm"] - 0.0))] == 2)

# --- determinism ----------------------------------------------------------
rng = np.random.default_rng(0)
f = np.repeat(np.arange(30), 3)
xr = rng.uniform(0, 400, f.size)
yr = rng.uniform(0, 400, f.size)
ir = rng.uniform(1, 10, f.size)
ref = lb(f, xr, yr, ir, delta=D)
same = True
for seed in range(5):
    p = np.random.default_rng(seed).permutation(f.size)
    got = lb(f[p], xr[p], yr[p], ir[p], delta=D)
    same &= all(np.array_equal(ref[k], got[k]) for k in st.BURST_FIELDS)
ck("输入乱序不改变结果", same)

# exact ties must resolve the same way every time
tie = lb([1, 2, 2], [0.0, -30.0, 30.0], [0.0, 0.0, 0.0], delta=D)
tie2 = lb([1, 2, 2], [0.0, 30.0, -30.0], [0.0, 0.0, 0.0], delta=D)
ck("等距候选的处理是确定的",
   all(np.array_equal(tie[k], tie2[k]) for k in st.BURST_FIELDS))

# --- chunk boundaries -----------------------------------------------------
# step 3 splits the movie into chunks; a burst spanning a boundary must survive
# because linking runs on the merged, sorted array
part_a = ([248, 249, 250], [10.0] * 3, [10.0] * 3)
part_b = ([251, 252], [10.0] * 2, [10.0] * 2)
merged = lb(list(part_a[0]) + list(part_b[0]),
            list(part_a[1]) + list(part_b[1]),
            list(part_a[2]) + list(part_b[2]))
ck("跨分块边界的 burst 不被拆开",
   len(merged["n_frames"]) == 1 and merged["n_frames"][0] == 5)

# --- filter interaction: the defect this batch fixes ----------------------
frames = [10, 11, 12, 13, 14]
xs = ys = [50.0] * 5
mask = [True, True, False, True, True]      # 中间一帧未过形态筛选
b = lb(frames, xs, ys, passed=mask)
ck("筛选失败的续帧不截断 burst",
   len(b["n_frames"]) == 1 and b["n_frames"][0] == 5)
ck("记录该 burst 有几个事件过筛", b["n_pass"][0] == 4)
ck("首事件过筛 → burst 计入主统计", bool(b["first_pass"][0]))

b2 = lb(frames, xs, ys, passed=[False, True, True, True, True])
ck("首事件未过筛 → burst 不计入主统计",
   len(b2["n_frames"]) == 1 and not bool(b2["first_pass"][0])
   and b2["n_pass"][0] == 4)

# the old order (filter first, then link) would have split this into two
old_style = lb([f for f, m in zip(frames, mask) if m],
               [50.0] * 4, [50.0] * 4)
ck("对照：先筛后连确实会拆成两个",
   len(old_style["n_frames"]) == 2)

# --- particle assignment --------------------------------------------------
centres = np.array([[0.0, 0.0], [1000.0, 0.0]])
owner = st.assign_to_particles([10.0, 990.0, 5000.0], [0.0, 0.0, 0.0],
                               centres, 300.0)
ck("半径内归到最近的颗粒", list(owner) == [0, 1, -1])
ck("恰好在半径上算在内（闭区间）",
   st.assign_to_particles([300.0], [0.0], centres, 300.0)[0] == 0)
ck("略超半径即排除",
   st.assign_to_particles([300.001], [0.0], centres, 300.0)[0] == -1)
ck("颗粒归属用欧氏距离",
   st.assign_to_particles([212.0], [212.0], centres, 300.0)[0] == 0
   and st.assign_to_particles([250.0], [250.0], centres, 300.0)[0] == -1)
ck("没有颗粒时全部为 -1",
   list(st.assign_to_particles([1.0], [1.0], np.empty((0, 2)), 300.0)) == [-1])

# --- time quantities ------------------------------------------------------
tau_on, tau_off, s2s = st.burst_intervals([10, 20, 35], [2, 3, 1], 0.03)
ck("tau_on = 帧数 × 曝光", np.allclose(tau_on, [0.06, 0.09, 0.03]))
# burst 1 occupies frames 10,11 -> next starts at 20 -> 8 idle frames
ck("tau_off 从上一个 burst 结束算到下一个开始",
   np.allclose(tau_off, [(20 - 12) * 0.03, (35 - 23) * 0.03]))
ck("start-to-start 是起点间隔", np.allclose(s2s, [10 * 0.03, 15 * 0.03]))
ck("start-to-start = tau_off + 前一个 tau_on",
   np.allclose(s2s, tau_off + tau_on[:-1]))
ck("单个 burst 没有间隔", len(st.burst_intervals([5], [1], 0.03)[1]) == 0)
ck("burst_intervals 与输入顺序无关",
   np.allclose(st.burst_intervals([35, 10, 20], [1, 2, 3], 0.03)[1], tau_off))

# --- residence time from frame counts, on synthetic data with a known tau -
# Real data cannot answer this: nobody knows the true residence time, so a test
# on it could only check that nothing crashes.
# An arbitrary synthetic frame period, deliberately not the instrument's 50 ms:
# every check below is on the ratio tau/DT, so the estimator's correctness does
# not depend on which exposure the camera was set to. Do not "sync" it.
DT = 0.030


def simulate_frames(tau, n=60000, seed=0):
    """Burst starts at a uniform phase in a frame, lasts Exp(tau); count frames."""
    rng = np.random.default_rng(seed)
    t0 = rng.uniform(0, DT, n)
    return np.floor((t0 + rng.exponential(tau, n)) / DT).astype(int) + 1


worst_corrected = worst_naive = 0.0
for tau_true in (0.005, 0.010, 0.030, 0.060, 0.300):
    nf = simulate_frames(tau_true)
    corrected = st.dwell_tau(nf, DT)
    naive = nf.mean() * DT
    worst_corrected = max(worst_corrected, abs(corrected - tau_true) / tau_true)
    worst_naive = max(worst_naive, abs(naive - tau_true) / tau_true)
ck("去掉离散化后能复现已知 tau（5–300ms，偏倚 <2%）", worst_corrected < 0.02,
   f"最大偏倚 {100*worst_corrected:.1f}%")
ck("朴素的 均值×曝光 严重高估", worst_naive > 1.0,
   f"最大偏倚 {100*worst_naive:.0f}%")

nf30 = simulate_frames(0.030)
ck("平均帧数 = 1 + tau/曝光", abs(nf30.mean() - 2.0) < 0.02,
   f"{nf30.mean():.3f}")
ck("tau→0 时朴素估计仍给出一个曝光时间（地板效应）",
   abs(simulate_frames(1e-6).mean() * DT - DT) < 1e-3)
ck("修正后 tau→0 给出接近 0", st.dwell_tau(simulate_frames(1e-6), DT) < 0.001)

lo, hi = st.dwell_tau_bracket(nf30, DT)
ck("两种检出模型给出的区间包含真值", lo <= 0.030 <= hi + 1e-9,
   f"{lo*1000:.1f}–{hi*1000:.1f} ms")
ck("空输入返回 nan", np.isnan(st.dwell_tau([], DT)))

# --- exponential_fit: both estimators, at two sample sizes ---------------
# On clean continuous data with plenty of samples the histogram fit is fine --
# the gap between the two estimators seen on the real data came from
# discretisation, not from the fitting method. (It was 27.9 vs 33.8 ms when
# those runs were made under the wrong 30 ms exposure; both scale by 5/3 at the
# correct 50 ms, so the conclusion is unaffected -- it is about the ratio.)
# What does hurt the histogram fit is a small sample,
# where most bins are empty and are simply dropped from the log-linear fit.
rng2 = np.random.default_rng(1)
for tau_true in (0.05, 0.20):
    d = rng2.exponential(tau_true, 20000)
    r = st.exponential_fit(d / DT, DT)      # 函数内部按 帧数×曝光 还原
    ck(f"样本充足 tau={tau_true*1000:.0f}ms：均值无偏",
       abs(r["mean"] - tau_true) / tau_true < 0.03, f"{r['mean']*1000:.1f} ms")
    ck(f"样本充足 tau={tau_true*1000:.0f}ms：直方图拟合也够准",
       abs(r["tau"] - tau_true) / tau_true < 0.10, f"{r['tau']*1000:.1f} ms")

err_mean, err_hist = [], []
for seed in range(40):
    d = np.random.default_rng(seed).exponential(0.10, 40)   # 小样本
    r = st.exponential_fit(d / DT, DT)
    if r and np.isfinite(r["tau"]):
        err_mean.append(abs(r["mean"] - 0.10) / 0.10)
        err_hist.append(abs(r["tau"] - 0.10) / 0.10)
ck("小样本时直方图拟合明显更不稳",
   np.median(err_hist) > 1.5 * np.median(err_mean),
   f"中位相对误差 拟合 {100*np.median(err_hist):.0f}% vs "
   f"均值 {100*np.median(err_mean):.0f}%")
ck("样本太少时返回 None 而不是硬凑一个数",
   st.exponential_fit(np.arange(5), DT) is None)

# --- spatial enrichment ---------------------------------------------------
# 这一组里最要紧的是「事件随机时富集必须 ≈ 1」。如果框架自己会造出富集，
# 它印过的每个倍数都可疑——和 ml/benchmark.py 的自检是同一条原则。
SHAPE = (512, 512)
PX = 177.8
RAD = 300.0

rng4 = np.random.default_rng(7)
cen_px = st.random_centres(200, SHAPE, 6, np.random.default_rng(11))
ck("随机布点数目正确", len(cen_px) == 200, f"{len(cen_px)}")
ck("随机布点避开边界",
   cen_px.min() >= 8 and cen_px.max() <= 512 - 8,
   f"[{cen_px.min():.1f}, {cen_px.max():.1f}]")
_d = np.hypot(*(cen_px[:, None, :] - cen_px[None, :, :]).T)
np.fill_diagonal(_d, np.inf)
ck("随机布点满足最小间距", _d.min() >= 6, f"最近 {_d.min():.2f} px")
_d_cheb = np.max(np.abs(cen_px[:, None, :] - cen_px[None, :, :]), axis=2)
np.fill_diagonal(_d_cheb, np.inf)
ck("随机布点使用与真实挑点一致的逐轴最小间距",
   _d_cheb.min() >= 6, f"最近 {_d_cheb.min():.2f} px")
ck("同种子给出同一批点",
   np.array_equal(cen_px, st.random_centres(200, SHAPE, 6,
                                            np.random.default_rng(11))))

cen_nm = cen_px[:, ::-1] * PX

# 1) 事件与颗粒无关：富集必须 ≈ 1
#
# 这条要收紧到什么程度，是可以先算出来的，不该靠试。200 个颗粒、半径 300 nm、
# 512x512 视野里的覆盖率约 0.73%，所以命中数 ~= 0.0073 x n_events，
# 相对涨落 ~ 1/sqrt(命中数)。4000 个事件只命中约 29 个 -> 19% 的噪声，
# 单次颗粒实现偏离中位 25% 属正常（第一版就是这么假失败的）。
# 加大事件数把计数噪声压到 ~7%，再对三次独立的颗粒实现取中位，
# 消掉"拿单次抽签去比中位数"这一项。
xr = rng4.uniform(8 * PX, (512 - 8) * PX, 20000)
yr = rng4.uniform(8 * PX, (512 - 8) * PX, 20000)
enr = []
for s in (11, 12, 13):
    c = st.random_centres(200, SHAPE, 6, np.random.default_rng(s))[:, ::-1] * PX
    enr.append(st.spatial_enrichment(xr, yr, c, RAD, SHAPE, PX,
                                     n_draws=30, seed=3)["enrichment"])
ck("事件随机时富集 ≈ 1（框架不制造富集）",
   0.85 < float(np.median(enr)) < 1.18,
   f"三次实现 {', '.join(f'{e:.3f}' for e in enr)}  中位 {np.median(enr):.3f}")

r_null = st.spatial_enrichment(xr, yr, cen_nm, RAD, SHAPE, PX, n_draws=60, seed=3)
ck("随机情形下 1 落在区间内",
   r_null["enrichment_lo"] <= 1.0 <= r_null["enrichment_hi"],
   f"[{r_null['enrichment_lo']:.2f}, {r_null['enrichment_hi']:.2f}]")
ck("随机情形的随机化检验不显著", r_null["randomization_p"] > 0.05,
   f"p={r_null['randomization_p']:.3g}")

# 2) 事件贴在颗粒上：富集必须远大于 1
idx = rng4.integers(0, len(cen_nm), 4000)
xc = cen_nm[idx, 0] + rng4.normal(0, 80, 4000)
yc = cen_nm[idx, 1] + rng4.normal(0, 80, 4000)
r_hit = st.spatial_enrichment(xc, yc, cen_nm, RAD, SHAPE, PX, n_draws=60, seed=3)
ck("事件集中在颗粒上时富集远大于 1", r_hit["enrichment"] > 10,
   f"{r_hit['enrichment']:.1f}x（观测 {r_hit['observed']:.3f} vs "
   f"随机 {r_hit['null_median']:.4f}）")
ck("事件集中在颗粒上时随机化检验显著", r_hit["randomization_p"] < 0.05,
   f"p={r_hit['randomization_p']:.3g}")
ck("两种情形的观测命中率确实不同",
   r_hit["observed"] > 5 * r_null["observed"],
   f"{r_hit['observed']:.3f} vs {r_null['observed']:.3f}")

# 3) 边界条件
ck("没有事件时不报数", st.spatial_enrichment([], [], cen_nm, RAD, SHAPE, PX)["ok"]
   is False)
ck("没有颗粒时不报数",
   st.spatial_enrichment(xr, yr, np.empty((0, 2)), RAD, SHAPE, PX)["ok"] is False)
ck("同种子结果可复现",
   st.spatial_enrichment(xr, yr, cen_nm, RAD, SHAPE, PX, n_draws=20,
                         seed=5)["enrichment"]
   == st.spatial_enrichment(xr, yr, cen_nm, RAD, SHAPE, PX, n_draws=20,
                            seed=5)["enrichment"])

# 4) 半径越大，观测与随机都升，但富集应当下降——半径大到覆盖全场时无从区分
r_small = st.spatial_enrichment(xc, yc, cen_nm, RAD / 3, SHAPE, PX, n_draws=40, seed=3)
r_big = st.spatial_enrichment(xc, yc, cen_nm, RAD * 6, SHAPE, PX, n_draws=40, seed=3)
ck("半径放大会稀释富集", r_small["enrichment"] > r_big["enrichment"],
   f"{r_small['enrichment']:.1f}x -> {r_big['enrichment']:.1f}x")

# --- per-particle series must not be flattened ---------------------------
# Pooling every particle's waiting times into one sequence splices unrelated
# series together; the joins manufacture correlation that is not there.
import step7_autocorr as s7        # noqa: E402

rng3 = np.random.default_rng(2)
# 20 particles, each with independent waiting times but a different mean --
# exactly the situation where pooling creates a spurious signal
series = []
for i in range(20):
    mean_i = 0.5 + 2.0 * rng3.random()
    v = rng3.exponential(mean_i, 60)
    series.append({"particle": i, "n": 60, "tau_off": v, "tau_on": v,
                   "n_frames": np.ones(60, int)})
m = s7.mean_autocorr(series, "tau_off", 20, 20)
pooled = st.waiting_autocorr(np.concatenate([s["tau_off"] for s in series]), 20)
ck("逐颗粒平均：独立序列 C(1) 接近 0", abs(m["mean"][1]) < 0.08,
   f"{m['mean'][1]:+.3f}")
ck("合并成一条序列会造出虚假相关", abs(pooled[1, 1]) > 2 * abs(m["mean"][1]),
   f"合并 {pooled[1,1]:+.3f} vs 逐颗粒 {m['mean'][1]:+.3f}")
ck("C(0) 恒为 1", abs(m["mean"][0] - 1.0) < 1e-9)
ck("统计了参与平均的颗粒数", m["n_particles"] == 20)

# a genuinely correlated series must still be detected
ar = []
for i in range(20):
    v = np.zeros(60)
    v[0] = rng3.exponential(1.0)
    for t in range(1, 60):
        v[t] = 0.7 * v[t - 1] + 0.3 * rng3.exponential(1.0)
    ar.append({"particle": i, "n": 60, "tau_off": v, "tau_on": v,
               "n_frames": np.ones(60, int)})
m_ar = s7.mean_autocorr(ar, "tau_off", 20, 20)
ck("真有记忆时能测出来 (AR 0.7)", m_ar["mean"][1] > 0.4,
   f"C(1)={m_ar['mean'][1]:+.3f}")
ck("序列太短的颗粒被排除",
   s7.mean_autocorr([{"tau_off": np.arange(3.0)}], "tau_off", 20, 20) is None)

# the error bar is estimated across particles, so a handful of them cannot
# support a significance claim -- guard the bar, not just the sequence length
ck("颗粒数不足时不返回结果（标准误无意义）",
   s7.mean_autocorr(series[:3], "tau_off", 20, 20, min_particles=10) is None)
ck("颗粒数足够时正常返回",
   s7.mean_autocorr(series, "tau_off", 20, 20, min_particles=10) is not None)

# a significantly negative C(1) is a finding, not "nothing" -- the verdict must
# be two-sided. Build an anti-correlated series and check it is not dismissed.
anti = []
for i in range(20):
    d = np.zeros(60)
    for t in range(1, 60):           # AR(-0.7)：长的之后倾向于短的
        d[t] = -0.7 * d[t - 1] + 0.3 * rng3.normal()
    anti.append({"tau_off": 1.0 + d})
m_anti = s7.mean_autocorr(anti, "tau_off", 20, 20, 10)
ck("交替长短的序列测出负相关", m_anti["mean"][1] < -0.2,
   f"C(1)={m_anti['mean'][1]:+.3f}")

# --- super-resolution rendering ------------------------------------------
import safi_recon as sr        # noqa: E402

rows, rinfo = sr.selftest()
ck("渲染宽度 = 定位精度 × sqrt(2)",
   all(abs(got - want) / want < 0.05 for _, got, want in rows),
   " ".join(f"{p:.0f}→{g:.0f}nm" for p, g, _ in rows))
ck("总强度守恒（每个定位点权重 1）", abs(rinfo["sum"] - rinfo["n"]) < 1)

# rendering must not move anything: the centroid stays where the data is
xs = np.array([1000.0, 1000.0, 1000.0])
ys = np.array([2000.0, 2000.0, 2000.0])
img, info = sr.reconstruct(xs, ys, np.full(3, 40.0), px_nm=10.0,
                           extent=(0.0, 0.0, 2000.0, 4000.0))
rr, cc = np.mgrid[0:img.shape[0], 0:img.shape[1]]
tot = img.sum()
ck("渲染不移动位置",
   abs((img * cc).sum() / tot * 10.0 - 1000.0) < 15
   and abs((img * rr).sum() / tot * 10.0 - 2000.0) < 15)

# a wider precision must render wider -- that is the whole point of the mode
n = 3000
rng4 = np.random.default_rng(3)
tight = sr.reconstruct(rng4.normal(1000, 15, n), rng4.normal(1000, 15, n),
                       np.full(n, 15.0), 10.0,
                       extent=(0.0, 0.0, 2000.0, 2000.0))[0]
loose = sr.reconstruct(rng4.normal(1000, 15, n), rng4.normal(1000, 15, n),
                       np.full(n, 90.0), 10.0,
                       extent=(0.0, 0.0, 2000.0, 2000.0))[0]
ck("精度差的点渲染得更散", tight.max() > 2 * loose.max())

# fixed mode ignores the per-point precision, as the MATLAB does
f1 = sr.reconstruct(xs, ys, np.full(3, 20.0), 10.0, mode="fixed",
                    fixed_sigma_nm=50.0, extent=(0., 0., 2000., 4000.))[0]
f2 = sr.reconstruct(xs, ys, np.full(3, 90.0), 10.0, mode="fixed",
                    fixed_sigma_nm=50.0, extent=(0., 0., 2000., 4000.))[0]
ck("fixed 模式忽略逐点精度（复现原版）", np.allclose(f1, f2))
ck("同样的输入 precision 模式则不同",
   not np.allclose(
       sr.reconstruct(xs, ys, np.full(3, 20.0), 10.0,
                      extent=(0., 0., 2000., 4000.))[0],
       sr.reconstruct(xs, ys, np.full(3, 90.0), 10.0,
                      extent=(0., 0., 2000., 4000.))[0]))

ck("空输入不崩", sr.reconstruct([], [], [], 20.0)[1]["n"] == 0)
ck("网格过大时明确报错而不是耗尽内存",
   raises(lambda: sr.reconstruct([0.0, 1e7], [0.0, 1e7], [30.0, 30.0], 1.0),
          MemoryError))
ck("指定 extent 时两个数据集落在同一画布",
   sr.reconstruct([10.0], [10.0], [30.0], 20.0,
                  extent=(0., 0., 1000., 1000.))[0].shape ==
   sr.reconstruct([900.0], [900.0], [30.0], 20.0,
                  extent=(0., 0., 1000., 1000.))[0].shape)

# --- the two rates are separate names ------------------------------------
ck("burst_rate 与 trace_rate 是两个函数",
   st.burst_rate is not st.trace_rate)
ck("burst_rate = 数量 / 时长", st.burst_rate(30, 60.0) == 0.5)
ck("trace_rate = 数量 / 时长", st.trace_rate(30, 60.0) == 0.5)
ck("时长为 0 时返回 nan",
   np.isnan(st.burst_rate(5, 0.0)) and np.isnan(st.trace_rate(5, 0.0)))
ck("模块里没有无限定词的 rate 函数",
   not any(n == "rate" for n in dir(st)))

# --- exponential_test: tau by likelihood, and whether one tau fits at all ---
#
# step 7's config key is called exp_fit_min_events, but until now nothing did an
# exponential anything -- it gated a bracket on tau_on. tau_on cannot support
# the question (80% of bursts are one frame, so its distribution is the frame
# grid); tau_off can.
_rng = np.random.default_rng(4)

e = st.exponential_test(_rng.exponential(2.0, 400))
ck("单指数样本：tau 落在真值附近", abs(e["tau"] - 2.0) < 0.3, f"{e['tau']:.3f}")
ck("单指数样本：区间盖住真值",
   e["tau_ci"][0] <= 2.0 <= e["tau_ci"][1],
   f"[{e['tau_ci'][0]:.2f}, {e['tau_ci'][1]:.2f}]")
ck("单指数样本：判为单指数", e["single_exponential"], f"CV {e['cv']:.2f}")

mix = np.concatenate([_rng.exponential(1.0, 200), _rng.exponential(10.0, 200)])
m = st.exponential_test(mix)
ck("两种速率混合：CV 高于零假设区间，判为混合",
   not m["single_exponential"] and m["cv"] > m["cv_null"][1], m["shape"])

g = st.exponential_test(_rng.gamma(4.0, 0.5, 400))
ck("伽马(k=4)：CV 低于零假设区间，判为不应期/多步",
   not g["single_exponential"] and g["cv"] < g["cv_null"][0], g["shape"])

ck("样本太少返回 None", st.exponential_test([1.0, 2.0, 3.0]) is None)
ck("零假设区间随 n 收窄",
   (st.exponential_test(_rng.exponential(2, 20))["cv_null"][1]
    - st.exponential_test(_rng.exponential(2, 20))["cv_null"][0])
   > (st.exponential_test(_rng.exponential(2, 400))["cv_null"][1]
      - st.exponential_test(_rng.exponential(2, 400))["cv_null"][0]))

# the reason the likelihood replaced the histogram fit, as a measurement rather
# than an assertion: regressing log(counts) on bin centre weights a bin holding
# 2 events like one holding 200
_mle, _hist = [], []
for _ in range(120):
    d = _rng.exponential(2.0, 150)
    _mle.append(st.exponential_test(d, n_boot=1)["tau"])
    h = st.exponential_fit(d, 1.0)
    if h and np.isfinite(h["tau"]):
        _hist.append(h["tau"])
_bm = abs(np.median(_mle) - 2.0)
_bh = abs(np.median(_hist) - 2.0)
ck("最大似然比直方图拟合更接近真值", _bm < _bh,
   f"偏差 {_bm:.3f} vs {_bh:.3f}")
ck("最大似然的离散度也更小", np.std(_mle) < np.std(_hist),
   f"{np.std(_mle):.3f} vs {np.std(_hist):.3f}")

# --------------------------------------------------------------------------
bad = 0
for name, ok, note in checks:
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"   {note}" if note else ""))
    bad += (not ok)
print(f"\n{len(checks)-bad}/{len(checks)} passed")
sys.exit(1 if bad else 0)
