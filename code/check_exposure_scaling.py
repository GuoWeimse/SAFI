"""WP1 的对照检验：同一份事件目录，只改 exp_time，验证标度关系是精确的。

拿来历不明的旧产物当对照是不成立的（它们没记录自己用的参数，见
archive/30ms-era/WHY.md）。所以对照自己造：跑两次 step4，除了 exp_time
之外一切相同，然后检查

    速率之比  = 0.03/0.05 = 0.600000
    时间之比  = 0.05/0.03 = 1.666667
    不含时间量纲的量完全相同

这个检验能失败——如果 exp_time 漏传到某个分支、或某处把曝光写死了，
比值就不会精确。所以它有信息量。

    python check_exposure_scaling.py
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safi_config as cfg          # noqa: E402

OUT = cfg.out_dir()
RTOL = 1e-12          # 这是纯乘法，浮点误差应当在机器精度量级
ok_all = True


def ck(name, cond, detail=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"  [{'ok ' if cond else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))


def collect(ds):
    """本数据集的 bursts 产物，按 duration 分组。"""
    found = {}
    for p in sorted(glob.glob(os.path.join(OUT, f"bursts_{ds}_th*.npz"))):
        d = np.load(p, allow_pickle=True)
        if "duration" not in d:
            continue
        found.setdefault(round(float(d["duration"]), 6), []).append(
            (os.path.basename(p), d))
    return found


def run_checks(lo_dur, hi_dur, name_lo, d_lo, name_hi, d_hi):
    print(f"  0.03 -> {name_lo}  duration={lo_dur}")
    print(f"  0.05 -> {name_hi}  duration={hi_dur}")

    ck("duration 之比 = 5/3", np.isclose(hi_dur / lo_dur, 5 / 3, rtol=RTOL),
       f"{hi_dur / lo_dur:.15f}")

    # 不含时间量纲的量必须完全相同
    for key in ("all_bursts", "first_pass", "n_pass", "centres"):
        if key in d_lo and key in d_hi:
            a, b = d_lo[key], d_hi[key]
            ck(f"{key} 完全相同",
               a.shape == b.shape and np.array_equal(a, b), f"shape={a.shape}")

    pp_lo, pp_hi = d_lo["per_particle"], d_hi["per_particle"]
    cols = [str(c) for c in d_lo["per_particle_columns"]]
    ck("per_particle 形状相同", pp_lo.shape == pp_hi.shape, f"{pp_lo.shape}")
    if pp_lo.shape == pp_hi.shape and pp_lo.size:
        r_lo = pp_lo[:, cols.index("burst_rate")]
        r_hi = pp_hi[:, cols.index("burst_rate")]
        nz = r_lo > 0
        if nz.any():
            ratio = r_hi[nz] / r_lo[nz]
            ck("burst_rate 之比恒为 0.6", np.allclose(ratio, 0.6, rtol=RTOL),
               f"min={ratio.min():.15f} max={ratio.max():.15f}")
        i_n = cols.index("n_bursts")
        ck("n_bursts 完全相同", np.array_equal(pp_lo[:, i_n], pp_hi[:, i_n]))

        for tname in ("mean_tau_on", "mean_tau_off"):
            i_t = cols.index(tname)
            t_lo, t_hi = pp_lo[:, i_t], pp_hi[:, i_t]
            m = np.isfinite(t_lo) & np.isfinite(t_hi) & (t_lo > 0)
            if m.any():
                ratio = t_hi[m] / t_lo[m]
                ck(f"{tname} 之比恒为 5/3", np.allclose(ratio, 5 / 3, rtol=RTOL),
                   f"min={ratio.min():.15f} max={ratio.max():.15f}  n={m.sum()}")

    for tname in ("tau_off", "start_to_start"):
        if tname in d_lo and tname in d_hi:
            a, b = np.atleast_1d(d_lo[tname]), np.atleast_1d(d_hi[tname])
            if a.shape == b.shape and a.size:
                m = a > 0
                if m.any():
                    ratio = b[m] / a[m]
                    ck(f"{tname} 之比恒为 5/3",
                       np.allclose(ratio, 5 / 3, rtol=RTOL),
                       f"n={m.sum()}  max偏差={np.abs(ratio - 5/3).max():.3e}")
            else:
                ck(f"{tname} 形状相同", False, f"{a.shape} vs {b.shape}")

    # 富集是无量纲量，整条计算链上没有 exp_time —— 所以它不该"按比例变"，
    # 而是必须一模一样。这是比 5/3 更强的约束，也更容易被无意打破：
    # 只要有人把时间量掺进随机对照，这条立刻挂。
    if "enrichment" in d_lo and "enrichment" in d_hi:
        e_lo, e_hi = d_lo["enrichment"].item(), d_hi["enrichment"].item()
        ck("富集结果完全相同（无量纲，与曝光无关）", e_lo == e_hi,
           f"{e_lo.get('enrichment', '—')} vs {e_hi.get('enrichment', '—')}")


def check_step5():
    """step5 的标度：速率 x0.6、on 时长 x5/3、p 值不变。"""
    print("\n=== step5 配对比较 ===")
    found = {}
    for p in sorted(glob.glob(os.path.join(OUT, "paired_comparison_*.npz"))):
        d = np.load(p, allow_pickle=True)
        if "duration" in d:
            found.setdefault(round(float(d["duration"]), 6), []).append(
                (os.path.basename(p), d))
    if len(found) < 2:
        print(f"  只找到 {len(found)} 个不同 duration 的产物，需要两个")
        return False
    durs = sorted(found)
    for dur in (durs[0], durs[-1]):
        if len(found[dur]) > 1:
            print(f"  ✗ duration={dur} 下有 {len(found[dur])} 份，先清理过期谱系")
            return False
    name_lo, d_lo = found[durs[0]][0]
    name_hi, d_hi = found[durs[-1]][0]
    print(f"  0.03 -> {name_lo}\n  0.05 -> {name_hi}")

    ok = True

    def ck5(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'ok ' if cond else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))

    for key in ("trace_rate_signal", "trace_rate_control"):
        a, b = d_lo[key], d_hi[key]
        m = a > 0
        if m.any():
            ratio = b[m] / a[m]
            ck5(f"{key} 之比恒为 0.6", np.allclose(ratio, 0.6, rtol=RTOL),
                f"max偏差={np.abs(ratio - 0.6).max():.3e}")
    for key in ("on_signal", "on_control"):
        a, b = d_lo[key], d_hi[key]
        m = np.isfinite(a) & np.isfinite(b) & (a > 0)
        if m.any():
            ratio = b[m] / a[m]
            ck5(f"{key} 之比恒为 5/3", np.allclose(ratio, 5 / 3, rtol=RTOL),
                f"n={m.sum()}  max偏差={np.abs(ratio - 5/3).max():.3e}")

    # 计数与噪声不含时间量纲
    for key in ("on_count_signal", "on_count_control", "noise_signal",
                "noise_control", "centres", "shift"):
        if key in d_lo and key in d_hi:
            ck5(f"{key} 完全相同", np.array_equal(d_lo[key], d_hi[key]))

    # D-005 的回归守卫：p 曾经会随曝光动，因为它是对两个舍入过的商相减做的。
    # 现在对整数计数做，必须逐位相同——不是"接近"。
    p_lo, p_hi = float(d_lo["p_value"]), float(d_hi["p_value"])
    ck5("Wilcoxon p 逐位相同（D-005 回归守卫）", p_lo == p_hi,
        f"{p_lo:.15e} vs {p_hi:.15e}")
    return ok


for ds in cfg.get("datasets"):
    print(f"\n=== {ds} ===")
    found = collect(ds)
    if len(found) < 2:
        print(f"  只找到 {len(found)} 个不同 duration 的产物，需要两个。"
              f"  现有: {sorted(found)}")
        ok_all = False
        continue

    durs = sorted(found)
    lo_dur, hi_dur = durs[0], durs[-1]

    # 同一个 duration 下有多份，说明目录里混着不同谱系的产物（比如某个 step 的
    # ALGO_VERSION 升过，旧的还躺在那里）。默默挑第一个就会把两代的数字并进
    # 同一张表——这正是指纹层要防的事，靠文件名 glob 绕过它就会重新踩上。
    # 实际踩过一次：修 D-005 之后 output 里同时存在 step5 v1 与 v2 谱系的
    # bursts，按文件名排序恰好一个挑到新的、一个挑到旧的，两代数字并成了一张表。
    conflict = False
    for dur in (lo_dur, hi_dur):
        if len(found[dur]) > 1:
            names = ", ".join(n for n, _ in found[dur])
            print(f"  ✗ duration={dur} 下有 {len(found[dur])} 份产物，无法确定用哪个：")
            print(f"      {names}")
            print("      先把过期谱系的产物移出 output（参考 archive/pre-D005/）")
            ok_all = False
            conflict = True
    if conflict:
        continue

    run_checks(lo_dur, hi_dur, found[lo_dur][0][0], found[lo_dur][0][1],
               found[hi_dur][0][0], found[hi_dur][0][1])

ok_all &= check_step5()

print("\n" + ("全部通过：曝光只以标度的方式进入结果，没有别的路径。"
              if ok_all else
              "有失败项——先读上面的原因，不要直接改判据。"))
sys.exit(0 if ok_all else 1)
