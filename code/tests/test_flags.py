"""Each filter enable flag, on real data."""
import os, sys
import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
os.chdir(CODE)
import safi_run, safi_detect as sd, safi_config as cfg


def main():
    ev, info = safi_run.run("100nmRZ", 7.0, 2400, 2500, quiet=True)
    C = sd.COL
    print(f"{len(ev)} fitted spots over {info['frames']} frames\n")

    base = cfg.event_filter()
    n_all = int(sd.apply_filter(ev, base).sum())
    old = {k: v for k, v in base.items() if k != "enabled"}   # pre-flag behaviour
    n_old = int(sd.apply_filter(ev, old).sum())
    r2_nan = int(np.isnan(ev[:, C["r2"]]).sum())
    ring_nan = int(np.isnan(ev[:, C["ring_ratio"]]).sum())

    print(f"默认(use_r2 关)       {n_all} 事件")
    print(f"改动前(r2>=-inf 生效) {n_old} 事件")
    print(f"r2 = NaN 的行 {r2_nan} 个 | ring_ratio = NaN 的行 {ring_nan} 个\n")

    NAMES = {"sigma": "sigma", "err": "定位误差", "intensity": "强度",
             "ellipticity": "椭率", "ring_ratio": "邻域比值", "r2": "r2",
             "sgmxy": "σxσy乘积", "sm": "单分子σ上限", "sgm_or_int": "σ|强度并集"}

    off = dict(base, enabled={k: False for k in base["enabled"]})
    n_off = int(sd.apply_filter(ev, off).sum())
    print(f"全部关闭       {n_off:5d}   （拟合数 {len(ev)}）")

    print("\n单独只开一条：")
    solo = {}
    for k, name in NAMES.items():
        e = {kk: (kk == k) for kk in base["enabled"]}
        solo[k] = int(sd.apply_filter(ev, dict(base, enabled=e)).sum())
        print(f"  {name:10s} {solo[k]:5d}   砍掉 {len(ev)-solo[k]:5d}")

    print("\n从默认组合里去掉一条：")
    drop = {}
    for k, name in NAMES.items():
        if not base["enabled"][k]:
            continue
        e = dict(base["enabled"]); e[k] = False
        drop[k] = int(sd.apply_filter(ev, dict(base, enabled=e)).sum())
        print(f"  关掉 {name:10s} {drop[k]:5d}   （默认 {n_all}，多留 {drop[k]-n_all}）")

    # r2_min is -inf and int_min 200 is below every fitted spot here, so those
    # two legitimately cut nothing at their default thresholds; a strict r2
    # (e.g. 0.5) is what killed 96% in the earlier test
    strict_r2 = int(sd.apply_filter(
        ev, dict(base, min_r2=0.5,
                 enabled={k: (k == "r2") for k in base["enabled"]})).sum())
    print(f"\nr2 下限改成 0.5 单独开：{strict_r2} / {len(ev)} 存活")

    # the three criteria carried over from FIL that the panel newly exposes
    sm = int(sd.apply_filter(ev, dict(
        base, enabled=dict(base["enabled"], sm=True))).sum())
    sm_tight = int(sd.apply_filter(ev, dict(
        base, sm_flt=150.0, enabled=dict(base["enabled"], sm=True))).sum())
    xy = int(sd.apply_filter(ev, dict(
        base, sgmxy=(0.0, 40000.0),
        enabled=dict(base["enabled"], sgmxy=True))).sum())
    union = int(sd.apply_filter(ev, dict(
        base, enabled=dict(base["enabled"], sgm_or_int=True))).sum())
    union_loose = int(sd.apply_filter(ev, dict(
        base, sgm_or_int=(100.0, 400.0),
        enabled=dict(base["enabled"], sgm_or_int=True))).sum())
    print(f"\n新增三条：")
    print(f"  SM_flt=400 开        {sm:5d}   （默认 {n_all}）")
    print(f"  SM_flt=150 开        {sm_tight:5d}")
    print(f"  σxσy < 40000 开      {xy:5d}")
    print(f"  σ|强度并集 100/900   {union:5d}")
    print(f"  σ|强度并集 100/400   {union_loose:5d}")

    checks = [
        ("默认组合与改动前完全一致", n_all == n_old),
        ("全部关闭 = 全部保留", n_off == len(ev)),
        ("SM_flt 收紧会砍掉更多", sm_tight < sm <= n_all),
        ("σxσy 上限收紧会砍掉事件", xy < n_all),
        ("σ|强度并集用原版数值不比 AND 更严", union >= n_all),
        ("并集放宽强度门槛会留下更多", union_loose >= union),
        ("形状类判据单独开都会砍事件",
         all(solo[k] < len(ev) for k in ("sigma", "err", "ellipticity",
                                         "ring_ratio"))),
        ("阈值本就是空刀的两条不砍",
         solo["intensity"] == len(ev) and solo["r2"] == len(ev)),
        ("关掉邻域比值会放进更多事件", drop.get("ring_ratio", 0) > n_all),
        ("r2 用严阈值会砍掉大部分", strict_r2 < 0.3 * len(ev)),
    ]
    print()
    bad = 0
    for n, ok in checks:
        print(f"  {'ok  ' if ok else 'FAIL'} {n}")
        bad += (not ok)
    print(f"\n{len(checks)-bad}/{len(checks)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
