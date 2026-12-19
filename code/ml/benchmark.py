"""Does the raw pixel data carry more than the eight hand-crafted features?

    python benchmark.py                 # 全部四组 + 批次对照
    python benchmark.py --selftest      # 合成数据自检，不需要真实影片

Four arms on identical time-blocked splits, so the numbers are comparable:

  1. hand-crafted features + gradient boosting  -- the pipeline's current
     information, and the baseline to beat
  2. raw pixels, single frame
  3. raw pixels, +-1 frame
  4. 3 combined with 1 by rank averaging -- does the tabular view still add
     anything once the network sees the pixels?

plus the control that decides whether any of it means anything:

  0. the +-1 frame network on patches containing no detection at all

Read arm 0 first. Everything above it is only worth as much as the gap between
them.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import models                                                # noqa: E402
import patches                                               # noqa: E402
import safi_console                                          # noqa: E402

safi_console.setup()


def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def _folds(y, groups, n=5):
    from sklearn.model_selection import GroupKFold
    return list(GroupKFold(n).split(np.zeros(len(y)), y, groups))


def batch_floor(P_bg, y_bg, F_bg, n_splits=5, seed=0, log=print):
    """AUC on empty patches: how much of any result is 'which movie is this'."""
    Pn = models.normalise(P_bg)
    grp = models.time_blocks(F_bg)
    net = models.Net(Pn.shape[1], seed=seed)
    a = [_auc(y_bg[te], net.fit_predict(Pn, y_bg, tr, te))
         for tr, te in _folds(y_bg, grp, n_splits)]
    a = np.array(a)
    log(f"  批次对照（空白 patch）      AUC = {a.mean():.3f} ± {a.std():.3f}")
    return a


def ceiling(y, fp_fraction=None, log=print):
    """Best AUC any classifier could reach, given the positives are a mixture.

    The substrate movie contains false positives at roughly the control's rate,
    so a perfect real-event detector would still rank that fraction of the
    positive class alongside the negatives. Quoting a raw AUC without this
    invites reading 0.78 as "22% short of solved" when it is closer to 85% of
    what is reachable.
    """
    if fp_fraction is None:
        n_pos, n_neg = float(y.sum()), float((1 - y).sum())
        # control rate applies to the same field for the same duration, so the
        # count itself is the estimate of how many positives are spurious
        fp_fraction = min(n_neg / max(n_pos, 1.0), 0.99)
    pure = 1.0 - fp_fraction
    ceil = 0.5 + 0.5 * pure
    log(f"  样品组约 {100*fp_fraction:.0f}% 是假阳性 → 理论天花板 AUC ≈ {ceil:.3f}")
    return ceil, fp_fraction


def run(d, n_splits=5, seed=0, log=print):
    from scipy.stats import rankdata

    P, X, y, F = d["P"], d["X"], d["y"], d["F"]
    Pn = models.normalise(P)
    grp = models.time_blocks(F)
    folds = _folds(y, grp, n_splits)

    res = {k: [] for k in ("手工特征 + 梯度提升", "原始像素 CNN（单帧）",
                           "原始像素 CNN（±1 帧）", "像素 CNN + 手工特征")}
    mid = Pn.shape[1] // 2
    for j, (tr, te) in enumerate(folds):
        p_g = models.gbdt_fit_predict(X, y, tr, te, seed)
        res["手工特征 + 梯度提升"].append(_auc(y[te], p_g))

        p1 = models.Net(1, seed=seed).fit_predict(Pn[:, [mid]], y, tr, te)
        res["原始像素 CNN（单帧）"].append(_auc(y[te], p1))

        p3 = models.Net(Pn.shape[1], seed=seed).fit_predict(Pn, y, tr, te)
        res["原始像素 CNN（±1 帧）"].append(_auc(y[te], p3))

        res["像素 CNN + 手工特征"].append(
            _auc(y[te], rankdata(p3) + rankdata(p_g)))
        log(f"    折 {j+1}/{len(folds)}  特征 {res['手工特征 + 梯度提升'][-1]:.3f}"
            f"   ±1帧 {res['原始像素 CNN（±1 帧）'][-1]:.3f}", flush=True)
    return {k: np.array(v) for k, v in res.items()}


def report(res, floor, ceil, log=print):
    log("\n" + "-" * 62)
    log(f"  {'批次对照（空白 patch）':<26s} AUC = {floor.mean():.3f} "
        f"± {floor.std():.3f}   ← 先读这行")
    for k, v in res.items():
        log(f"  {k:<26s} AUC = {v.mean():.3f} ± {v.std():.3f}")
    log(f"  {'理论天花板':<26s} AUC ≈ {ceil:.3f}")
    log("-" * 62)
    best = max(res.values(), key=lambda v: v.mean()).mean()
    span = max(ceil - 0.5, 1e-6)
    log(f"  最好的一组吃掉了可用区分度的 {100*(best-0.5)/span:.0f}%"
        f"（手工特征 {100*(res['手工特征 + 梯度提升'].mean()-0.5)/span:.0f}%）")
    if floor.mean() > 0.60:
        log(f"  ★ 批次对照 {floor.mean():.3f} 明显高于 0.5 —— 上面的数字里有"
            f"相当一部分是'认出这是哪部影片'，不能当作真事件的区分度")
    else:
        log(f"  ★ 批次对照接近 0.5，说明两片的背景/相机状态几乎一致，"
            f"上面的提升是真信号")


# ------------------------------------------------------------------ selftest

def selftest(seed=0, log=print):
    """Synthetic check that the harness neither loses nor invents signal.

    Two cases, and the second matters more:

    * a patch set where the positives really do contain a faint PSF -- the
      network must find it, or the harness is broken
    * a patch set where the two classes are the same noise with no difference
      whatsoever -- the network must score ~0.5, or the harness manufactures
      significance and every number it has ever printed is suspect
    """
    rng = np.random.default_rng(seed)
    n, ctx, sz = 700, 3, 13
    yy = np.r_[np.ones(n), np.zeros(n)]
    frames = rng.integers(0, 4000, 2 * n)

    def blank():
        return rng.normal(500, 12, (2 * n, ctx, sz, sz)).astype(np.float32)

    gy, gx = np.mgrid[0:sz, 0:sz]
    psf = np.exp(-(((gy - 6) ** 2 + (gx - 6) ** 2) / (2 * 1.4 ** 2)))

    P_sig = blank()
    P_sig[:n, ctx // 2] += (35 * psf).astype(np.float32)      # only positives
    P_nul = blank()                                           # nothing at all

    out = {}
    for tag, P in (("有信号", P_sig), ("无信号", P_nul)):
        Pn = models.normalise(P)
        grp = models.time_blocks(frames)
        net = models.Net(ctx, epochs=25, seed=seed)
        a = np.array([_auc(yy[te], net.fit_predict(Pn, yy, tr, te))
                      for tr, te in _folds(yy, grp, 3)])
        out[tag] = a.mean()
    return out


def _run_selftest():
    r = selftest()
    checks = [("注入 PSF 时能找出来（AUC > 0.9）", r["有信号"] > 0.9,
               f"{r['有信号']:.3f}"),
              ("两类完全相同时不产生信号（AUC < 0.6）", r["无信号"] < 0.6,
               f"{r['无信号']:.3f}"),
              ("blank patch rejects detections in neighbouring context frames",
               not patches._blank_at(10, 20, 20,
                                     {9: np.array([[20, 20]])}), ""),
              ("blank patch accepts a genuinely empty location",
               patches._blank_at(10, 20, 20,
                                 {10: np.array([[40, 40]])}), "")]
    bad = 0
    for name, ok, note in checks:
        bad += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {name}   {note}")
    print(f"  {'评测框架自检通过' if not bad else f'{bad} 项未通过'}")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description="手工特征 vs 原始像素")
    ap.add_argument("--signal", default="100nmRZ")
    ap.add_argument("--control", default="PBS_Buffer")
    ap.add_argument("--k", type=float, default=7.0)
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="重新提取 patch")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return _run_selftest()

    d = patches.build(a.signal, a.control, a.k, force=a.force)
    print("\n批次对照先跑 —— 它决定后面的数字算不算数")
    floor = batch_floor(d["P_bg"], d["y_bg"], d["F_bg"], a.splits, a.seed)
    ceil, _ = ceiling(d["y"])
    print("\n四组对照 …", flush=True)
    res = run(d, a.splits, a.seed)
    report(res, floor, ceil)
    return 0


if __name__ == "__main__":
    sys.exit(main())
