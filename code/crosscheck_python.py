"""把 Python 的中间结果与 MATLAB 的逐层比对。

先在 MATLAB 里跑

    matlab -batch "cd('E:\\SAFI\\analysis\\matlab'); crosscheck_export"

再跑本脚本。两套独立实现算同一批真实帧得到同一个答案，是这个项目最强的
交叉验证——而分叉**不会有任何报错**，只能靠这样一层层比出来。

逐层而不是只比最终峰表：如果两边不一致，答案必须是"在第 N 层开始分叉"，
而不是"峰表不一样"。一个端到端的数字告诉不了你该去哪里找。

多帧多阈值而不是一帧：一帧对上是轶事。低阈值（k=5）尤其重要，
它放进来上百个候选，任何局部极大判据上的分歧才有足够多的机会暴露。

比哪条路径（2026-11-05，D-053）：MATLAB 有两个寻峰函数，各对应一组 Python 配置——

    iQ_pkfnd_th      mode=a-c、use_seg=false   平滑图减局部均值，一个全局阈值
    iQ_pkfnd_th_seg  mode=b-c、use_seg=true    原帧减局部均值，按 seg_row×seg_col 分段阈值
                                               （s1 主流程；D-011 起是 Python 默认）

默认按当前配置选；``--path th`` / ``--path seg`` 指定其一。配置是这两者以外的
组合（例如 b-c 配全局阈值）时 MATLAB 没有对应函数，脚本说明后退出，不硬比。
从前不管配置一律比 iQ_pkfnd_th，默认配置下 im_bk 层相对差 1–2——那是比错了
函数，不是 Python 错了。

    python crosscheck_python.py [--mat 导出文件] [--movie 影片] [--path config|th|seg]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from scipy import io as sio_mat

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safi_config as cfg          # noqa: E402
import safi_detect as sd           # noqa: E402
import safi_io as sio              # noqa: E402
import safi_store as store         # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#: where crosscheck_export writes when it is given no outfile
MATLAB_DEFAULT_MAT = os.path.join(REPO, "output", "crosscheck_matlab.mat")

#: the two MATLAB peak finders, and the Python configuration each one mirrors
PATHS = {
    "th": {"function": "iQ_pkfnd_th", "mode": "a-c", "use_seg": False,
           "label": "a-c，全局阈值"},
    "seg": {"function": "iQ_pkfnd_th_seg", "mode": "b-c", "use_seg": True,
            "label": "b-c，分段阈值"},
}
LAYERS = ("bkgsub", "im_bk", "im_anal", "thresh", "intens")


def is_known_edge(r, c, shape, mask_sz):
    """这个 Python-only 的峰是不是那圈已知的边界差异？

    MATLAB 的 ind_boundary 是 `peak > ceil(sz/2) && peak < n - ceil(sz/2)`
    （1-based），换算成 0-based 保留 7..503；Python 是
    `hot[:half+1]=False; hot[-(half+1):]=False`，保留 7..504。
    低边一致，**高边 Python 多留一圈**（0-based 的 504 那一行/列）。

    两边其实都比"mask 不碰边界"这个声明的意图更保守——真正需要的只是
    r 在 [half, n-1-half] 即 6..505。所以谁也不算错，是判据不同。

    **决定不改**（D-007）：改它要升 ALGO_VERSION 并全流程重跑，
    而当事人选择在需要时手动处理。这里把它具名放行，
    但仍然计数并打印——放行不等于装作没有。

    D-017 之后 ``detect_compat=matlab``（默认）逐字复现 MATLAB 的边界，
    这一圈只在 ``detect_compat=fixed`` 时出现。
    """
    hi_r = shape[0] - 1 - (mask_sz // 2) - 1     # 504 for 512 / 13
    hi_c = shape[1] - 1 - (mask_sz // 2) - 1
    return r == hi_r or c == hi_c


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    scale = max(np.abs(b).max(), 1e-30)
    return float(np.abs(a - b).max() / scale)


def matlab_block(n_pixels, size, n_blocks):
    """iQ_pkfnd_th_seg 判一个像素用哪一段的阈值，0-based。

    照抄 .m 的 ``row_seg = floor(rc(q,1)/row_sz)+1``（1-based 坐标），超过段数
    取最后一段。它和 subview_mean_std 算统计量的段差一行（D-017），所以这里
    必须按 MATLAB 的写法查表，不能按"像素落在哪一段"。
    """
    return np.minimum(np.arange(1, n_pixels + 1) // size, n_blocks - 1)


class Report:
    """一次对拍的结论：是否全过、每层跨全部案例的最坏值、计数。"""

    def __init__(self):
        self.ok = True
        self.worst = {}
        self.known_hits = 0          # 已知差异命中次数，见 is_known_edge
        self.total_peaks = 0

    def ck(self, name, cond, detail=""):
        self.ok &= bool(cond)
        if not cond:
            print(f"    [FAIL] {name}   {detail}")
        return bool(cond)

    def note(self, key, value):
        """记录每一层跨全部案例的最坏值。"""
        self.worst[key] = max(self.worst.get(key, 0.0), float(value))


def choose_path(requested):
    """(路径, None)，或 (None, 为什么没有可比的 MATLAB 函数)。"""
    if requested in PATHS:
        return requested, None
    mode, use_seg = str(cfg.get("mode")), bool(cfg.get("use_seg"))
    th_mode = str(cfg.get("th_mode"))
    if th_mode != "kstd":
        return None, (f"配置 th_mode={th_mode}：两个 MATLAB 寻峰函数的阈值都是 "
                      "mean + k·std，没有可比的路径")
    for key, spec in PATHS.items():
        if spec["mode"] == mode and spec["use_seg"] == use_seg:
            return key, None
    return None, (f"配置 mode={mode}、use_seg={use_seg}：MATLAB 没有对应的寻峰函数"
                  "（iQ_pkfnd_th 是 a-c + 全局阈值，iQ_pkfnd_th_seg 是 b-c + 分段阈值）。"
                  "用 --path th 或 --path seg 指定一条来比")


def resolve_mat(given):
    if given:
        return given
    configured = os.path.join(cfg.out_dir(), "crosscheck_matlab.mat")
    # the old default first; then where crosscheck_export writes by default,
    # which a configuration whose output folder is elsewhere never pointed at
    for path in (configured, MATLAB_DEFAULT_MAT):
        if os.path.isfile(path):
            return path
    return configured


def resolve_movie(mv, given):
    """影片：命令行给的，否则 MATLAB 读的那个文件夹，再否则按数据集名找。"""
    if given:
        return given
    if os.path.exists(mv):
        return mv
    return store.dataset_path(os.path.basename(mv))


def has_seg(cases):
    return all(getattr(c, "seg_im_bk", None) is not None for c in cases)


def peaks_rc(peak):
    """MATLAB 的 peak 是 [x y]=[col row] 且 1-based；换成 0-based (row, col)。"""
    peak_ml = np.atleast_2d(np.asarray(peak, float))
    if peak_ml.size == 0:
        return np.empty((0, 2), int)
    return np.stack([peak_ml[:, 1] - 1, peak_ml[:, 0] - 1], axis=1).astype(int)


def compare_peaks(rep, label, im_bk_ml, py_rc, ml_rc, sz, th_text):
    """候选峰集合，已知边界差异具名放行。返回表格里的标记。"""
    set_ml = {tuple(v) for v in ml_rc}
    set_py = {tuple(v) for v in py_rc}
    only_ml, only_py = set_ml - set_py, set_py - set_ml

    # 把已知的那圈边界差异分出来。放行它，但**不放行任何别的差异**——
    # 一条永远红着的检验只会训练人忽略它，而一条把所有差异都吞掉的检验
    # 等于没有。
    known = {p for p in only_py if is_known_edge(*p, im_bk_ml.shape, sz)}
    unknown_py = only_py - known
    rep.known_hits += len(known)

    same_pk = not only_ml and not unknown_py
    rep.ck(f"{label}: 候选峰集合（已知边界差异除外）", same_pk,
           f"MATLAB {len(set_ml)} / Python {len(set_py)}，"
           f"仅 MATLAB {len(only_ml)}，仅 Python 且非已知 {len(unknown_py)}")
    if only_ml or unknown_py:
        for r, cc_ in sorted(only_ml)[:3]:
            print(f"        仅 MATLAB (row={r}, col={cc_})  "
                  f"im_bk={im_bk_ml[r, cc_]:.4f}  th={th_text(r, cc_)}")
        for r, cc_ in sorted(unknown_py)[:3]:
            print(f"        仅 Python (row={r}, col={cc_})  "
                  f"im_bk={im_bk_ml[r, cc_]:.4f}  th={th_text(r, cc_)}")
    rep.total_peaks += len(set_ml)
    return "同" if not (only_ml or only_py) else (
        f"边{len(known)}" if same_pk else "异")


def compare_intensity(rep, label, im_anal_ml, ml_rc, intensity, sz):
    """积分强度，在 MATLAB 的峰位上、按 MATLAB 的顺序。"""
    if not len(ml_rc):
        return 0.0
    half = sz // 2
    int_py = np.array([im_anal_ml[r - half:r + half + 1,
                                  cc_ - half:cc_ + half + 1].sum()
                       for r, cc_ in ml_rc])
    int_ml = np.atleast_1d(np.asarray(intensity, float))
    d_int = rel(int_py, int_ml)
    rep.ck(f"{label}: 积分强度", d_int < 1e-9, f"{d_int:.3e}")
    rep.note("intens", d_int)
    return d_int


def compare_case(rep, c, path, src, frame_cache, sz, px, seg_sz, before, after,
                 compat):
    target, th = int(c.target), float(c.th)
    label = f"frame {target} th={th:g}"
    i0 = target - 1                      # MATLAB 1-based -> Python 0-based

    # 0) 原始帧
    if i0 not in frame_cache:
        frame_cache[i0] = src.read_range(i0, i0 + 1)[0].astype(np.float64)
    raw_py = frame_cache[i0]
    rep.ck(f"frame {target}: 原始帧逐位相同",
           np.array_equal(raw_py, np.asarray(c.raw, float)))

    # 1) in-situ 时间背景
    blk = src.read_range(i0 - before, i0 + after + 1).astype(np.float64)
    bkg = (blk[:before].sum(axis=0) + blk[before + 1:].sum(axis=0)) / (before + after)
    corr_ml = np.asarray(c.corrected, float)
    d_bkg = rel(raw_py - bkg, corr_ml)
    rep.ck(f"frame {target}: in-situ 背景", d_bkg < 1e-12, f"{d_bkg:.3e}")
    rep.note("bkgsub", d_bkg)

    # 2) 带通。用 MATLAB 的 corrected 作输入，隔离出这一层本身的差异
    detect_py, fitim_py = sd.bandpass(corr_ml, pixel_nm=px,
                                      mode=PATHS[path]["mode"])
    if path == "th":
        im_bk_ml = np.asarray(c.im_bk, float)
        im_anal_ml = np.asarray(c.im_anal, float)
    else:
        im_bk_ml = np.asarray(c.seg_im_bk, float)
        # iQ_pkfnd_th_seg 的拟合图 im_anal = im - bk_fit，与它的 im_bk 是同一张
        im_anal_ml = im_bk_ml
    d_bk, d_anal = rel(detect_py, im_bk_ml), rel(fitim_py, im_anal_ml)
    rep.ck(f"frame {target}: im_bk", d_bk < 1e-9, f"{d_bk:.3e}")
    rep.ck(f"frame {target}: im_anal", d_anal < 1e-9, f"{d_anal:.3e}")
    rep.note("im_bk", d_bk)
    rep.note("im_anal", d_anal)

    # 3) 阈值；4) 候选峰。候选峰层用 MATLAB 的检测图和 MATLAB 的阈值作输入
    if path == "th":
        thr_py, mu_py, sd_py_ = sd.global_threshold(im_bk_ml, th, mode="kstd")
        bk_ml = np.asarray(c.bk, float).ravel()
        d_th = max(abs(mu_py - bk_ml[0]) / max(abs(bk_ml[0]), 1),
                   abs(sd_py_ - bk_ml[1]) / abs(bk_ml[1]),
                   abs(thr_py - bk_ml[2]) / abs(bk_ml[2]))
        rep.ck(f"{label}: 阈值", d_th < 1e-9, f"{d_th:.3e}")
        thresh_ml = bk_ml[2]
        ml_rc = peaks_rc(c.peak)
        intensity = c.intensity

        def th_text(_r, _c):
            return f"{bk_ml[2]:.4f}"
    else:
        nr, nc = im_bk_ml.shape
        n_r, n_c = max(1, nr // seg_sz[0]), max(1, nc // seg_sz[1])
        table = np.asarray(c.seg_subview_th, float)
        if table.size != n_r * n_c * 4:
            rep.ck(f"{label}: 分段统计表大小", False,
                   f"MATLAB {table.shape}，按 seg_sz={seg_sz} 应为 ({n_r}, {n_c}, 4)")
            return
        # squeeze_me 会把单行/单列的段表压掉一维
        table = table.reshape(n_r, n_c, 4)
        rep.ck(f"{label}: 分段统计表的段号",
               np.array_equal(table[:, :, 0],
                              np.repeat(np.arange(1, n_r + 1)[:, None], n_c, 1))
               and np.array_equal(table[:, :, 1],
                                  np.repeat(np.arange(1, n_c + 1)[None, :], n_r, 0)))
        rows = matlab_block(nr, seg_sz[0], n_r)
        cols = matlab_block(nc, seg_sz[1], n_c)
        mu_ml = table[:, :, 2][np.ix_(rows, cols)]
        sd_ml = table[:, :, 3][np.ix_(rows, cols)]
        # 与 .m 同一个式子：th_seg = mean_seg + std_seg*th
        thresh_ml = mu_ml + sd_ml * th
        thr_py, mu_py, sd_py_ = sd.segment_threshold(im_bk_ml, th, seg_sz,
                                                     compat=compat)
        d_th = max(rel(mu_py, mu_ml), rel(sd_py_, sd_ml), rel(thr_py, thresh_ml))
        rep.ck(f"{label}: 分段阈值（逐像素）", d_th < 1e-9, f"{d_th:.3e}")
        ml_rc = peaks_rc(c.seg_peak)
        intensity = c.seg_intensity

        def th_text(r, c_):
            return f"{thresh_ml[r, c_]:.4f}"
    rep.note("thresh", d_th)

    py_rc = sd.candidate_peaks(im_bk_ml, thresh_ml, mask_sz=sz, compat=compat)
    mark = compare_peaks(rep, label, im_bk_ml, py_rc, ml_rc, sz, th_text)

    # 5) 积分强度，在 MATLAB 的峰位上
    d_int = compare_intensity(rep, label, im_anal_ml, ml_rc, intensity, sz)

    print(f"{target:>6} {th:>4g} {len(ml_rc):>6}  {d_bkg:>9.2e} {d_bk:>9.2e} "
          f"{d_anal:>9.2e} {d_th:>9.2e} {mark:>7} {d_int:>9.2e}")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="MATLAB↔Python 逐层对拍（先跑 matlab/crosscheck_export.m）")
    ap.add_argument("--mat", help="crosscheck_export 写的 .mat"
                    "（默认：输出目录里的 crosscheck_matlab.mat，"
                    "其次 crosscheck_export 的默认位置）")
    ap.add_argument("--movie", help="影片文件夹或 .npy（默认：MATLAB 读的那个）")
    ap.add_argument("--path", choices=("config", "th", "seg"), default="config",
                    help="config=按配置的 mode/use_seg 选（默认）；"
                         "th=iQ_pkfnd_th（a-c，全局阈值）；"
                         "seg=iQ_pkfnd_th_seg（b-c，分段阈值）")
    args = ap.parse_args(argv)

    mat = resolve_mat(args.mat)
    if not os.path.isfile(mat):
        print(f"找不到 {mat}\n先在 MATLAB 里跑 crosscheck_export"
              f"（它默认写到 {MATLAB_DEFAULT_MAT}），或用 --mat 指定")
        return 1

    M = sio_mat.loadmat(mat, squeeze_me=True, struct_as_record=False)
    meta = M["meta"]
    mv = str(meta.mv)
    sz, px = int(meta.sz), float(meta.px)
    before, after = int(meta.bkg_before), int(meta.bkg_after)
    cases = np.atleast_1d(M["cases"])
    seg_meta = getattr(meta, "seg_sz", None)
    seg_sz = (None if seg_meta is None else
              tuple(int(v) for v in np.atleast_1d(seg_meta)))

    print(f"MATLAB {meta.matlab_version}   saved {meta.saved}")
    print(f"file   {mat}")
    print(f"movie  {mv}")
    print(f"mask_sz={sz}  IM_info={px:g}  bkg=[{before},{after}]  "
          f"seg_sz={seg_sz if seg_sz else '无（旧版导出）'}  {len(cases)} 个案例\n")

    path, why = choose_path(args.path)
    if path is None:
        print(f"没有可比的 MATLAB 函数——{why}")
        return 1
    spec = PATHS[path]
    compat = str(cfg.get("detect_compat"))
    source = ("按配置" if args.path == "config" else "命令行指定")
    print(f"对拍路径：{spec['function']}（{spec['label']}），{source}；"
          f"Python mode={cfg.get('mode')} use_seg={cfg.get('use_seg')} "
          f"seg={cfg.get('seg_row')}×{cfg.get('seg_col')} "
          f"pixel_nm={cfg.get('pixel_nm')} mask_sz={cfg.get('mask_sz')} "
          f"detect_compat={compat}")
    if compat != "matlab":
        print(f"  注意 detect_compat={compat} 是自洽版，按设计与 MATLAB 的候选选取不同"
              "（D-017），下面的差异是预期的")
    print()

    rep = Report()
    if not rep.ck("像元尺寸两侧一致", abs(px - float(cfg.get("pixel_nm"))) < 1e-9,
                  f"{px} vs {cfg.get('pixel_nm')}"):
        return 1
    if args.path == "config" and not rep.ck(
            "mask_sz 两侧一致", sz == int(cfg.get("mask_sz")),
            f"MATLAB {sz} vs 配置 {cfg.get('mask_sz')}"):
        return 1
    if path == "seg":
        if seg_sz is None or not has_seg(cases):
            print(f"这个导出没有 {spec['function']} 的结果（旧版 crosscheck_export 写的）："
                  "用现在的 crosscheck_export 重跑，或用 --path th 只比 a-c、全局阈值路径")
            return 1
        want = (int(cfg.get("seg_row")), int(cfg.get("seg_col")))
        if args.path == "config" and not rep.ck(
                "分段大小两侧一致", seg_sz == want,
                f"MATLAB seg_sz={list(seg_sz)} vs 配置 seg_row×seg_col={list(want)}"):
            return 1

    src = sio.open_source(resolve_movie(mv, args.movie))
    frame_cache = {}

    print(f"{'frame':>6} {'th':>4} {'peaks':>6}  {'bkgsub':>9} {'im_bk':>9} "
          f"{'im_anal':>9} {'thresh':>9} {'peaks':>7} {'intens':>9}")
    print("  " + "-" * 79)
    for c in cases:
        compare_case(rep, c, path, src, frame_cache, sz, px, seg_sz, before,
                     after, compat)

    print("\n各层跨全部案例的最坏相对差：")
    for k in LAYERS:
        if k in rep.worst:
            print(f"  {k:>8}  {rep.worst[k]:.3e}")
    print(f"\n比对了 {len(cases)} 个案例、{rep.total_peaks} 个候选峰"
          f"（{spec['function']}）。")
    print(f"已知边界差异命中 {rep.known_hits} 次"
          + ("（Python 在最外一圈多留了检出，见 D-007，决定不改）"
             if rep.known_hits else "（本次没有命中）"))

    print("\n" + ("除已知边界差异外，两套实现一致。" if rep.ok else
                  "两套实现不一致——看上面第一个 FAIL 的那一层，那才是分叉点。"))
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
