"""crosscheck_python.py 按配置选 MATLAB 的寻峰函数来比（D-053）。

真实对拍要 MATLAB 和原始影片，不进自动套件（matlab/README.md）。这里只测对拍
脚本自己的接线：用 Python 的函数按 crosscheck_export.m 的字段写一份"完美的
MATLAB 导出"，让脚本去比——

* 默认配置（mode=b-c、use_seg）比 iQ_pkfnd_th_seg 那组字段，并且通过；
* --path th 与 a-c + 全局阈值的配置仍比 iQ_pkfnd_th 那组字段；
* MATLAB 一侧的候选峰、分段统计被改动，脚本在那一层报 FAIL，另一条路径不受牵连；
* 旧版导出（没有 seg_* 字段）、MATLAB 没有对应函数的配置组合、分段大小或
  mask_sz 不一致，都明确拒绝而不是硬比；
* D-007 那圈已知的边界差异（detect_compat=fixed 才出现）仍具名放行并计数。

数值本身是否与 MATLAB 一致，靠真实对拍。
"""
from __future__ import annotations

import io
import os
import sys
import tempfile
from contextlib import redirect_stdout

import numpy as np
from scipy.io import savemat

# the defaults are what is under test; a caller's config must not leak in
os.environ.pop("SAFI_CONFIG", None)

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import crosscheck_python as harness  # noqa: E402
import safi_config as cfg  # noqa: E402
import safi_detect as sd  # noqa: E402

KEYS = ("MODE", "USE_SEG", "SEG_ROW", "SEG_COL", "DETECT_COMPAT", "PIXEL_NM",
        "PIXEL_AUTO", "MASK_SZ", "TH_MODE", "SRC", "OUT")
for key in KEYS:
    os.environ.pop("SAFI_" + key, None)

passed = failed = 0


def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1
        print(f"  ok   {name}")
    else:
        failed += 1
        print(f"  FAIL {name}" + (f"\n{detail}" if detail else ""))


SIZE, N_FRAMES, BEFORE, AFTER = 100, 12, 3, 3
TARGETS = (5, 8)                     # 1-based, as crosscheck_export records them
THRESHOLDS = (3.0, 4.5)
SZ, SEG = 13, (10, 50)
PX = float(cfg.DEFAULTS["pixel_nm"])
#: the 0-based row D-007's ring sits on for this frame size (is_known_edge)
RING_ROW = SIZE - 1 - SZ // 2 - 1


def spot(stack, f, r, c, amplitude, sigma):
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    stack[f] += amplitude * np.exp(-((yy - r) ** 2 + (xx - c) ** 2)
                                   / (2 * sigma ** 2))


def synthetic_movie(path, seed=11):
    """Blinking spots on noise; static ones would vanish in the in-situ
    background. One bright spot on the D-007 ring row in each target frame."""
    rng = np.random.default_rng(seed)
    stack = rng.normal(500, 12, (N_FRAMES, SIZE, SIZE))
    for f in range(N_FRAMES):
        for _ in range(rng.integers(6, 11)):
            r, c = rng.integers(10, SIZE - 10, 2)
            spot(stack, f, r, c, rng.uniform(300, 2500), rng.uniform(1.3, 2.2))
    for target in TARGETS:
        spot(stack, target - 1, RING_ROW, 50, 4000, 1.2)
    np.save(path, np.clip(stack, 0, 65535).astype(np.uint16))
    return path


def subview_table(im, row_sz, col_sz):
    """subview_mean_std.m, loop for loop: (i, j, :) = [i j mean std]."""
    nr, nc = im.shape
    n_r, n_c = nr // row_sz, nc // col_sz
    table = np.zeros((n_r, n_c, 4))

    def put(i, j, r0, r1, c0, c1):           # 1-based, inclusive, as in the .m
        mu, sdv = sd._block_stats(im[r0 - 1:r1, c0 - 1:c1].ravel(), 0.90)
        table[i - 1, j - 1] = [i, j, mu, sdv]

    for i in range(1, n_r):
        for j in range(1, n_c):
            put(i, j, 1 + row_sz * (i - 1), row_sz * i,
                1 + col_sz * (j - 1), col_sz * j)
    for j in range(1, n_c):                   # last row, to the frame edge
        put(n_r, j, 1 + row_sz * (n_r - 1), nr,
            1 + col_sz * (j - 1), col_sz * j)
    for i in range(1, n_r + 1):               # last column, never extended
        put(i, n_c, 1 + row_sz * (i - 1), row_sz * i,
            1 + col_sz * (n_c - 1), col_sz * n_c)
    return table


def judged_by(n, size, n_blocks):
    """iQ_pkfnd_th_seg's ``row_seg = floor(rc/row_sz)+1``, capped at the last
    segment, for 1-based rc = 1..n; returned 0-based. Written out here rather
    than borrowed from the harness, so the two are checked against each other."""
    return np.array([min(x // size + 1, n_blocks) - 1 for x in range(1, n + 1)])


def matlab_order(rc):
    """find() on a logical image walks columns first."""
    if not len(rc):
        return np.zeros((0, 2))
    rc = rc[np.lexsort((rc[:, 0], rc[:, 1]))]
    return np.column_stack([rc[:, 1] + 1, rc[:, 0] + 1]).astype(float)


def sums(im, peak_xy):
    half = SZ // 2
    return np.array([im[int(y) - 1 - half:int(y) + half,
                        int(x) - 1 - half:int(x) + half].sum()
                     for x, y in peak_xy])


def export_cases(movie):
    """What crosscheck_export would save, if MATLAB were the Python port."""
    stack = np.load(movie).astype(np.float64)
    cases = []
    for target in TARGETS:
        i0 = target - 1
        raw = stack[i0]
        ctx = np.concatenate([stack[i0 - BEFORE:i0], stack[i0 + 1:i0 + AFTER + 1]])
        corrected = raw - ctx.sum(axis=0) / (BEFORE + AFTER)
        for th in THRESHOLDS:
            im_bk, im_anal = sd.bandpass(corrected, pixel_nm=PX, mode="a-c")
            thr, mu, sdv = sd.global_threshold(im_bk, th)
            peak = matlab_order(sd.candidate_peaks(im_bk, thr, SZ, "matlab"))
            seg_im_bk, _ = sd.bandpass(corrected, pixel_nm=PX, mode="b-c")
            table = subview_table(seg_im_bk, *SEG)
            rows = judged_by(SIZE, SEG[0], table.shape[0])
            cols = judged_by(SIZE, SEG[1], table.shape[1])
            thr_img = (table[:, :, 2][np.ix_(rows, cols)]
                       + table[:, :, 3][np.ix_(rows, cols)] * th)
            seg_peak = matlab_order(
                sd.candidate_peaks(seg_im_bk, thr_img, SZ, "matlab"))
            cases.append({
                "target": float(target), "th": th, "raw": raw,
                "corrected": corrected, "im_bk": im_bk, "im_anal": im_anal,
                "bk": np.array([mu, sdv, thr]), "peak": peak,
                "intensity": sums(im_anal, peak)[:, None],
                "seg_im_bk": seg_im_bk, "seg_subview_th": table,
                "seg_peak": seg_peak,
                "seg_intensity": sums(seg_im_bk, seg_peak)[:, None]})
    return cases


def write_export(path, movie, cases, old=False):
    """A MATLAB struct array, as crosscheck_export saves it."""
    names = [n for n in cases[0] if not (old and n.startswith("seg_"))]
    arr = np.empty((1, len(cases)), dtype=[(n, object) for n in names])
    for i, case in enumerate(cases):
        for n in names:
            arr[n][0, i] = case[n]
    meta = {"mv": movie, "nload": float(N_FRAMES),
            "targets": np.array(TARGETS, float),
            "thresholds": np.array(THRESHOLDS), "sz": float(SZ), "px": PX,
            "seg_sz": np.array(SEG, float), "bkg_before": float(BEFORE),
            "bkg_after": float(AFTER),
            "first_corrected": float(BEFORE + 1), "n_cases": float(len(cases)),
            "matlab_version": "synthetic", "saved": "test"}
    if old:
        del meta["seg_sz"]
    savemat(path, {"cases": arr, "meta": meta})
    return path


def run(argv, **env):
    """main(argv) with SAFI_<KEY> overrides; (status, printed text)."""
    for key, value in env.items():
        os.environ["SAFI_" + key] = str(value)
    buffer = io.StringIO()
    try:
        with redirect_stdout(buffer):
            status = harness.main(argv)
    finally:
        for key in env:
            os.environ.pop("SAFI_" + key, None)
    return status, buffer.getvalue()


def show(text):
    return "\n".join("      " + line for line in text.splitlines()[-25:])


with tempfile.TemporaryDirectory(prefix="safi_crosscheck_") as tmp:
    movie = synthetic_movie(os.path.join(tmp, "mv.npy"))
    cases = export_cases(movie)
    n_seg = sum(len(c["seg_peak"]) for c in cases)
    n_th = sum(len(c["peak"]) for c in cases)
    check("synthetic export has candidates on both paths", n_seg > 4 and n_th > 4,
          f"seg {n_seg}, th {n_th}")
    good = write_export(os.path.join(tmp, "good.mat"), movie, cases)

    print("默认配置：b-c + 分段阈值 ↔ iQ_pkfnd_th_seg")
    status, text = run(["--mat", good])
    check("default config compares iQ_pkfnd_th_seg and passes",
          status == 0 and "对拍路径：iQ_pkfnd_th_seg" in text
          and "按配置" in text and "两套实现一致" in text, show(text))
    check("the seg path compares MATLAB's own peaks",
          f"{n_seg} 个候选峰（iQ_pkfnd_th_seg）" in text, show(text))

    print("a-c + 全局阈值 ↔ iQ_pkfnd_th 仍可比")
    status, text = run(["--mat", good, "--path", "th"])
    check("--path th compares iQ_pkfnd_th and passes",
          status == 0 and "对拍路径：iQ_pkfnd_th（" in text
          and "命令行指定" in text
          and f"{n_th} 个候选峰（iQ_pkfnd_th）" in text, show(text))
    status, text = run(["--mat", good], MODE="a-c", USE_SEG="false")
    check("a config of a-c and one global threshold selects iQ_pkfnd_th",
          status == 0 and "对拍路径：iQ_pkfnd_th（" in text, show(text))
    status, text = run(["--mat", good, "--path", "seg"], MODE="a-c",
                       USE_SEG="false")
    check("--path seg overrides the config", status == 0
          and "对拍路径：iQ_pkfnd_th_seg" in text, show(text))

    print("MATLAB 没有对应函数、参数不一致：拒绝而不是硬比")
    status, text = run(["--mat", good], MODE="b-c", USE_SEG="false")
    check("b-c with a global threshold has no MATLAB counterpart",
          status == 1 and "没有可比的 MATLAB 函数" in text
          and "对拍路径" not in text, show(text))
    status, text = run(["--mat", good], MODE="a-c", USE_SEG="true")
    check("a-c with segment thresholds has no MATLAB counterpart",
          status == 1 and "没有可比的 MATLAB 函数" in text, show(text))
    status, text = run(["--mat", good], TH_MODE="abs")
    check("a fixed-offset threshold has no MATLAB counterpart",
          status == 1 and "th_mode=abs" in text, show(text))
    status, text = run(["--mat", good], SEG_ROW=20)
    check("a configured segment size MATLAB did not use is refused",
          status == 1 and "分段大小两侧一致" in text, show(text))
    status, text = run(["--mat", good], MASK_SZ=11)
    check("a configured mask_sz MATLAB did not use is refused",
          status == 1 and "mask_sz 两侧一致" in text, show(text))
    status, text = run(["--mat", good], PIXEL_NM=106.7)
    check("a pixel MATLAB did not use is refused",
          status == 1 and "像元尺寸两侧一致" in text, show(text))

    print("改动 MATLAB 一侧：在那一层报 FAIL，另一条路径不受牵连")
    bad = [dict(c) for c in cases]
    victim = next(i for i, c in enumerate(bad) if len(c["seg_peak"]) > 1)
    bad[victim]["seg_peak"] = bad[victim]["seg_peak"][1:]
    bad[victim]["seg_intensity"] = bad[victim]["seg_intensity"][1:]
    lost = write_export(os.path.join(tmp, "lost_peak.mat"), movie, bad)
    status, text = run(["--mat", lost])
    check("a peak MATLAB does not have fails the candidate layer",
          status == 1 and "候选峰集合" in text and "仅 Python" in text
          and "两套实现不一致" in text, show(text))
    status, text = run(["--mat", lost, "--path", "th"])
    check("the a-c / global path is unaffected by the seg fields",
          status == 0, show(text))

    bad = [dict(c) for c in cases]
    table = bad[0]["seg_subview_th"].copy()
    table[3, 1, 3] *= 1.01
    bad[0]["seg_subview_th"] = table
    stats = write_export(os.path.join(tmp, "block_std.mat"), movie, bad)
    status, text = run(["--mat", stats])
    check("one block's std off by 1% fails the segment-threshold layer",
          status == 1 and "分段阈值（逐像素）" in text, show(text))

    print("旧版导出：没有 seg_* 字段")
    old = write_export(os.path.join(tmp, "old.mat"), movie, cases, old=True)
    status, text = run(["--mat", old])
    check("the default config asks for a new export instead of comparing a-c",
          status == 1 and "旧版 crosscheck_export" in text
          and "--path th" in text, show(text))
    status, text = run(["--mat", old, "--path", "th"])
    check("--path th still compares an old export", status == 0, show(text))

    print("D-007：detect_compat=fixed 时那圈边界差异具名放行")
    status, text = run(["--mat", good, "--path", "th"], DETECT_COMPAT="fixed")
    hits = [line for line in text.splitlines() if "已知边界差异命中" in line]
    check("fixed keeps the high-edge ring; it is named, counted, not failed",
          status == 0 and hits and "本次没有命中" not in hits[0]
          and "D-007" in hits[0], show(text))
    status, text = run(["--mat", good, "--path", "th"])
    check("matlab compat drops the ring like MATLAB: no hits",
          status == 0 and "已知边界差异命中 0 次" in text, show(text))

    print("找不到导出")
    status, text = run(["--mat", os.path.join(tmp, "missing.mat")])
    check("a missing export names crosscheck_export and --mat",
          status == 1 and "crosscheck_export" in text and "--mat" in text,
          show(text))

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
