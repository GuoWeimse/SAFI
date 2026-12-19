"""The MATLAB .fig export: data packages are complete and the .fig opens.

What the user reported (2026-09-26): the MATLAB figures Python generated could
not be opened, and many were missing. Measured on the real data folders:

* Fig.1 and Fig.3 never had a .fig in any dataset -- their 2-D histograms are
  QuadMesh collections, and the exporter read every collection as a scatter
  (``get_sizes``), raised, and the exception was swallowed;
* the .fig files that did exist were empty -- histogram bars (Rectangle
  patches) were never exported, and exported titles were never drawn;
* a double-click showed nothing -- the figure was rendered hidden and saved
  with ``Visible='off'``, which openfig restores;
* one figure MATLAB failed on aborted the rest of the batch, silently.

The Python half always runs. The MATLAB round trip starts MATLAB (slow) and so
runs only with ``SAFI_MATLAB_TESTS=1`` and matlab on PATH.
"""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import tempfile
import warnings

import numpy as np
from scipy.io import loadmat

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import safi_figures  # noqa: E402

count = 0


def check(label, condition, detail=""):
    global count
    count += 1
    if not condition:
        raise AssertionError(label + (f": {detail}" if detail else ""))
    print("  ok  " + label)


def cell(S, name):
    """A saved object array comes back as an ndarray of 1-element arrays."""
    return [str(np.asarray(v).ravel()[0]) if np.asarray(v).size else ""
            for v in np.asarray(S[name]).ravel()]


def build_figure():
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(2, 2, figsize=(8, 7))
    image = ax[0, 0].imshow(rng.random((20, 30)), cmap="inferno",
                            origin="upper", extent=[0, 3000, 2000, 0])
    fig.colorbar(image, ax=ax[0, 0])
    ax[0, 0].set(title="density", xlabel="x (nm)", ylabel="y (nm)")
    values = rng.gamma(2.0, 20.0, 500)
    counts, edges, _ = ax[0, 1].hist(values, bins=25, color="tab:orange")
    ax[0, 1].set(title="histogram", xlabel="err (nm)")
    ax[1, 0].hist2d(rng.normal(100, 20, 800), rng.normal(100, 20, 800),
                    bins=20, cmap="viridis")
    ax[1, 0].set(title="sigma_y vs sigma_x", xlabel="sigma_x (nm)")
    ax[1, 1].plot(rng.random(40), rng.random(40), ".", ms=2)
    # a histogram drawn as one step area keeps the bar style for MATLAB
    area = ax[1, 1].stairs([3.0, 1.0, 2.0], [0.0, 0.25, 0.5, 0.75], fill=True,
                           facecolor="black")
    area.matlab_hist = {"color": (0.0, 0.447, 0.741), "alpha": 0.6,
                        "edge": (0.0, 0.0, 0.0), "lw": 0.5}
    # a dot that recorded MATLAB's own MarkerSize, as step3_events draws them
    dots, = ax[1, 1].plot([0.5], [0.5], ".", ms=1.56, mew=0.0)
    dots.matlab_markersize = 0.0001
    ax[1, 1].plot([0, 1], [0, 1], "-", color="tab:red", label="fit")
    ax[1, 1].legend()
    fig.suptitle("synthetic   k=6")
    fig.tight_layout()
    return fig, counts, edges


def main():
    tmp = tempfile.mkdtemp(prefix="safi_figexport_")
    fig, counts, edges = build_figure()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        paths = safi_figures.save_figure(
            fig, os.path.join(tmp, "Fig.1_all_synthetic_th6.png"),
            matlab_data=True)
    failures = [w for w in caught if "数据包写出失败" in str(w.message)]
    check("含二维直方图（QuadMesh）的图也能写出数据包",
          "matlab_data" in paths and not failures,
          str([str(w.message) for w in failures]))
    plt.close(fig)

    S = loadmat(paths["matlab_data"])
    kinds = cell(S, "series_kinds")
    keys = cell(S, "series_keys")
    check("导出直方图柱子（以前完全漏掉）", "hist" in kinds, str(kinds))
    check("导出二维直方图", "mesh" in kinds, str(kinds))
    check("导出图像", "image" in kinds, str(kinds))
    check("导出折线", "line" in kinds, str(kinds))

    steps = [k for k, kind in zip(keys, kinds) if kind == "hist"
             and S[k + "_edges"].size == 4
             and np.allclose(S[k + "_edges"].ravel(), [0.0, 0.25, 0.5, 0.75])]
    check("阶梯面积按 MATLAB 柱子的样式导出为直方图",
          len(steps) == 1
          and np.allclose(S[steps[0] + "_counts"].ravel(), [3.0, 1.0, 2.0])
          and np.allclose(S[steps[0] + "_color"].ravel(), [0.0, 0.447, 0.741])
          and float(S[steps[0] + "_alpha"].ravel()[0]) == 0.6,
          str(steps))
    sizes = sorted(float(S[k + "_msize"].ravel()[0])
                   for k, kind in zip(keys, kinds) if kind == "line")
    check("点的 MarkerSize：记了 MATLAB 值的用它，其余照 matplotlib",
          0.0001 in sizes and 1.56 not in sizes and 2.0 in sizes, str(sizes))

    hist_key = keys[kinds.index("hist")]
    check("直方图的边与计数和 matplotlib 画的一致",
          np.allclose(S[hist_key + "_edges"].ravel(), edges)
          and np.allclose(S[hist_key + "_counts"].ravel(), counts))
    image_key = keys[kinds.index("image")]
    check("图像保留 nm 坐标范围",
          np.allclose(S[image_key + "_extent"].ravel(), [0, 3000, 2000, 0]),
          str(S[image_key + "_extent"].ravel()))
    check("色图按 256 色 RGB 表导出（不替换成 MATLAB 近似色图）",
          S[image_key + "_cmap"].shape == (256, 3))

    check("颜色条不单独当作坐标轴导出", int(S["n_axes"].ravel()[0]) == 4,
          str(S["n_axes"].ravel()))
    check("带颜色条的坐标轴被标记",
          float(S["a0_colorbar"].ravel()[0]) == 1.0)
    check("每个坐标轴都导出位置和外框",
          all(S[f"a{k}_pos"].size == 4 and S[f"a{k}_outer"].size == 4
              for k in range(4)))
    check("标题与坐标轴标签被导出",
          str(np.asarray(S["a1_title"]).ravel()[0]) == "histogram"
          and str(np.asarray(S["a0_xlabel"]).ravel()[0]) == "x (nm)")
    check("总标题被导出",
          str(np.asarray(S["suptitle"]).ravel()[0]) == "synthetic   k=6")
    check("图幅按英寸导出", abs(float(S["fig_w_in"].ravel()[0]) - 8.0) < 1e-9)

    body = safi_figures._REBUILD_FUNCTION_BODY
    check("保存前设置 CreateFcn，保证 .fig 打开时可见",
          "CreateFcn" in body and "'Visible'" in body)
    check("重建时画出标题和坐标轴标签", "title(ax" in body
          and "xlabel(ax" in body)

    # -- the real round trip, MATLAB required ------------------------------
    matlab = shutil.which("matlab")
    if os.environ.get("SAFI_MATLAB_TESTS") != "1" or matlab is None:
        print("  skip MATLAB 往返（设 SAFI_MATLAB_TESTS=1 并确保 matlab 在 PATH）")
        print(f"\nMATLAB .fig 导出: {count} 项全部通过")
        return 0

    bad = plt.figure()
    plt.plot([0, 1], [0, 1])
    bad_paths = safi_figures.save_figure(
        bad, os.path.join(tmp, "Fig.0_broken.png"), matlab_data=True)
    plt.close(bad)
    os.replace(bad_paths["matlab_data"], bad_paths["matlab_data"] + ".gone")
    open(bad_paths["matlab_data"], "wb").write(b"not a mat file")

    scripts = sorted(glob.glob(os.path.join(tmp, "*_matlab_rebuild.m")))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        made = safi_figures.rebuild_figs_with_matlab(scripts, timeout=600)
    good_fig = os.path.join(tmp, "Fig.1_all_synthetic_th6.fig")
    check("批处理里一张失败，其余照常生成", good_fig in made, str(made))
    check("失败的那张被报告出来，而不是静默消失",
          any("重建失败" in str(w.message) and "Fig.0_broken" in str(w.message)
              for w in caught), str([str(w.message) for w in caught]))

    probe = os.path.join(tmp, "probe.m")
    with open(probe, "w", encoding="utf-8") as fh:
        fh.write(
            "function probe()\n"
            f"g = openfig('{good_fig.replace(chr(92), '/')}');\n"
            "fprintf('VIS=%s AX=%d HIST=%d IMG=%d CB=%d\\n', get(g,'Visible'), "
            "numel(findall(g,'Type','axes')), numel(findall(g,'Type','histogram')), "
            "numel(findall(g,'Type','image')), numel(findall(g,'Type','colorbar')));\n"
            "close(g);\nend\n")
    out = subprocess.run([matlab, "-batch", "probe"], cwd=tmp,
                         capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=600).stdout
    line = next((s for s in out.splitlines() if s.startswith("VIS=")), "")
    fields = dict(part.split("=") for part in line.split())
    check("双击打开时窗口可见", fields.get("VIS") == "on", line)
    check("坐标轴数与原图一致（颜色条另算）", fields.get("AX") == "4", line)
    check("直方图作为原生 histogram 对象重建", fields.get("HIST") == "1", line)
    check("图像与二维直方图都被重建", fields.get("IMG") == "2", line)
    check("颜色条被重建", fields.get("CB") == "1", line)

    print(f"\nMATLAB .fig 导出: {count} 项全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
