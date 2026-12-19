"""Zoomable figures (D-055): .pyzw beside every PNG, MATLAB-like viewer.

Checked on synthetic figures, offscreen:

* 1c's tick helpers moved to safi_matlab_ticks unchanged: the fixed ticks
  still come out as before, and once the viewer records the view they were
  chosen for, a zoom re-ticks by MATLAB's rule;
* save_figure writes <name>.pyzw beside the PNG (off: none; off with a
  session cache: a copy there only); recall() returns the figure only while
  it is exactly the PNG on disk;
* the loader refuses what a figure never contains (os.system, getattr on a
  non-matplotlib object), and every archive is loaded once when written;
* an archive opens by itself in a Python that has never seen SAFI's code
  folder, and a fresh process redraws it to the PNG's pixels;
* the viewer: wheel zoom about the cursor (log axes by ratio), colorbars stay,
  drag pan, double-click and 还原, 放大 / 缩小 clicks, data tips, a kept zoom
  across a redraw; the 出图 window shows the figure or, without one, the PNG.
"""
from __future__ import annotations

import io
import os
import pickle
import subprocess
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

count = 0


def check(label, condition, detail=""):
    global count
    count += 1
    if not condition:
        raise AssertionError(label + (f": {detail}" if detail else ""))
    print("  ok  " + label)


def pixels(data):
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGBA"))


def mixed_figure():
    """A line, a scatter with a colorbar, an image and a log axis."""
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    x = np.linspace(1.0, 100.0, 200)
    axes[0].plot(x, x ** 2, "-", color="C0")
    axes[0].set_yscale("log")
    scatter = axes[1].scatter([1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0],
                              c=[10.0, 20.0, 30.0, 40.0], s=20)
    fig.colorbar(scatter, ax=axes[1])
    image = np.arange(100, dtype=float).reshape(10, 10)
    axes[2].imshow(image, extent=(0, 10, 10, 0))
    axes[2].set_xticks([0, 5, 10])
    fig.tight_layout()
    return fig


def event(canvas, name, x, y, **kwargs):
    from matplotlib.backend_bases import MouseEvent
    return MouseEvent(name, canvas, x, y, **kwargs)


def send(canvas, name, x, y, **kwargs):
    item = event(canvas, name, x, y, **kwargs)
    canvas.callbacks.process(name, item)
    return item


def main():
    import safi_figures
    import safi_live_figure as live
    import safi_matlab_ticks as mt
    import step3_events as s3

    # ------------------------------------------------------------ the ticks
    check("1c 的刻度函数搬到 safi_matlab_ticks 后照旧（含 step3_events 的旧名）",
          s3._matlab_ticks is mt.matlab_ticks
          and mt.matlab_ticks(0.0, 67577.66, 4).tolist() == [0, 2e4, 4e4, 6e4]
          and s3._matlab_exponent([0, 2e4, 4e4, 6e4]) == 4)
    fig, ax = plt.subplots()
    ax.set_xlim(0, 1000)
    ax.set_ylim(0, 10)
    s3._matlab_set_ticks(ax, 5, 6)
    locator = ax.xaxis.get_major_locator()
    check("1c 的轴用 MatlabTicks：存图时就是原来的固定刻度",
          isinstance(locator, mt.MatlabTicks) and locator.home is None
          and list(locator()) == list(mt.matlab_ticks(0, 1000, 5)))
    pickle.loads(pickle.dumps(fig))
    check("1c 的刻度格式器可以 pickle（原来是函数里定义的类）",
          isinstance(pickle.loads(pickle.dumps(s3._matlab_formatter())), mt.MatlabFormatter))
    locator.home = (0.0, 1000.0)
    ax.set_xlim(200, 260)
    zoomed = list(locator())
    check("记下原视图后，放大会按 MATLAB 的规则重选刻度",
          zoomed == list(mt.matlab_ticks(200, 260, 5)) and 200 <= min(zoomed)
          and max(zoomed) <= 260, str(zoomed))
    ax.set_xlim(0, 1000)
    check("回到原视图时还是原来的刻度", list(locator()) == list(mt.matlab_ticks(0, 1000, 5)))
    plt.close(fig)

    with tempfile.TemporaryDirectory() as tmp:
        # ------------------------------------------------- saving / recall
        png = os.path.join(tmp, "mixed.png")
        fig = mixed_figure()
        safi_figures.save_figure(fig, png, dpi=100)
        beside = live.beside(png)
        info = live.read_info(beside)
        check("save_figure 在 PNG 旁存同名 .pyzw，记下 PNG 的 SHA-256 和 dpi",
              os.path.isfile(beside) and info["png_sha256"] == live.file_sha256(png)
              and info["dpi"] == 100.0 and info["matplotlib"] == matplotlib.__version__)
        with open(png, "rb") as stream:
            saved = stream.read()
        figure, info = live.read_pyzw(beside)
        buffer = io.BytesIO()
        figure.savefig(buffer, dpi=100, metadata={"Software": "SAFI"})
        check("读回的图按原 dpi 重画，与 PNG 逐像素相同",
              np.array_equal(pixels(buffer.getvalue()), pixels(saved)))
        check("recall 找到旁边的 .pyzw", live.recall(png) is not None)

        old = os.environ.get("SAFI_SAVE_LIVE_FIGURES")
        os.environ["SAFI_SAVE_LIVE_FIGURES"] = "0"
        try:
            off = os.path.join(tmp, "off.png")
            safi_figures.save_figure(fig, off, dpi=100)
            check("save_live_figures 关掉时不存 .pyzw",
                  os.path.isfile(off) and not os.path.exists(live.beside(off)))
            cache = os.path.join(tmp, "cache")
            os.makedirs(cache)
            os.environ[live.CACHE_ENV] = cache
            cached = os.path.join(tmp, "cached.png")
            safi_figures.save_figure(fig, cached, dpi=100)
            check("关掉但面板设了会话缓存时，只在缓存里留一份，出图窗口照样能缩放",
                  not os.path.exists(live.beside(cached))
                  and os.path.isfile(live.cached(cached, cache))
                  and live.recall(cached) is not None)
        finally:
            os.environ.pop(live.CACHE_ENV, None)
            if old is None:
                os.environ.pop("SAFI_SAVE_LIVE_FIGURES", None)
            else:
                os.environ["SAFI_SAVE_LIVE_FIGURES"] = old
        plt.close(fig)

        other = mixed_figure()
        other.axes[0].set_title("changed")
        other.savefig(png, dpi=100)
        plt.close(other)
        check("PNG 被别的图覆盖后，recall 不再给出旧的图", live.recall(png) is None)

        # ------------------------------------------------- the allow list
        import posixpath

        class Evil:
            def __reduce__(self):
                return (os.system, ("echo pwned",))

        refused = False
        try:
            live.loads(pickle.dumps(Evil()))
        except pickle.UnpicklingError:
            refused = True
        check("加载器拒绝 os.system 这类图里不会有的对象", refused)

        import collections
        from matplotlib.transforms import IdentityTransform

        class Sneaky:
            def __init__(self, target, name):
                self.target, self.name = target, name

            def __reduce__(self):
                return (getattr, (self.target, self.name))

        refusals = []
        for target, name in ((collections.OrderedDict(), "popitem"),
                             (IdentityTransform(), "__class__")):
            try:
                live.loads(pickle.dumps(Sneaky(target, name)))
                refusals.append(False)
            except pickle.UnpicklingError:
                refusals.append(True)
        check("getattr 只用于 matplotlib 对象的普通属性（别的对象、双下划线都拒绝）",
              all(refusals), str(refusals))
        assert posixpath  # imported for the record: modules are not picklable at all

        # --------------------------------------- the archive on its own
        home = tempfile.mkdtemp(prefix="safi_live_elsewhere_")
        try:
            run = subprocess.run(
                [sys.executable, "-E", beside, "--check"], cwd=home,
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                env=dict(os.environ, QT_QPA_PLATFORM="offscreen"), timeout=180)
        finally:
            os.rmdir(home)
        check(".pyzw 自己就能打开：不靠 SAFI 的代码目录，看图程序取自压缩包",
              run.returncode == 0 and "SAFI live figure OK" in run.stdout
              and os.path.basename(beside) in run.stdout,
              (run.stdout + run.stderr)[-800:])
        fresh = os.path.join(tmp, "fresh.png")
        script = ("import sys; sys.path.insert(0, sys.argv[1]);"
                  "import matplotlib; matplotlib.use('Agg');"
                  "import safi_live_figure as live;"
                  "f, i = live.read_pyzw(sys.argv[2]); live.apply_rc(i);"
                  "f.savefig(sys.argv[3], dpi=i['dpi'], metadata={'Software': 'SAFI'})")
        figure, info = live.read_pyzw(beside)
        with open(png, "wb") as stream:          # back to the figure the archive holds
            stream.write(saved)
        run = subprocess.run([sys.executable, "-c", script, CODE, beside, fresh],
                             capture_output=True, text=True, encoding="utf-8",
                             errors="replace", timeout=180)
        with open(fresh, "rb") as stream:
            drawn = stream.read() if run.returncode == 0 else b""
        check("没导入 safi_figures 的新进程按记下的 rcParams 重画，与 PNG 逐像素相同",
              drawn and np.array_equal(pixels(drawn), pixels(saved)),
              (run.stdout + run.stderr)[-800:])

        # ------------------------------------------------------ the viewer
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication(sys.argv)
        import safi_live_viewer as viewer

        widget = viewer.LiveFigure()
        widget.resize(1200, 500)
        # the panel's own font, which a shown figure must leave alone: set
        # for good, the 1c figures' Arial drew the detection preview's
        # Chinese as boxes
        panel_family = list(matplotlib.rcParams["font.family"])
        matplotlib.rcParams["font.family"] = ["sans-serif"]
        widget.show_figure(*live.read_pyzw(beside))
        widget.show()
        app.processEvents()
        widget.canvas.draw()
        canvas = widget.canvas
        log_ax, scatter_ax, image_ax = widget.figure.axes[:3]
        check("显示可缩放的图不改全局字体；图自己的刻度仍按存图时的 Arial 画",
              list(matplotlib.rcParams["font.family"]) == ["sans-serif"]
              and log_ax.xaxis.majorTicks[0].label1.get_fontname() == "Arial",
              f"{matplotlib.rcParams['font.family']} "
              f"{log_ax.xaxis.majorTicks[0].label1.get_fontname()}")
        matplotlib.rcParams["font.family"] = panel_family
        colorbar_ax = next(a for a in widget.figure.axes if getattr(a, "_colorbar", None))

        # matplotlib's mouse events carry whole pixels
        x = int(image_ax.bbox.x0 + image_ax.bbox.width * 0.25)
        y = int(image_ax.bbox.y0 + image_ax.bbox.height * 0.75)
        point = image_ax.transData.inverted().transform((x, y))
        span = np.diff(image_ax.get_xlim())[0]
        send(canvas, "scroll_event", x, y, step=1)
        after = image_ax.transData.inverted().transform((x, y))
        check("滚轮向上放大，光标下的点不动",
              np.isclose(np.diff(image_ax.get_xlim())[0], span / viewer.WHEEL_STEP)
              and np.allclose(after, point), f"{span} {image_ax.get_xlim()} {point} {after}")
        send(canvas, "scroll_event", x, y, step=-1)
        check("滚轮向下缩回", np.isclose(np.diff(image_ax.get_xlim())[0], span))
        check("图像轴放大后 y 仍朝下（axis ij 不翻转）",
              image_ax.get_ylim()[0] > image_ax.get_ylim()[1])

        lo, hi = log_ax.get_ylim()
        cx = int(log_ax.bbox.x0 + log_ax.bbox.width / 2)
        cy = int(log_ax.bbox.y0 + log_ax.bbox.height / 2)
        centre = log_ax.transData.inverted().transform((cx, cy))[1]
        send(canvas, "scroll_event", cx, cy, step=1)
        lo2, hi2 = log_ax.get_ylim()
        check("对数轴按比例缩放（中点在对数尺度上不动）",
              np.isclose(np.log10(hi2 / lo2), np.log10(hi / lo) / viewer.WHEEL_STEP)
              and np.isclose(log_ax.transData.inverted().transform((cx, cy))[1], centre))
        widget.toolbar.home()
        app.processEvents()
        check("还原回到存图时的范围", np.allclose(log_ax.get_ylim(), (lo, hi)))

        bar_limits = colorbar_ax.get_ylim()
        send(canvas, "scroll_event", int(colorbar_ax.bbox.x0 + 2),
             int(colorbar_ax.bbox.y0 + colorbar_ax.bbox.height / 2), step=2)
        check("色标不跟着缩放", np.allclose(colorbar_ax.get_ylim(), bar_limits))

        start = scatter_ax.get_xlim()
        px = int(scatter_ax.bbox.x0 + scatter_ax.bbox.width / 2)
        py = int(scatter_ax.bbox.y0 + scatter_ax.bbox.height / 2)
        send(canvas, "button_press_event", px, py, button=1)
        send(canvas, "motion_notify_event", px + 40, py)
        send(canvas, "button_release_event", px + 40, py, button=1)
        moved = scatter_ax.get_xlim()
        check("不选工具时左键拖动是平移", moved[0] < start[0] and np.isclose(
            moved[1] - moved[0], start[1] - start[0]), f"{start} -> {moved}")
        widget.toolbar.back()
        app.processEvents()
        check("后退回到平移前", np.allclose(scatter_ax.get_xlim(), start))
        send(canvas, "button_press_event", px + 40, py, button=1)
        send(canvas, "motion_notify_event", px + 80, py)
        send(canvas, "button_release_event", px + 80, py, button=1)
        send(canvas, "button_press_event", px, py, button=1, dblclick=True)
        app.processEvents()
        check("双击还原", np.allclose(scatter_ax.get_xlim(), start))

        widget.toolbar.zoom()
        send(canvas, "button_press_event", px, py, button=1)
        send(canvas, "button_release_event", px, py, button=1)
        check("「放大」单击放大一倍",
              np.isclose(np.diff(scatter_ax.get_xlim())[0], np.diff(start)[0] / 2))
        widget.toolbar.zoom_out()
        check("「缩小」与「放大」互斥", widget.toolbar.mode_name() == "zoom_out")
        send(canvas, "button_press_event", px, py, button=1)
        send(canvas, "button_release_event", px, py, button=1)
        check("「缩小」单击缩小一倍",
              np.isclose(np.diff(scatter_ax.get_xlim())[0], np.diff(start)[0]))
        widget.toolbar.home()
        app.processEvents()

        widget.toolbar.datatip()
        sx, sy = (int(v) for v in scatter_ax.transData.transform((2.0, 3.0)))
        send(canvas, "button_press_event", sx + 2, sy + 1, button=1)
        texts = [a.get_text() for a in widget._tips if hasattr(a, "get_text")]
        check("数据提示：单击散点附近显示它的坐标和颜色值",
              texts and "X 2" in texts[0] and "Y 3" in texts[0] and "Value 20" in texts[0],
              str(texts))
        ix, iy = (int(v) for v in image_ax.transData.transform((2.5, 3.5)))
        send(canvas, "button_press_event", ix, iy, button=1, key="shift")
        texts = [a.get_text() for a in widget._tips if hasattr(a, "get_text")]
        check("按住 Shift 保留之前的提示；图像给出像素值",
              len(texts) == 2 and "Value 32" in texts[1], str(texts))
        widget.clear_tips()
        check("清除提示", not widget._tips)
        widget.toolbar.datatip()                   # off again

        # a redraw of the same figure keeps a zoom on the same view
        widget.zoom_about(image_ax, x, y, 3.0)
        kept = image_ax.get_xlim()
        widget.show_figure(*live.read_pyzw(beside), keep_view=True)
        app.processEvents()
        check("重画同一视图的图时保持缩放",
              np.allclose(widget.figure.axes[2].get_xlim(), kept))
        widget.show_figure(*live.read_pyzw(beside))
        check("不要求保持时是原来的范围",
              not np.allclose(widget.figure.axes[2].get_xlim(), kept))
        widget.close()

        # ------------------------------------------------- the 出图 window
        from safi_qt.dialogs.figure_viewer import FigureViewer
        plain = os.path.join(tmp, "plain.png")
        fig = mixed_figure()
        fig.savefig(plain, dpi=60)               # a PNG with no .pyzw
        plt.close(fig)
        window = FigureViewer()
        window.add([png, plain])
        app.processEvents()
        check("出图窗口：有 .pyzw 的图可缩放", window.view.figure is not None)
        window.step(1)
        app.processEvents()
        check("没有 .pyzw 的图照旧显示 PNG，并说明原因",
              window.view.figure is None and not window.view.picture._pixmap.isNull()
              and "没有可缩放的版本" in window.view.static_note.text())
        window.add([beside])
        app.processEvents()
        check("出图窗口能直接打开 .pyzw", window.view.figure is not None
              and window.caption.text().endswith("mixed.pyzw"))
        window.close()
        window.deleteLater()
        widget.deleteLater()
        app.processEvents()

    print(f"\n可缩放的图: {count} 项全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
