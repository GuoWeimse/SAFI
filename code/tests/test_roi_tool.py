"""The 1c preview's rotatable ROI tool on a live figure (D-057), offscreen.

Drawn as MATLAB's drawrectangle('Rotatable', true): a drag on an empty spot
makes a rectangle, inside one moves it, a corner resizes it about its centre,
the round handle turns it, Delete removes it, a bare click makes nothing. The
geometry is the analysis ROI's (camera pixels, 0-based; Fig.2's axes are
1-based). Off, the left button pans as before; the overlay is never part of a
saved picture; a new figure keeps the rectangles.
"""
from __future__ import annotations

import io
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backend_bases import MouseEvent  # noqa: E402

count = 0


def check(label, condition, detail=""):
    global count
    count += 1
    if not condition:
        raise AssertionError(label + (f": {detail}" if detail else ""))
    print("  ok  " + label)


def fig2_like():
    """An image in 1-based pixels with axis ij, as 1c's Fig.2 draws it."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(np.random.default_rng(0).normal(1000, 30, (100, 120)),
              cmap="gray", extent=(0.5, 120.5, 100.5, 0.5), interpolation="nearest")
    ax.plot([10, 50, 90], [20, 40, 60], ".", ms=3)
    return fig


def main():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)
    from safi_live_viewer import LiveFigure
    from safi_qt.roi_tool import RoiTool

    changes, picks = [], []
    tool = RoiTool(on_change=lambda t: changes.append(len(t.rois)),
                   on_select=lambda t: picks.append(t.selected_id))
    live = LiveFigure()
    live.resize(900, 760)
    live.set_tool(tool)
    figure = fig2_like()
    live.show_figure(figure)
    live.show()
    app.processEvents()
    live.canvas.draw()
    canvas, ax = live.canvas, live.figure.axes[0]
    check("工具挂到图 2 的图像轴上", tool.ax is ax and tool.canvas is canvas)

    def at(row, col):
        x, y = ax.transData.transform((col + 1.0, row + 1.0))
        return int(round(x)), int(round(y))

    def drag(start, end, steps=4, key=None):
        x0, y0 = start
        x1, y1 = end
        canvas.callbacks.process("button_press_event", MouseEvent(
            "button_press_event", canvas, x0, y0, button=1, key=key))
        for i in range(1, steps + 1):
            x = int(round(x0 + (x1 - x0) * i / steps))
            y = int(round(y0 + (y1 - y0) * i / steps))
            canvas.callbacks.process("motion_notify_event", MouseEvent(
                "motion_notify_event", canvas, x, y, button=1))
        canvas.callbacks.process("button_release_event", MouseEvent(
            "button_release_event", canvas, x1, y1, button=1))

    # off: the left button pans, as without a tool
    before = ax.get_xlim()
    drag(at(50, 60), at(50, 40))
    check("不画 ROI 时左键拖动照旧平移，不新建框",
          not tool.rois and not np.allclose(ax.get_xlim(), before))
    live.toolbar.home()
    app.processEvents()

    tool.set_editing(True)
    drag(at(50, 60), at(50.2, 60.3), steps=1)
    check("单击空白处不新建框", not tool.rois and not changes)

    drag(at(20, 30), at(40, 70))
    roi = tool.selected()
    check("空白处拖出一个新框（中心、宽、高按相机像元，角度 0）",
          roi is not None and len(tool.rois) == 1 and changes == [1]
          and np.allclose(roi["center"], [30, 50], atol=0.6)
          and abs(roi["width_px"] - 40) < 1.2 and abs(roi["height_px"] - 20) < 1.2
          and roi["angle_deg"] == 0.0, str(roi))

    drag(at(30, 50), at(40, 55))
    roi = tool.selected()
    check("框内拖动是移动", np.allclose(roi["center"], [40, 55], atol=0.6)
          and abs(roi["width_px"] - 40) < 1.2, str(roi))

    corner = tuple(int(round(v)) for v in ax.transData.transform(
        (roi["center"][1] + roi["width_px"] / 2 + 1.0,
         roi["center"][0] + roi["height_px"] / 2 + 1.0)))
    drag(corner, at(roi["center"][0] + 15, roi["center"][1] + 30))
    roi = tool.selected()
    check("拖角点按中心缩放", abs(roi["width_px"] - 60) < 1.5
          and abs(roi["height_px"] - 30) < 1.5
          and np.allclose(roi["center"], [40, 55], atol=0.6), str(roi))

    hx, hy = ax.transData.transform((tool.rotation_handle(roi)[1] + 1.0,
                                     tool.rotation_handle(roi)[0] + 1.0))
    drag((int(round(hx)), int(round(hy))), at(roi["center"][0], roi["center"][1] + 30))
    roi = tool.selected()
    check("拖圆点旋转（转到中心右侧是 90°）", abs(roi["angle_deg"] - 90.0) < 2.0,
          str(roi))

    drag(at(80, 100), at(90, 115))
    check("再画一个，编号接着往下", len(tool.rois) == 2
          and [r["id"] for r in tool.rois] == [1, 2] and tool.selected_id == 2)
    canvas.callbacks.process("button_press_event", MouseEvent(
        "button_press_event", canvas, *at(40, 55), button=1))
    canvas.callbacks.process("button_release_event", MouseEvent(
        "button_release_event", canvas, *at(40, 55), button=1))
    check("单击已有的框就选中它", tool.selected_id == 1 and picks[-1] == 1)

    import safi_regional as regional
    check("每个框都能过 validate_roi，就是分析 ROI 的格式",
          all(regional.validate_roi(r) == r for r in tool.rois))

    # 保存视图 saves what is seen, rectangles included (matplotlib draws
    # animated artists when saving); the preview's 「另存当前图」 draws a fresh
    # copy of the figure instead, 1c's PNG (test_filter_preview)
    plain = io.BytesIO()
    fresh = fig2_like()
    fresh.savefig(plain, dpi=60)
    shown = io.BytesIO()
    saved_size = live.figure.get_size_inches().copy()
    live.figure.set_size_inches(fresh.get_size_inches(), forward=False)
    live.figure.savefig(shown, dpi=60)
    live.figure.set_size_inches(saved_size, forward=False)
    a = np.asarray(Image.open(io.BytesIO(plain.getvalue())).convert("RGB"), int)
    b = np.asarray(Image.open(io.BytesIO(shown.getvalue())).convert("RGB"), int)
    yellow = ((b[..., 0] > 200) & (b[..., 1] > 170) & (b[..., 2] < 100)).sum()
    check("「保存视图」存的是看到的样子，框也在里面",
          a.shape == b.shape and not np.array_equal(a, b) and yellow > 0)
    canvas.draw()                                 # a full drawing, then a blit
    check("整图重画后框照样画上（draw_event 里补画）",
          tool._background is not None and all(t.get_animated() for t in tool._artists))

    canvas.callbacks.process("key_press_event", __import__(
        "matplotlib.backend_bases", fromlist=["KeyEvent"]).KeyEvent(
        "key_press_event", canvas, "delete", *at(40, 55)))
    check("Delete 删掉选中的框", [r["id"] for r in tool.rois] == [2]
          and changes[-1] == 1)

    live.show_figure(fig2_like())
    app.processEvents()
    check("换一张图，框还在，挂到新图上",
          tool.ax is live.figure.axes[0] and [r["id"] for r in tool.rois] == [2]
          and len(tool._artists) > 0)
    tool.set_editing(False)
    check("关掉编辑：只画框，不画手柄", tool.editing is False
          and len(tool._artists) == 2)         # the ring and its name
    live.close()
    live.deleteLater()
    app.processEvents()
    print(f"\n可旋转 ROI 工具: {count} 项全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
