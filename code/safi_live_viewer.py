"""A MATLAB-like window for SAFI's figures (D-055): zoom, pan, data tips.

Three users: SAFI's 出图 window and the 1c preview embed :class:`LiveFigure`;
a ``.pyzw`` archive runs :func:`main` when double-clicked. Only PySide6,
matplotlib and numpy are needed -- the archive carries this file,
safi_live_figure and safi_matlab_ticks -- so a figure opens without SAFI.

Interaction follows MATLAB's figure window:

* no tool chosen (MATLAB's default axes interactions): the scroll wheel zooms
  about the cursor, a left drag pans, a double-click restores the view;
* 放大: a click zooms in 2x about the point, a dragged rectangle zooms to it;
  缩小: a click zooms out 2x; 平移: drag; 数据提示: click a point for its
  values, Shift keeps the earlier tips, Esc or 清除提示 removes them;
* 还原 / 后退 / 前进 walk the view history; 保存视图 saves what is shown as a
  PNG, at the saved figure's size and dpi (no SVG or PDF, D-056).

Ticks: 1c's axes carry MatlabTicks and are re-ticked after a zoom by MATLAB's
rule; other fixed numeric ticks switch to matplotlib's automatic ones once the
view leaves the saved one. Colorbars do not zoom. The figure keeps its saved
proportions: the canvas is letterboxed to the figure's aspect and drawn at
whatever dpi fills it, so text and markers scale with the window like the PNG.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_API", "pyside6")

import numpy as np  # noqa: E402
from PySide6.QtCore import QSize, Qt, QTimer  # noqa: E402
from PySide6.QtGui import QColor, QIcon, QPixmap  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication, QFileDialog, QLabel, QMainWindow, QMessageBox, QStackedWidget,
    QVBoxLayout, QWidget,
)

import matplotlib  # noqa: E402
from matplotlib import cbook  # noqa: E402
from matplotlib.backend_bases import _Mode  # noqa: E402
from matplotlib.backend_tools import Cursors  # noqa: E402
from matplotlib.backends.backend_qtagg import (  # noqa: E402
    FigureCanvasQTAgg, NavigationToolbar2QT,
)
from matplotlib.collections import PathCollection, QuadMesh  # noqa: E402
from matplotlib.image import AxesImage  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle, StepPatch  # noqa: E402
from matplotlib.ticker import (  # noqa: E402
    FixedLocator, Locator, MaxNLocator, ScalarFormatter,
)

import safi_live_figure as store  # noqa: E402
from safi_matlab_ticks import MatlabTicks  # noqa: E402

#: the scroll wheel's zoom per notch
WHEEL_STEP = 1.2
#: how near (screen px) a click must be to a point for its data tip
TIP_REACH = 10.0


def _tip_font():
    try:
        from matplotlib import font_manager
        font_manager.findfont("Arial", fallback_to_default=False)
        return "Arial"
    except Exception:                                # noqa: BLE001
        return None


_TIP_FONT = _tip_font()


def _fmt(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{number:.5g}" if np.isfinite(number) else str(number)


def _all_axes(figure):
    """The figure's axes and their inset (child) axes, in a stable order."""
    out, todo = [], list(figure.axes)
    while todo:
        ax = todo.pop(0)
        if all(ax is not seen for seen in out):
            out.append(ax)
            todo.extend(getattr(ax, "child_axes", []))
    return out


def _navigable(ax):
    return (ax is not None and ax.get_visible() and ax.get_navigate()
            and getattr(ax, "_colorbar", None) is None)


def _same(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    return a.shape == b.shape and np.allclose(a, b, rtol=1e-9, atol=0.0)


class _ZoomTicks(Locator):
    """Fixed ticks while the view is the saved one; automatic after a zoom."""

    def __init__(self, fixed, home):
        self.fixed, self.home = fixed, home
        self.auto = MaxNLocator("auto", steps=[1, 2, 2.5, 5, 10])

    def set_axis(self, axis):
        super().set_axis(axis)
        self.fixed.set_axis(axis)
        self.auto.set_axis(axis)

    def __call__(self):
        lo, hi = sorted(float(v) for v in self.axis.get_view_interval())
        if _same((lo, hi), self.home):
            return self.fixed()
        return self.auto()

    def tick_values(self, vmin, vmax):
        return self.auto.tick_values(vmin, vmax)


def _live_ticks(figure):
    """Let fixed numeric ticks follow a zoom (MATLAB's rule on 1c's axes)."""
    for ax in _all_axes(figure):
        if getattr(ax, "_colorbar", None) is not None:
            continue
        for axis in (ax.xaxis, ax.yaxis):
            home = tuple(sorted(float(v) for v in axis.get_view_interval()))
            locator = axis.get_major_locator()
            if isinstance(locator, MatlabTicks):
                locator.home = home
            elif (type(locator) is FixedLocator
                  and isinstance(axis.get_major_formatter(), ScalarFormatter)):
                axis.set_major_locator(_ZoomTicks(locator, home))


def _tip_at(ax, event, skip=()):
    """(x, y, text) of the data under a click, MATLAB data-tip style; or None.

    The nearest marker or line vertex within reach wins; otherwise the image,
    mesh, step histogram or bar under the cursor.
    """
    px, py = float(event.x), float(event.y)
    ratio = float(getattr(ax.figure.canvas, "device_pixel_ratio", 1) or 1)
    reach = TIP_REACH * max(1.0, ratio)
    best = None
    for artist in ax.get_children():
        if any(artist is s for s in skip) or not artist.get_visible():
            continue
        values = None
        if isinstance(artist, Line2D):
            xy = np.asarray(artist.get_xydata(), float)
            transform = artist.get_transform()
        elif isinstance(artist, PathCollection):
            xy = np.asarray(artist.get_offsets(), float)
            transform = artist.get_offset_transform()
            values = artist.get_array()
        else:
            continue
        if xy.ndim != 2 or not len(xy):
            continue
        screen = transform.transform(xy)
        distance = np.hypot(screen[:, 0] - px, screen[:, 1] - py)
        distance[~np.isfinite(distance)] = np.inf
        i = int(np.argmin(distance))
        if distance[i] <= reach and (best is None or distance[i] < best[0]):
            text = f"X {_fmt(xy[i, 0])}\nY {_fmt(xy[i, 1])}"
            if values is not None and np.ndim(values) == 1 and len(values) == len(xy):
                text += f"\nValue {_fmt(values[i])}"
            best = (distance[i], float(xy[i, 0]), float(xy[i, 1]), text)
    if best is not None:
        return best[1:]
    x, y = event.xdata, event.ydata
    if x is None or y is None:
        return None
    for artist in reversed(ax.get_children()):
        if any(artist is s for s in skip) or not artist.get_visible():
            continue
        if isinstance(artist, (AxesImage, QuadMesh)):
            inside, _detail = artist.contains(event)
            value = artist.get_cursor_data(event) if inside else None
            if value is None:
                continue
            if np.ndim(value):
                shown = ", ".join(_fmt(v) for v in np.ravel(value)[:3])
                return float(x), float(y), f"X {_fmt(x)}\nY {_fmt(y)}\nRGB {shown}"
            return float(x), float(y), f"X {_fmt(x)}\nY {_fmt(y)}\nValue {_fmt(value)}"
        if isinstance(artist, StepPatch):
            heights, edges = (np.asarray(v, float) for v in artist.get_data()[:2])
            k = int(np.searchsorted(edges, x)) - 1
            if 0 <= k < len(heights):
                return (float(x), float(heights[k]),
                        f"X {_fmt(edges[k])} – {_fmt(edges[k + 1])}\nY {_fmt(heights[k])}")
        if (isinstance(artist, Rectangle) and artist is not ax.patch
                and artist.get_width() > 0 and artist.contains(event)[0]):
            centre = artist.get_x() + artist.get_width() / 2.0
            top = artist.get_y() + artist.get_height()
            return float(centre), float(top), f"X {_fmt(centre)}\nY {_fmt(artist.get_height())}"
    return None


class _Canvas(FigureCanvasQTAgg):
    """Draws the figure at the dpi that fills the widget; inches stay fixed."""

    def __init__(self, figure, rc=None):
        self.inches = tuple(float(v) for v in figure.get_size_inches())
        self._owed = False                    # a draw asked for while hidden
        # the rcParams the figure was saved under (safi_live_figure.rc_values)
        self.rc = dict(rc or {})
        super().__init__(figure)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)

    def draw(self):
        # the figure's own rcParams for as long as it draws -- its tick labels
        # are made then -- and not a moment longer: set for good, they drew
        # the panel's other figures in Arial, their Chinese as boxes
        with matplotlib.rc_context(self.rc):
            super().draw()

    def draw_idle(self):
        # the 1c preview stacks three pages: draw only the one on show (a
        # 1.5 M-point Fig.1 costs about a second a draw), the others on showing
        if self.isVisible():
            super().draw_idle()
        else:
            self._owed = True

    def showEvent(self, event):
        super().showEvent(event)
        if self._owed:
            self._owed = False
            super().draw_idle()

    def resizeEvent(self, event):
        if self.figure is not None and event.size().width() > 0:
            ratio = self.device_pixel_ratio or 1
            dpi = event.size().width() * ratio / self.inches[0]
            self.figure._original_dpi = dpi / ratio
            self.figure._set_dpi(dpi, forward=False)
        super().resizeEvent(event)


class _Frame(QWidget):
    """Keeps the canvas at the figure's proportions, centred."""

    def __init__(self, canvas, background, parent=None):
        super().__init__(parent)
        self.canvas = canvas
        canvas.setParent(self)
        self.aspect = canvas.inches[1] / canvas.inches[0]
        self.setAutoFillBackground(True)
        palette = self.palette()
        palette.setColor(self.backgroundRole(), QColor(background))
        self.setPalette(palette)
        self.setMinimumSize(160, 120)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        width, height = self.width(), self.height()
        w = width
        h = int(round(w * self.aspect))
        if h > height:
            h = height
            w = int(round(h / self.aspect))
        self.canvas.setGeometry((width - w) // 2, (height - h) // 2, max(w, 1), max(h, 1))


class _Toolbar(NavigationToolbar2QT):
    """matplotlib's toolbar with MATLAB's tools and Chinese names."""

    toolitems = (
        ("还原", "回到这张图原来的范围（在图上双击也可以）", "home", "home"),
        ("后退", "上一个视图", "back", "back"),
        ("前进", "下一个视图", "forward", "forward"),
        (None, None, None, None),
        ("平移", "按住左键拖动平移；没选工具时左键拖动也是平移", "move", "pan"),
        ("放大", "单击放大一倍，或拖出矩形放大到矩形；滚轮随时可以缩放",
         "zoom_to_rect", "zoom"),
        ("缩小", "单击缩小一倍", "safi_zoom_out", "zoom_out"),
        ("数据提示", "单击数据点显示它的数值；按住 Shift 保留之前的提示",
         "safi_datatip", "datatip"),
        ("清除提示", "去掉图上的数据提示（Esc）", "safi_clear", "clear_tips"),
        (None, None, None, None),
        ("保存视图", "把现在看到的样子另存为 PNG（原图的尺寸与 dpi）",
         "filesave", "save_figure"),
    )

    def __init__(self, canvas, owner):
        self.owner = owner
        self.custom = None                    # "zoom_out" | "datatip" | None
        super().__init__(canvas, owner)
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.setIconSize(QSize(18, 18))
        for key in ("zoom_out", "datatip"):
            self._actions[key].setCheckable(True)

    def _icon(self, name):
        if not cbook._get_data_path("images", name).exists():
            return QIcon()                    # the tools matplotlib has no icon for
        return super()._icon(name)

    def pan(self, *args):
        self._set_custom(None)
        super().pan(*args)

    def zoom(self, *args):
        self._set_custom(None)
        super().zoom(*args)

    def zoom_out(self):
        self._toggle("zoom_out")

    def datatip(self):
        self._toggle("datatip")

    def clear_tips(self):
        self.owner.clear_tips()

    def save_figure(self, *args):
        self.owner.save_view()

    def _toggle(self, name):
        if self.mode is _Mode.PAN:
            super().pan()
        elif self.mode is _Mode.ZOOM:
            super().zoom()
        self._set_custom(None if self.custom == name else name)

    def _set_custom(self, name):
        self.custom = name
        for key in ("zoom_out", "datatip"):
            self._actions[key].setChecked(name == key)

    def mode_name(self):
        if self.mode is _Mode.PAN:
            return "pan"
        if self.mode is _Mode.ZOOM:
            return "zoom"
        return self.custom

    def set_mode_name(self, name):
        if name == "pan":
            self.pan()
        elif name == "zoom":
            self.zoom()
        elif name in ("zoom_out", "datatip"):
            self._toggle(name)

    def _update_cursor(self, event):
        if self.custom and _navigable(event.inaxes):
            cursor = Cursors.SELECT_REGION if self.custom == "zoom_out" else Cursors.HAND
            if self._last_cursor != cursor:
                self.canvas.set_cursor(cursor)
                self._last_cursor = cursor
            return
        super()._update_cursor(event)


class _Picture(QLabel):
    """A PNG shrunk to fit, for figures that have no zoomable copy."""

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setWordWrap(True)
        self.setMinimumSize(160, 120)
        self._pixmap = QPixmap()

    def set_pixmap(self, pixmap, fallback=""):
        self._pixmap = pixmap
        if pixmap.isNull():
            self.setPixmap(QPixmap())
            self.setText(fallback)
        else:
            self._fit()

    def set_text(self, text):
        self._pixmap = QPixmap()
        self.setPixmap(QPixmap())
        self.setText(text)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()

    def _fit(self):
        if self._pixmap.isNull():
            return
        shown = self._pixmap
        if shown.width() > self.width() or shown.height() > self.height():
            shown = shown.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                 Qt.TransformationMode.SmoothTransformation)
        self.setPixmap(shown)


class LiveFigure(QWidget):
    """A figure that zooms like a MATLAB figure; or a PNG / a note without one."""

    def __init__(self, parent=None, background="#16181d"):
        super().__init__(parent)
        self.background = background
        self.figure = self.canvas = self.toolbar = self.frame = None
        self.info = {}
        self._home = []
        self._tips = []
        self._cids = []
        self._pan = None
        self._press = None
        self._mode = None
        # an editing tool (the 1c preview's ROI tool) that the left button
        # serves when no toolbar tool is on; it re-attaches to each new figure
        self.tool = None
        self._burst = QTimer(self)
        self._burst.setSingleShot(True)
        self._burst.setInterval(400)
        self._burst.timeout.connect(self._push)

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)
        self.stack = QStackedWidget()
        self._layout.addWidget(self.stack, 1)
        self.static = QWidget()
        column = QVBoxLayout(self.static)
        column.setContentsMargins(0, 0, 0, 0)
        self.static_note = QLabel("")
        self.static_note.setWordWrap(True)
        self.static_note.hide()
        self.picture = _Picture()
        column.addWidget(self.static_note)
        column.addWidget(self.picture, 1)
        self.stack.addWidget(self.static)

    # ------------------------------------------------------------- content
    def show_figure(self, figure, info=None, keep_view=False):
        """Show a figure; ``keep_view`` keeps a zoom whose saved view matches."""
        old = self._views() if (keep_view and self.figure is not None) else None
        self._drop()
        self.figure, self.info = figure, dict(info or {})
        for ax in _all_axes(figure):
            ax.apply_aspect()                 # the limits as they are drawn
        _live_ticks(figure)
        self._home = [(tuple(ax.get_xlim()), tuple(ax.get_ylim()))
                      for ax in _all_axes(figure)]
        # tick labels as the PNG drew them, in this figure's draws only
        self.canvas = _Canvas(figure, store.rc_values(self.info))
        self.frame = _Frame(self.canvas, self.background)
        self.toolbar = _Toolbar(self.canvas, self)
        self._layout.insertWidget(0, self.toolbar)
        self.stack.addWidget(self.frame)
        self.stack.setCurrentWidget(self.frame)
        self._cids = [self.canvas.mpl_connect(name, handler) for name, handler in (
            ("scroll_event", self._on_scroll),
            ("button_press_event", self._on_press),
            ("motion_notify_event", self._on_motion),
            ("button_release_event", self._on_release),
            ("key_press_event", self._on_key))]
        self.toolbar.push_current()           # the saved view: 还原 and double-click
        if old is not None and self._apply(old):
            self.toolbar.push_current()
        if self._mode:
            self.toolbar.set_mode_name(self._mode)
        if self.tool is not None:
            self.tool.attach(self)
        self.canvas.draw_idle()

    def set_tool(self, tool):
        """Hand the left button to ``tool`` (press/motion/release/key, each
        returning whether it took the event), or back with None."""
        if self.tool is not None:
            self.tool.detach()
        self.tool = tool
        if tool is not None and self.figure is not None:
            tool.attach(self)
            self.canvas.draw_idle()

    def show_png(self, source, note=""):
        """A PNG (path or bytes) that has no zoomable copy, with a note."""
        self._drop()
        pixmap = QPixmap()
        if isinstance(source, (bytes, bytearray)):
            pixmap.loadFromData(bytes(source), "PNG")
        elif source:
            pixmap.load(str(source))
        self.static_note.setText(note)
        self.static_note.setVisible(bool(note))
        self.picture.set_pixmap(pixmap, fallback=note or "无法显示这张图")
        self.stack.setCurrentWidget(self.static)

    def show_text(self, text):
        self._drop()
        self.static_note.hide()
        self.picture.set_text(text)
        self.stack.setCurrentWidget(self.static)

    def _drop(self):
        self._burst.stop()
        self.clear_tips(draw=False)
        if self.tool is not None:
            self.tool.detach()
        if self.canvas is not None:
            for cid in self._cids:
                self.canvas.mpl_disconnect(cid)
        self._cids = []
        if self.toolbar is not None:
            self._mode = self.toolbar.mode_name()
            self._layout.removeWidget(self.toolbar)
            self.toolbar.deleteLater()
        if self.frame is not None:
            self.stack.removeWidget(self.frame)
            self.frame.deleteLater()
        self.figure = self.canvas = self.toolbar = self.frame = None
        self._home = []
        self._pan = self._press = None

    def _views(self):
        return [(home, (tuple(ax.get_xlim()), tuple(ax.get_ylim())))
                for home, ax in zip(self._home, _all_axes(self.figure))]

    def _apply(self, old):
        """A kept zoom onto the new figure, axes by axes; True if any moved."""
        axes = _all_axes(self.figure)
        if len(axes) != len(old):
            return False
        moved = False
        for ax, home, (old_home, old_view) in zip(axes, self._home, old):
            if _navigable(ax) and _same(home, old_home) and not _same(old_view, old_home):
                ax.set_xlim(old_view[0])
                ax.set_ylim(old_view[1])
                moved = True
        return moved

    # -------------------------------------------------------- interaction
    def _axes_at(self, event):
        return event.inaxes if _navigable(event.inaxes) else None

    def _push(self):
        if self.toolbar is not None:
            self.toolbar.push_current()

    def zoom_about(self, ax, x, y, scale, keep_point=True):
        """Zoom ``ax`` by ``scale`` (>1 in) about screen point (x, y).

        ``keep_point``: the point stays under the cursor (the wheel); else the
        view is centred on it (MATLAB's zoom click). Through transData, so log
        axes zoom by ratio and axis-ij stays upside down.
        """
        x0, y0, x1, y1 = ax.bbox.extents
        if keep_point:
            box = (x + (x0 - x) / scale, y + (y0 - y) / scale,
                   x + (x1 - x) / scale, y + (y1 - y) / scale)
        else:
            half_w, half_h = (x1 - x0) / (2.0 * scale), (y1 - y0) / (2.0 * scale)
            box = (x - half_w, y - half_h, x + half_w, y + half_h)
        (a, b), (c, d) = ax.transData.inverted().transform([box[:2], box[2:]])
        if not np.all(np.isfinite([a, b, c, d])):
            return
        ax.set_xlim(a, c)
        ax.set_ylim(b, d)
        self.canvas.draw_idle()

    def _on_scroll(self, event):
        ax = self._axes_at(event)
        if ax is None or not event.step:
            return
        self.zoom_about(ax, event.x, event.y, WHEEL_STEP ** float(event.step))
        self._burst.start()                  # one history entry per burst

    def _on_press(self, event):
        toolbar = self.toolbar
        if toolbar is None:
            return
        if event.dblclick and event.button == 1 and event.inaxes is not None:
            self._pan = None
            toolbar.home()
            return
        ax = self._axes_at(event)
        if toolbar.mode is not _Mode.NONE:
            if toolbar.mode is _Mode.ZOOM and event.button == 1 and ax is not None:
                self._press = (event.x, event.y)
            return
        if (not toolbar.custom and self.tool is not None
                and self.tool.press(event)):
            return
        if ax is None or event.button != 1:
            return
        if toolbar.custom == "zoom_out":
            self.zoom_about(ax, event.x, event.y, 0.5, keep_point=False)
            toolbar.push_current()
        elif toolbar.custom == "datatip":
            self.add_tip(ax, event, keep=(event.key == "shift"))
        else:                                 # MATLAB's default: drag to pan
            ax.start_pan(event.x, event.y, 1)
            self._pan = (ax, event.x, event.y)

    def _on_motion(self, event):
        if self.tool is not None and self.tool.motion(event):
            return
        if self._pan is not None:
            self._pan[0].drag_pan(1, event.key, event.x, event.y)
            self.canvas.draw_idle()

    def _on_release(self, event):
        if self.tool is not None and self.tool.release(event):
            return
        if self._pan is not None:
            ax, x, y = self._pan
            self._pan = None
            ax.end_pan()
            if abs(event.x - x) + abs(event.y - y) > 3:
                self.toolbar.push_current()
            return
        if self._press is not None and self.toolbar.mode is _Mode.ZOOM:
            x, y = self._press
            ax = self._axes_at(event)
            # a click, not a rectangle: matplotlib ignores it, MATLAB zooms 2x
            if ax is not None and abs(event.x - x) < 5 and abs(event.y - y) < 5:
                self.zoom_about(ax, event.x, event.y, 2.0, keep_point=False)
                self.toolbar.push_current()
        self._press = None

    def fit_view(self):
        """Back to the whole figure, as the toolbar's home button does."""
        toolbar = getattr(self, "toolbar", None)
        if toolbar is not None and self.figure is not None:
            toolbar.home()

    def _on_key(self, event):
        if self.tool is not None and self.tool.key(event):
            return
        if event.key == "escape":
            self.clear_tips()

    # ----------------------------------------------------------- data tips
    def add_tip(self, ax, event, keep=False):
        found = _tip_at(ax, event, self._tips)
        if found is None:
            return False
        x, y, text = found
        if not keep:
            self.clear_tips(draw=False)
        dot = Line2D([x], [y], linestyle="none", marker="o", markersize=5,
                     markerfacecolor="black", markeredgecolor="white",
                     markeredgewidth=0.8, zorder=1e5, clip_on=False)
        ax.add_artist(dot)
        style = {"fontfamily": _TIP_FONT} if _TIP_FONT else {}
        note = ax.annotate(text, xy=(x, y), xytext=(10, 10), textcoords="offset points",
                           fontsize=9, ha="left", va="bottom", zorder=1e5,
                           annotation_clip=False,
                           bbox={"boxstyle": "square,pad=0.35", "facecolor": "white",
                                 "edgecolor": "0.15", "linewidth": 0.6}, **style)
        self._tips += [dot, note]
        self.canvas.draw_idle()
        return True

    def clear_tips(self, draw=True):
        for artist in self._tips:
            try:
                artist.remove()
            except (ValueError, NotImplementedError):
                pass
        self._tips = []
        if draw and self.canvas is not None:
            self.canvas.draw_idle()

    # ---------------------------------------------------------------- save
    def save_view(self):
        """What is shown, at the saved figure's size and dpi."""
        if self.figure is None:
            return
        title = os.path.splitext(self.info.get("title") or "figure")[0]
        path, _filter = QFileDialog.getSaveFileName(
            self, "保存当前视图", title + "_view.png", "PNG (*.png)")
        if not path:
            return
        if not path.lower().endswith(".png"):
            path += ".png"                     # PNG only: no SVG or PDF (D-056)
        try:
            with store.rc_context(self.info):
                self.figure.savefig(path, dpi=float(self.info.get("dpi") or 144),
                                    metadata={"Software": "SAFI"})
        except Exception as exc:                     # noqa: BLE001
            QMessageBox.warning(self, "保存失败", f"{type(exc).__name__}: {exc}")
        self.canvas.draw_idle()


class LiveWindow(QMainWindow):
    """The window a double-clicked .pyzw opens."""

    def __init__(self, figure, info, path):
        super().__init__()
        self.path = path
        title = info.get("title") or os.path.basename(path)
        self.setWindowTitle(f"{os.path.splitext(title)[0]} — SAFI 图")
        self.view = LiveFigure(self, background="#e8e8e8")
        self.setCentralWidget(self.view)
        self.view.show_figure(figure, info)
        notes = []
        if info.get("matplotlib") != matplotlib.__version__:
            notes.append(f"这张图用 matplotlib {info.get('matplotlib')} 存，这里是 "
                         f"{matplotlib.__version__}，显示可能不完全一样")
        png = os.path.splitext(path)[0] + ".png"
        if info.get("png_sha256") and os.path.isfile(png):
            try:
                if store.file_sha256(png) != info["png_sha256"]:
                    notes.append("旁边的 PNG 在这张图之后又画过，两者不是同一次的结果")
            except OSError:
                pass
        self.statusBar().showMessage(
            "；".join(notes) or "滚轮缩放 · 左键拖动平移 · 双击还原 · 工具栏有放大、缩小、数据提示")
        screen = QApplication.primaryScreen().availableGeometry()
        width_in, height_in = (float(v) for v in figure.get_size_inches())
        scale = min(0.9 * screen.width() / (width_in * 96.0),
                    0.85 * screen.height() / (height_in * 96.0), 1.0)
        self.resize(int(width_in * 96.0 * scale), int(height_in * 96.0 * scale) + 80)


def main(argv=None):
    """Open a .pyzw (the archive itself when run as one); ``--check`` draws once."""
    argv = list(sys.argv if argv is None else argv)
    check = "--check" in argv
    args = [a for a in argv if a != "--check"]
    path = args[1] if len(args) > 1 else (args[0] if args else "")
    app = QApplication.instance() or QApplication(args[:1] or ["safi"])
    try:
        figure, info = store.read_pyzw(path, any_version=True)
    except Exception as exc:                         # noqa: BLE001
        text = f"打不开这张图：\n{type(exc).__name__}: {exc}\n\n旁边同名的 PNG 是同一张图。"
        if check:
            print(text, file=sys.stderr)
        else:
            QMessageBox.critical(None, "SAFI 图", text)
        return 1
    window = LiveWindow(figure, info, path)
    window.show()
    if check:
        app.processEvents()
        window.view.canvas.draw()
        print(f"SAFI live figure OK: {len(figure.axes)} axes, "
              f"{window.view.canvas.get_width_height()} px, viewer {__file__}")
        window.close()
        return 0
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
