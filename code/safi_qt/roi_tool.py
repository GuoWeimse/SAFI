"""Rotatable analysis ROIs drawn on the 1c preview's Fig.2 (D-057).

The rectangles are the 事件筛选 page's analysis ROIs -- centre (row, col),
width and height in camera pixels and an angle, validated by
safi_regional.validate_roi -- with the ROI editor's handles and geometry
(dialogs/roi_editor.py), but drawn on the live Fig.2 itself, over the mask
and the events. As MATLAB's drawrectangle('Rotatable', true):

* drag on an empty spot: a new rectangle;
* drag inside one: move it; a corner: resize about the centre; the middle
  of a side: that side only; the round handle above it: rotate;
* a click selects; Delete removes the selected one.

Fig.2's axes run in MATLAB's 1-based pixels (x = col + 1, y = row + 1), as
1c's dots and ROI outlines do. The overlay is blitted -- animated artists
over the last full drawing -- so dragging does not redraw a figure of
1.5 M dots. With ``editing`` off the rectangles are only drawn.
"""
from __future__ import annotations

import copy
import math
import os
import sys

import numpy as np
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import safi_regional as regional  # noqa: E402

SELECTED = "#2ee6a0"
UNSELECTED = "#ffcc33"
#: how near (screen px) a press must be to a handle
HIT_PX = 8
#: the rotation handle sits this far (screen px) beyond the top side
ROTATE_GAP_PX = 18
#: a new rectangle spans at least this many camera pixels each way
MIN_NEW_PX = 1.0
MIN_SIZE_PX = 1e-3


def local_to_image(roi, local_x, local_y):
    """A point in the ROI's own frame as (row, col) -- the ROI editor's map."""
    theta = math.radians(roi["angle_deg"])
    return (roi["center"][0] + local_x * math.sin(theta) + local_y * math.cos(theta),
            roi["center"][1] + local_x * math.cos(theta) - local_y * math.sin(theta))


class RoiTool:
    """LiveFigure's left-button tool for analysis ROIs (see the module doc)."""

    def __init__(self, on_change=None, on_select=None):
        self.rois = []                 # validated, camera pixels, 0-based
        self.selected_id = None
        self.next_id = 1
        self.editing = False
        self.on_change = on_change     # the list or a geometry changed
        self.on_select = on_select     # another rectangle was picked
        self.live = self.ax = self.canvas = None
        self._artists = []
        self._drag = None
        self._background = None
        self._cid = None

    # ----------------------------------------------------------------- state
    def set_rois(self, rois, next_id=None, selected_id=None):
        self.rois = [regional.validate_roi(roi) for roi in (rois or [])]
        ids = [roi["id"] for roi in self.rois]
        self.next_id = max([int(next_id or 0), 1] + [i + 1 for i in ids])
        if selected_id in ids:
            self.selected_id = selected_id
        elif self.selected_id not in ids:
            self.selected_id = ids[-1] if ids else None
        self.refresh()

    def set_editing(self, on):
        self.editing = bool(on)
        self._drag = None
        self.refresh()

    def selected(self):
        return next((roi for roi in self.rois if roi["id"] == self.selected_id), None)

    def delete_selected(self):
        roi = self.selected()
        if roi is None:
            return False
        self.rois = [r for r in self.rois if r["id"] != roi["id"]]
        self.selected_id = self.rois[-1]["id"] if self.rois else None
        self.refresh()
        if self.on_change is not None:
            self.on_change(self)
        return True

    # ---------------------------------------------------------------- attach
    def attach(self, live):
        """Draw on ``live``'s image axes (Fig.2's first axes with an image)."""
        self.detach()
        figure = live.figure
        axes = next((ax for ax in figure.axes if ax.images), None) if figure else None
        if axes is None:
            return
        self.live, self.ax, self.canvas = live, axes, live.canvas
        self._cid = self.canvas.mpl_connect("draw_event", self._on_draw)
        self._build()

    def detach(self):
        if self.canvas is not None and self._cid is not None:
            self.canvas.mpl_disconnect(self._cid)
        for artist in self._artists:
            try:
                artist.remove()
            except (ValueError, NotImplementedError, AttributeError):
                pass
        self._artists, self._cid, self._background, self._drag = [], None, None, None
        self.live = self.ax = self.canvas = None

    def refresh(self):
        if self.ax is not None:
            self._build()
            self._blit()

    # ------------------------------------------------------------- geometry
    def _screen(self, row, col):
        return self.ax.transData.transform((col + 1.0, row + 1.0))

    def _screen_per_pixel(self):
        a = self.ax.transData.transform((1.0, 1.0))
        b = self.ax.transData.transform((2.0, 1.0))
        return max(abs(b[0] - a[0]), 1e-6)

    def rotation_handle(self, roi):
        theta = math.radians(roi["angle_deg"])
        distance = roi["height_px"] / 2 + ROTATE_GAP_PX / self._screen_per_pixel()
        return (roi["center"][0] - distance * math.cos(theta),
                roi["center"][1] + distance * math.sin(theta))

    @staticmethod
    def edge_handles(roi):
        half_w, half_h = roi["width_px"] / 2, roi["height_px"] / 2
        return [local_to_image(roi, -half_w, 0), local_to_image(roi, half_w, 0),
                local_to_image(roi, 0, -half_h), local_to_image(roi, 0, half_h)]

    def _hit(self, event):
        roi = self.selected()
        if roi is not None:
            hx, hy = self._screen(*self.rotation_handle(roi))
            if math.hypot(event.x - hx, event.y - hy) <= HIT_PX:
                return roi, "rotate"
            for corner in regional.roi_polygon(roi):
                cx, cy = self._screen(*corner)
                if math.hypot(event.x - cx, event.y - cy) <= HIT_PX:
                    return roi, "corner"
            for index, edge in enumerate(self.edge_handles(roi)):
                ex, ey = self._screen(*edge)
                if math.hypot(event.x - ex, event.y - ey) <= HIT_PX:
                    return roi, "width" if index < 2 else "height"
        point = np.array([[event.ydata - 1.0, event.xdata - 1.0]])
        for roi in reversed(self.rois):
            if regional.select_roi_points(point, roi)[0][0]:
                return roi, "move"
        return None

    # ---------------------------------------------------------------- events
    def press(self, event):
        if (not self.editing or self.ax is None or event.inaxes is not self.ax
                or event.button != 1 or event.xdata is None):
            return False
        point = (event.ydata - 1.0, event.xdata - 1.0)
        hit = self._hit(event)
        if hit is None:
            self._drag = {"kind": "create", "start": point, "now": point}
        else:
            roi, kind = hit
            if roi["id"] != self.selected_id:
                self.selected_id = roi["id"]
                if self.on_select is not None:
                    self.on_select(self)
            self._drag = {"kind": kind, "start": point, "roi": copy.deepcopy(roi)}
        self.refresh()
        return True

    def motion(self, event):
        if self._drag is None:
            return False
        if event.inaxes is not self.ax or event.xdata is None:
            return True                     # keep the drag, wait for the axes
        row, col = event.ydata - 1.0, event.xdata - 1.0
        drag = self._drag
        if drag["kind"] == "create":
            drag["now"] = (row, col)
        else:
            self._reshape(self.selected(), drag, row, col)
        self.refresh()
        return True

    def release(self, event):
        if self._drag is None:
            return False
        drag, self._drag = self._drag, None
        changed = False
        if drag["kind"] == "create":
            (r0, c0), (r1, c1) = drag["start"], drag["now"]
            # a click is not a rectangle
            if abs(r1 - r0) >= MIN_NEW_PX and abs(c1 - c0) >= MIN_NEW_PX:
                roi = regional.validate_roi({
                    "id": self.next_id, "name": f"ROI {self.next_id}",
                    "center": [(r0 + r1) / 2, (c0 + c1) / 2],
                    "width_px": abs(c1 - c0), "height_px": abs(r1 - r0),
                    "angle_deg": 0.0})
                self.rois.append(roi)
                self.selected_id = roi["id"]
                self.next_id += 1
                changed = True
        else:
            roi = self.selected()
            changed = roi is not None and roi != regional.validate_roi(drag["roi"])
        self.refresh()
        if changed and self.on_change is not None:
            self.on_change(self)
        return True

    def key(self, event):
        if self.editing and event.key in ("delete", "backspace"):
            return self.delete_selected()
        return False

    @staticmethod
    def _reshape(roi, drag, row, col):
        """The ROI editor's drag rules (dialogs/roi_editor.py, drag_to)."""
        if roi is None:
            return
        original, kind = drag["roi"], drag["kind"]
        if kind == "move":
            start = drag["start"]
            roi["center"] = [original["center"][0] + row - start[0],
                             original["center"][1] + col - start[1]]
        elif kind in ("corner", "width", "height"):
            theta = math.radians(original["angle_deg"])
            dr = row - original["center"][0]
            dc = col - original["center"][1]
            local_x = dc * math.cos(theta) + dr * math.sin(theta)
            local_y = -dc * math.sin(theta) + dr * math.cos(theta)
            if kind in ("corner", "width"):
                roi["width_px"] = max(MIN_SIZE_PX, 2 * abs(local_x))
            if kind in ("corner", "height"):
                roi["height_px"] = max(MIN_SIZE_PX, 2 * abs(local_y))
        else:
            roi["angle_deg"] = regional.validate_roi(dict(
                roi, angle_deg=math.degrees(math.atan2(
                    row - roi["center"][0], col - roi["center"][1])) + 90))["angle_deg"]

    # --------------------------------------------------------------- drawing
    def _add(self, artist):
        artist.set_animated(True)
        artist.set_zorder(1e4)
        self.ax.add_artist(artist)            # drawn, not autoscaled
        self._artists.append(artist)

    def _build(self):
        for artist in self._artists:
            try:
                artist.remove()
            except (ValueError, NotImplementedError, AttributeError):
                pass
        self._artists = []
        if self.ax is None:
            return
        for roi in self.rois:
            chosen = self.editing and roi["id"] == self.selected_id
            ring = regional.roi_polygon(roi)
            ring = np.vstack([ring, ring[:1]]) + 1.0
            color = SELECTED if chosen else UNSELECTED
            self._add(Line2D(ring[:, 1], ring[:, 0], color=color,
                             linewidth=1.6 if chosen else 1.0))
            label = self.ax.text(ring[0, 1], ring[0, 0], f" {roi['name']}",
                                 color=color, fontsize=8, ha="left", va="bottom",
                                 clip_on=True)
            self._artists.append(label)
            label.set_animated(True)
            label.set_zorder(1e4)
        roi = self.selected()
        if self.editing and roi is not None:
            corners = regional.roi_polygon(roi) + 1.0
            self._add(Line2D(corners[:, 1], corners[:, 0], linestyle="none",
                             marker="s", markersize=6, markerfacecolor="white",
                             markeredgecolor=SELECTED))
            edges = np.asarray(self.edge_handles(roi)) + 1.0
            self._add(Line2D(edges[:, 1], edges[:, 0], linestyle="none",
                             marker="o", markersize=4, markerfacecolor="white",
                             markeredgecolor=SELECTED))
            top = np.asarray(local_to_image(roi, 0, -roi["height_px"] / 2)) + 1.0
            handle = np.asarray(self.rotation_handle(roi)) + 1.0
            self._add(Line2D([top[1], handle[1]], [top[0], handle[0]],
                             color=SELECTED, linewidth=1.0))
            self._add(Line2D([handle[1]], [handle[0]], linestyle="none",
                             marker="o", markersize=7, markerfacecolor=SELECTED,
                             markeredgecolor="white"))
        if self._drag is not None and self._drag["kind"] == "create":
            (r0, c0), (r1, c1) = self._drag["start"], self._drag["now"]
            self._add(Line2D([c0 + 1, c1 + 1, c1 + 1, c0 + 1, c0 + 1],
                             [r0 + 1, r0 + 1, r1 + 1, r1 + 1, r0 + 1],
                             color=SELECTED, linewidth=1.0, linestyle="--"))

    def _on_draw(self, _event):
        # a full drawing (zoom, pan, resize) leaves the animated overlay out
        self._background = self.canvas.copy_from_bbox(self.canvas.figure.bbox)
        for artist in self._artists:
            self.ax.draw_artist(artist)

    def _blit(self):
        if self.canvas is None:
            return
        if self._background is None:
            self.canvas.draw_idle()
            return
        self.canvas.restore_region(self._background)
        for artist in self._artists:
            self.ax.draw_artist(artist)
        self.canvas.blit(self.canvas.figure.bbox)
