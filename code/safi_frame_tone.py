"""How the detection preview shows a movie frame: brightness, contrast, gamma
and colour table (D-060).

The preview's display range (下限 / 上限, 自动, 逐帧自动, 跨样品锁定) picks
the counts shown as black and white. The operator asked to adjust contrast
as well as brightness, and other display parameters if possible. These act
on top of that range:

* ``brightness`` b, -1..1 (shown as %): every grey moves by b of the full
  scale. ImageJ's Brightness slider: the window shifts;
* ``contrast`` c, 0.2..5: the slope about the middle of the range, so the
  window narrows (c > 1) or widens (c < 1) about its centre. ImageJ's
  Contrast slider;
* ``gamma`` g, 0.2..5: grey ** g. Below 1 lifts the dim end (weak spots
  show), above 1 darkens it. Not 1 means the grey is no longer proportional
  to the counts;
* ``lut``: the colour table (灰度, 绿, …) and ``invert``.

As one formula, with level = (x - lo) / (hi - lo):

    v = clip(0.5 + c * (level - 0.5) + b, 0, 1) ** g,  then 1 - v if inverted

Display only: the frame, the detection, the filter and the config never see
them; what the preview shows is what its GIF/AVI export writes. At the
neutral settings (0, 1, 1, grey, not inverted) the preview keeps its old
code path, so a preview left at the defaults draws and exports exactly what
it did before.
"""
from __future__ import annotations

import math

import numpy as np

NEUTRAL = {"brightness": 0.0, "contrast": 1.0, "gamma": 1.0,
           "lut": "gray", "invert": False}
LIMITS = {"brightness": (-1.0, 1.0), "contrast": (0.2, 5.0),
          "gamma": (0.2, 5.0)}
# (key, caption). The markers are red crosses and cyan circles, so the red
# and cyan tables make them hard to see; the caller says so.
LUTS = (
    ("gray", "灰度"),
    ("green", "绿"),
    ("red", "红"),
    ("magenta", "品红"),
    ("cyan", "青"),
    ("hot", "热度 hot"),
    ("inferno", "inferno"),
    ("viridis", "viridis"),
)
_SINGLE = {"green": (0.0, 1.0, 0.0), "red": (1.0, 0.0, 0.0),
           "magenta": (1.0, 0.0, 1.0), "cyan": (0.0, 1.0, 1.0)}


def clean(tone=None):
    """A complete, valid set of settings: missing ones at their defaults,
    numbers clamped into LIMITS, anything unreadable left at the default."""
    out = dict(NEUTRAL)
    known = dict(LUTS)
    for key, value in dict(tone or {}).items():
        if key in LIMITS:
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(value):
                continue
            low, high = LIMITS[key]
            out[key] = min(max(value, low), high)
        elif key == "lut" and value in known:
            out[key] = value
        elif key == "invert":
            out[key] = bool(value)
    return out


def is_neutral(tone=None):
    """All five at their defaults: the picture is the plain grey window."""
    return clean(tone) == NEUTRAL


def window(lo, hi, tone=None):
    """``(black, white)``: the counts shown as black and white once brightness
    and contrast are applied (gamma bends the greys between them).

    Brightness 0 and contrast 1 return ``(lo, hi)`` untouched.
    """
    t = clean(tone)
    lo, hi = float(lo), float(hi)
    b, c = t["brightness"], t["contrast"]
    if b == 0.0 and c == 1.0:
        return lo, hi
    span = (hi - lo) / c
    black = 0.5 * (lo + hi) - 0.5 * span - b * span
    return black, black + span


def grey(frame, lo, hi, tone=None):
    """The frame as shown, 0 (black) .. 1 (white), before the colour table.

    At brightness 0 and contrast 1 the first step is the preview's old
    ``np.clip((frame - lo) / max(hi - lo, 1e-9), 0, 1)``.
    """
    t = clean(tone)
    values = np.asarray(frame, float)
    black, white = window(lo, hi, t)
    shown = np.clip((values - black) / max(white - black, 1e-9), 0, 1)
    if t["gamma"] != 1.0:
        shown = shown ** t["gamma"]
    if t["invert"]:
        shown = 1.0 - shown
    return shown


def colormap(lut="gray"):
    """The matplotlib colour map for a LUTS key (grey for an unknown one)."""
    import matplotlib
    from matplotlib.colors import LinearSegmentedColormap
    if lut in _SINGLE:
        return LinearSegmentedColormap.from_list(
            f"safi_{lut}", [(0.0, 0.0, 0.0), _SINGLE[lut]], N=256)
    return matplotlib.colormaps[lut if lut in dict(LUTS) else "gray"]


def lut_table(lut="gray"):
    """``(256, 3)`` uint8: the colour of each 8-bit grey level."""
    rgba = colormap(lut)(np.linspace(0.0, 1.0, 256))
    return np.round(rgba[:, :3] * 255.0).astype(np.uint8)


def rgb8(frame, lo, hi, tone=None):
    """The frame as shown, ``(rows, cols, 3)`` uint8: what the preview's
    native-pixel export writes. Grey levels are quantised as the old export
    did, ``(v * 255).astype(uint8)``."""
    t = clean(tone)
    index = (grey(frame, lo, hi, t) * 255).astype(np.uint8)
    if t["lut"] == "gray":
        return np.repeat(index[:, :, None], 3, axis=2)
    return lut_table(t["lut"])[index]
