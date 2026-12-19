"""MATLAB's tick choice and tick labels, for 1c's figures and the live viewer.

Moved out of step3_events (D-054) so a 1c figure can be pickled for the
zoomable viewer: the formatter used to be a class defined inside a function,
which pickle cannot name. The functions are unchanged; step3_events imports
them under its old private names, so its PNGs are the same as before.

:class:`MatlabTicks` is the FixedLocator 1c used, plus the tick budget it was
chosen with. Saved figures are drawn exactly as before; once the live viewer
records the view the ticks were chosen for (``home``), a zoom picks new ticks
the way MATLAB re-ticks a zoomed axes, instead of leaving the fixed ones.
"""
from __future__ import annotations

import numpy as np
from matplotlib.ticker import FixedLocator, ScalarFormatter


def nice_steps(span):
    """1, 2 and 5 x 10^n, from three decades below ``span`` upwards."""
    p = 10.0 ** (np.floor(np.log10(span)) - 3)
    while True:
        for m in (1, 2, 5):
            yield m * p
        p *= 10.0


def ticks_within(lo, hi, step):
    # + 0.0 turns a -0.0 first tick into 0.0, which would print as a minus
    # sign and 0 (this module stays ASCII-safe: a .pyzw carries it alone)
    return step * np.arange(np.ceil(lo / step - 1e-9),
                            np.floor(hi / step + 1e-9) + 1) + 0.0


def matlab_ticks(lo, hi, max_ticks):
    """The ticks MATLAB puts on fixed limits: the finest 1/2/5 x 10^n step
    that leaves at most ``max_ticks`` marks inside."""
    if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
        return np.array([lo], float)
    for step in nice_steps(hi - lo):
        ticks = ticks_within(lo, hi, step)
        if len(ticks) <= max_ticks:
            return ticks


def matlab_exponent(ticks, colorbar=False):
    """The x10^n MATLAB writes under a set of ticks; 0 for none.

    n puts the largest label between 2 and 20: floor(log10(max tick / 2)).
    So 1e5 reads 10 x10^4, 1.5e6 reads 15 x10^5, 2.5e5 reads 2.5 x10^5 and
    5e4 reads 5 x10^4 (with 0.5, 1, 1.5 ... below it). Below 10^4 there is no
    multiplier. This reproduces all thirteen axes and colorbars with one of
    s3's Fig.1/3/4 (rz50, sgm0 and sgm100); axes and colorbars follow the
    same rule (``colorbar`` is accepted for the callers' clarity).
    """
    top = np.abs(np.asarray(ticks, float))
    top = float(top.max()) if len(top) else 0.0
    if top <= 0:
        return 0
    e = int(np.floor(np.log10(top / 2) + 1e-12))
    return e if e >= 4 else 0


class MatlabFormatter(ScalarFormatter):
    """MATLAB's tick labels: %g-style numbers under :func:`matlab_exponent`'s
    x10^n multiplier."""

    def __init__(self, colorbar=False):
        super().__init__(useOffset=False, useMathText=True)
        self.colorbar = colorbar

    def _set_order_of_magnitude(self):
        self.orderOfMagnitude = matlab_exponent(self.locs, self.colorbar)

    def __call__(self, x, pos=None):
        text = f"{x / 10.0 ** self.orderOfMagnitude:.10g}"
        return "\N{MINUS SIGN}" + text[1:] if text.startswith("-") else text


class MatlabTicks(FixedLocator):
    """1c's fixed MATLAB ticks, re-chosen by the live viewer after a zoom.

    ``home`` stays None in the pipeline, so a saved figure gets exactly the
    fixed ticks. The live viewer sets it to the (low, high) view the ticks
    were chosen for; any other view gets :func:`matlab_ticks` of that view
    with the same budget, as MATLAB re-ticks a zoomed axes.
    """

    def __init__(self, locs, max_ticks):
        super().__init__(locs)
        self.max_ticks = int(max_ticks)
        self.home = None

    def __call__(self):
        if self.home is not None and self.axis is not None:
            lo, hi = sorted(float(v) for v in self.axis.get_view_interval())
            span = max(abs(self.home[1] - self.home[0]), 1e-300)
            if (abs(lo - self.home[0]) > 1e-9 * span
                    or abs(hi - self.home[1]) > 1e-9 * span):
                ticks = matlab_ticks(lo, hi, self.max_ticks)
                return self.raise_if_exceeds(np.asarray(ticks, float))
        return super().__call__()
