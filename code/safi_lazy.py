"""Modules imported when first used, not when the panel starts (D-071).

scipy.ndimage, scipy.optimize and the detector behind them take about a
second to import, and opening the panel calls none of them. ``lazy(name)``
stands in for ``import name``: the first attribute read imports the module
and every read returns the module's own attribute, so the code that uses it
runs exactly as before.
"""
from __future__ import annotations

import importlib


class _LazyModule:
    def __init__(self, name):
        self._name = name

    def __getattr__(self, attr):
        return getattr(importlib.import_module(self._name), attr)

    def __repr__(self):
        return f"<lazy module {self._name!r}>"


def lazy(name):
    """A stand-in for module ``name``, imported on first use."""
    return _LazyModule(name)
