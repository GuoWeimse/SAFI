"""Exceptions the panel shows in a message box instead of a traceback.

Kept apart from the flows that raise them: ``model`` needs ``FieldError`` and
``drift_flow`` already imports ``model``, so neither can hold the other's
exception.
"""
from __future__ import annotations


class FlowError(Exception):
    """Something the user needs told about, with a title."""

    def __init__(self, title, message):
        super().__init__(message)
        self.title = title
        self.message = message


class FieldError(FlowError, ValueError):
    """A panel field that cannot be read as its type (D-042).

    The message names the field the way the panel shows it, 「页 · 字段」（key）.
    It is a ``ValueError`` for the handlers that already catch one (run, the 1c
    preview, saving and loading) and a ``FlowError`` for the drift, particle and
    regional editors, so each of them puts it in a box.
    """

    def __init__(self, message):
        super().__init__("参数有问题", message)
