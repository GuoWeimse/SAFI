"""Zoomable copies of SAFI's figures: ``.pyzw`` files and the session cache.

D-055 (operator, 2026-11-05): the figures should zoom like MATLAB's, and open
straight from Python without SAFI. Every figure SAFI saves as a PNG
(safi_figures.save_figure / save_images_only) is also saved beside it as
``<name>.pyzw`` -- a Python zip application (PEP 441) holding the matplotlib
figure itself and a small viewer (safi_live_viewer). Windows opens .pyzw with
pythonw through the Python launcher, so a double-click shows the figure in a
window that zooms, pans and gives data tips like a MATLAB figure. SAFI's
figure window and the 1c preview show the same figure objects.

The figure travels as a pickle -- matplotlib's own objects as they are in
memory, not a documented file format. Hence:

* it opens with the matplotlib version that saved it; another version gets a
  plain message and the PNG (matplotlib only promises same-version pickles);
* a pickle someone else edited could run code. SAFI reads only figure.pkl
  from an archive (never its __main__.py) and unpickles it against an allow
  list: matplotlib's classes, the few numpy and builtin reconstructors that
  pickles use, and getattr limited to matplotlib objects' non-dunder
  attributes. Every archive is loaded once that way when it is written; a
  figure that does not load is not saved. A .pyzw is still a program: open
  only your own;
* each archive records the SHA-256 of the PNG it was saved with, so SAFI's
  figure window never shows a figure other than the PNG beside it.

Pickled as is, a figure carries what matplotlib recomputes on the next draw:
a Line2D holds its data four times over, an image its last rendering. Those
are left out (Fig.1 of a 55,000-event pass: 13 MB -> 7.6 MB), and a loaded
figure redraws to the same pixels as the PNG. A pyplot figure would also
re-register with pyplot when loaded (a stray window); that flag is cleared.

With save_live_figures off, a run from the panel still keeps a copy in the
session's temporary cache (SAFI_FIGURE_CACHE) for the figure window; the
cache is removed when SAFI exits. No Qt in this module: steps import it.
"""
from __future__ import annotations

import atexit
import hashlib
import io
import json
import os
import pickle
import shutil
import sys
import tempfile
import threading
import time
import warnings
import zipfile
import zlib

SUFFIX = ".pyzw"
FORMAT = 1
CACHE_ENV = "SAFI_FIGURE_CACHE"
SAVE_KEY = "save_live_figures"
#: the session cache keeps its newest figures within this
CACHE_CAP_BYTES = 2 * 1024 ** 3
#: the archive carries these beside the figure: the viewer, this module (the
#: safe loader) and the classes 1c's tick labels are made of
MODULES = ("safi_live_viewer.py", "safi_live_figure.py", "safi_matlab_ticks.py")
#: rcParams the parts matplotlib rebuilds on loading are drawn with -- tick
#: labels come back from rcParams, not from the saved figure -- so a loaded
#: figure is drawn as it was saved (Arial, safi_figures) wherever it opens
RC_KEYS = ("font.family", "font.sans-serif", "font.serif", "font.size",
           "mathtext.fontset", "mathtext.default", "axes.formatter.use_mathtext",
           "axes.unicode_minus", "text.hinting", "text.hinting_factor",
           "text.antialiased")

_MAIN = '''"""Opens this SAFI figure (D-055): Python with matplotlib and PySide6."""
import sys


def _fail(text):
    try:
        import tkinter
        from tkinter import messagebox
        root = tkinter.Tk()
        root.withdraw()
        messagebox.showerror("SAFI 图", text)
        root.destroy()
    except Exception:
        print(text, file=sys.stderr)


try:
    import safi_live_viewer
except Exception as exc:
    _fail("打开这张图要用装有 matplotlib 和 PySide6 的 Python。\\n\\n"
          + type(exc).__name__ + ": " + str(exc)
          + "\\n\\n旁边同名的 PNG 是同一张图。")
    sys.exit(1)
sys.exit(safi_live_viewer.main([sys.argv[0], *sys.argv[1:]]))
'''


# ------------------------------------------------------------------ pickling
def _classes():
    from matplotlib.figure import Figure
    from matplotlib.image import _ImageBase
    from matplotlib.lines import Line2D
    from matplotlib.path import Path
    return Figure, _ImageBase, Line2D, Path


class _Pickler(pickle.Pickler):
    """Leaves out what the next draw recomputes; see the module docstring."""

    def __init__(self, stream, protocol):
        super().__init__(stream, protocol=protocol)
        self._protocol = protocol             # the C pickler has no .proto
        self._figure, self._image, self._line, self._path = _classes()

    def reducer_override(self, obj):
        if isinstance(obj, self._line):
            return self._slim(obj, self._line_state)
        if isinstance(obj, self._image):
            return self._slim(obj, self._image_state)
        if isinstance(obj, self._figure):
            return self._slim(obj, self._figure_state)
        return NotImplemented

    def _slim(self, obj, edit):
        reduced = obj.__reduce_ex__(self._protocol)
        if (not isinstance(reduced, tuple) or len(reduced) < 3
                or not isinstance(reduced[2], dict)):
            return NotImplemented
        return (reduced[0], reduced[1], edit(dict(reduced[2]))) + tuple(reduced[3:])

    def _line_state(self, state):
        import numpy as np
        # recache() rebuilds _x, _y, _xy and _path from _xorig / _yorig; the
        # empty path only carries the interpolation steps recache reads
        path = state.get("_path")
        steps = getattr(path, "_interpolation_steps", 1) if path is not None else 1
        state["_path"] = self._path(np.empty((0, 2)), _interpolation_steps=steps)
        for name in ("_x", "_y", "_xy", "_x_filled", "_transformed_path"):
            if name in state:
                state[name] = None
        state["_invalidx"] = state["_invalidy"] = True
        return state

    @staticmethod
    def _image_state(state):
        if "_imcache" in state:
            state["_imcache"] = None
        return state

    @staticmethod
    def _figure_state(state):
        state["_restore_to_pylab"] = False
        return state


def figure_bytes(fig) -> bytes:
    """The figure as a pickle, without the caches the next draw rebuilds."""
    buffer = io.BytesIO()
    _Pickler(buffer, pickle.HIGHEST_PROTOCOL).dump(fig)
    return buffer.getvalue()


# ------------------------------------------------------------------- loading
_NUMPY = {
    ("numpy", "dtype"), ("numpy", "ndarray"),
    ("numpy._core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"), ("numpy.core.multiarray", "scalar"),
    ("numpy._core.numeric", "_frombuffer"), ("numpy.core.numeric", "_frombuffer"),
    ("numpy.ma", "MaskedArray"), ("numpy.ma.core", "MaskedArray"),
    ("numpy.ma.core", "_mareconstruct"), ("numpy.ma.core", "MaskedConstant"),
}
_BUILTINS = {"object", "slice", "set", "frozenset", "complex", "bytearray", "range"}
_OTHER = {("collections", "OrderedDict"), ("functools", "partial"),
          ("copyreg", "_reconstructor")}
#: matplotlib modules that open files, start programs or switch backends:
#: none of their names is needed to rebuild a figure. Elsewhere only classes
#: pass, and the functions listed in _FUNCTIONS
_DENIED = ("matplotlib.backends", "matplotlib.animation", "matplotlib.testing",
           "matplotlib.pyplot", "matplotlib.sphinxext")
#: matplotlib functions (not classes) that figure pickles do reference
_FUNCTIONS = {("matplotlib.artist", "_stale_axes_callback"),
              ("matplotlib.axis", "Axis._format_with_dict"),
              ("matplotlib.backend_bases", "_key_handler"),
              ("matplotlib.backend_bases", "_mouse_handler"),
              ("matplotlib.cbook", "_exception_printer")}


def _matplotlib_owned(module):
    return (module == "matplotlib" or module.startswith("matplotlib.")) and not any(
        module == denied or module.startswith(denied + ".") for denied in _DENIED)


def _safe_getattr(obj, name, *default):
    """getattr for the bound methods matplotlib pickles, and nothing else."""
    owner = type(obj).__module__
    if not str(name).startswith("__") and (
            _matplotlib_owned(owner) or owner == "safi_matlab_ticks"
            or (type(obj) is list and name == "remove")):
        return getattr(obj, name, *default)
    raise pickle.UnpicklingError(f"图里有不允许的属性访问：{type(obj).__name__}.{name}")


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "builtins" and name == "getattr":
            return _safe_getattr
        if ((module, name) in _NUMPY or (module, name) in _OTHER
                or (module == "builtins" and name in _BUILTINS)
                or (module, name) in _FUNCTIONS):
            return super().find_class(module, name)
        if _matplotlib_owned(module) or module == "safi_matlab_ticks":
            found = super().find_class(module, name)
            if isinstance(found, type):
                return found
        raise pickle.UnpicklingError(f"图里有不允许的对象：{module}.{name}")


def loads(data: bytes):
    """A figure from :func:`figure_bytes`, unpickled against the allow list."""
    return _Unpickler(io.BytesIO(data)).load()


# ------------------------------------------------------------------ archives
_SOURCES = {}


def _source(name):
    """This module's companions as text, from the code folder or the package."""
    if name not in _SOURCES:
        here = os.path.dirname(os.path.abspath(__file__))
        places = [os.path.join(here, name)]
        bundle = getattr(sys, "_MEIPASS", None)
        if bundle:                    # the Windows package (SAFI.spec LIVE_SOURCES)
            places += [os.path.join(bundle, "safi_live", name),
                       os.path.join(bundle, "source", name)]
        for place in places:
            if os.path.isfile(place):
                with open(place, encoding="utf-8") as stream:
                    _SOURCES[name] = stream.read()
                break
        else:
            raise FileNotFoundError(f"找不到 {name}")
    return _SOURCES[name]


def _shebang():
    """The Python minor version that saved the figure: its pickle needs it."""
    return f"#!python{sys.version_info[0]}.{sys.version_info[1]}\n".encode("ascii")


def pyzw_bytes(fig, *, dpi, title="", png_sha256="") -> bytes:
    """The figure as a .pyzw archive; raises when it cannot be loaded back."""
    import matplotlib
    data = figure_bytes(fig)
    loads(data)                       # the loader must accept what was written
    width, height = (float(v) for v in fig.get_size_inches())
    info = {"format": FORMAT, "title": str(title), "dpi": float(dpi),
            "size_in": [width, height], "matplotlib": matplotlib.__version__,
            "python": "%d.%d.%d" % sys.version_info[:3],
            "png_sha256": str(png_sha256),
            "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
            "rc": {key: _plain(matplotlib.rcParams[key]) for key in RC_KEYS
                   if key in matplotlib.rcParams}}
    # incompressible floats (positions, intensities) are stored as they are
    sample = data[:1 << 20]
    deflate = bool(sample) and len(zlib.compress(sample, 1)) < 0.85 * len(sample)
    buffer = io.BytesIO()
    buffer.write(_shebang())
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("__main__.py", _MAIN, compress_type=zipfile.ZIP_DEFLATED)
        for name in MODULES:
            archive.writestr(name, _source(name), compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr("info.json", json.dumps(info, ensure_ascii=False, indent=1),
                         compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr("figure.pkl", data,
                         compress_type=zipfile.ZIP_DEFLATED if deflate else zipfile.ZIP_STORED,
                         compresslevel=1 if deflate else None)
    return buffer.getvalue()


def write_pyzw(fig, path, *, dpi, title="", png_sha256="") -> str:
    """Write :func:`pyzw_bytes` to ``path`` atomically; returns the path."""
    data = pyzw_bytes(fig, dpi=dpi, title=title, png_sha256=png_sha256)
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".safi_live_", suffix=SUFFIX, dir=folder)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return path


def _open(source):
    return zipfile.ZipFile(io.BytesIO(source) if isinstance(source, (bytes, bytearray))
                           else source)


def read_info(source) -> dict:
    """An archive's info.json (path or bytes), without loading the figure."""
    with _open(source) as archive:
        info = json.loads(archive.read("info.json").decode("utf-8"))
    if info.get("format") != FORMAT:
        raise ValueError("不是这一版 SAFI 存的可缩放图")
    return info


def read_pyzw(source, any_version=False):
    """(figure, info) from an archive (path or bytes); never runs its code.

    A figure saved by another matplotlib version raises ValueError unless
    ``any_version`` -- the standalone viewer tries anyway and says so.
    """
    import matplotlib
    with _open(source) as archive:
        info = json.loads(archive.read("info.json").decode("utf-8"))
        if info.get("format") != FORMAT:
            raise ValueError("不是这一版 SAFI 存的可缩放图")
        if info.get("matplotlib") != matplotlib.__version__ and not any_version:
            raise ValueError(f"这张图是用 matplotlib {info.get('matplotlib')} 存的，"
                             f"这里是 {matplotlib.__version__}")
        data = archive.read("figure.pkl")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore" if any_version else "default")
        figure = loads(data)
    return figure, info


def _plain(value):
    return list(value) if isinstance(value, (list, tuple)) else value


def rc_values(info):
    """The rcParams the figure was saved under (see RC_KEYS), those valid here."""
    import matplotlib
    out = {}
    for key, value in (info.get("rc") or {}).items():
        if key in RC_KEYS and key in matplotlib.rcParams:
            try:
                out[key] = matplotlib.RcParams.validate[key](value)
            except (ValueError, KeyError, TypeError):
                pass
    return out


def rc_context(info):
    """Those rcParams for one ``with`` block: a draw or a save of the figure.

    Its tick labels are made from rcParams when it is drawn, so they have to
    be in force then -- but only then. Set for good (``apply_rc``), the 1c
    figures' Arial stayed on in the panel after one had been shown, and the
    panel's own figures drew their Chinese as boxes (Arial has none).
    """
    import matplotlib
    return matplotlib.rc_context(rc_values(info))


def apply_rc(info):
    """Set the rcParams the figure was saved under (see RC_KEYS), for good.

    For a process that shows nothing else, such as the standalone viewer's
    check; a window among others draws in ``rc_context`` instead.
    """
    import matplotlib
    for key, value in rc_values(info).items():
        matplotlib.rcParams[key] = value


def is_archive(data) -> bool:
    """Whether bytes are a .pyzw archive (rather than, say, a PNG)."""
    return bool(data) and (data[:2] == b"#!" or data[:2] == b"PK")


# ------------------------------------------------- beside the PNG, or cached
def beside(png_path) -> str:
    return os.path.splitext(os.path.abspath(png_path))[0] + SUFFIX


def cached(png_path, cache) -> str:
    key = hashlib.sha1(os.path.normcase(os.path.abspath(png_path)).encode("utf-8"))
    return os.path.join(cache, key.hexdigest()[:32] + SUFFIX)


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _save_enabled():
    try:
        import safi_config
        return bool(safi_config.get(SAVE_KEY, True))
    except Exception:                                # noqa: BLE001
        return True


def remember(fig, png_path, dpi):
    """Keep a zoomable copy of the figure just saved as ``png_path``.

    Beside the PNG when save_live_figures is on, else in the session cache
    when a panel run set one, else nowhere. Never fails the step: a figure
    that cannot be kept gets a warning and stays a PNG.
    """
    save = _save_enabled()
    cache = os.environ.get(CACHE_ENV) or ""
    if not save and not (cache and os.path.isdir(cache)):
        return None
    try:
        target = beside(png_path) if save else cached(png_path, cache)
        write_pyzw(fig, target, dpi=dpi, title=os.path.basename(png_path),
                   png_sha256=file_sha256(png_path))
        if not save:
            _trim(cache)
        return target
    except Exception as exc:                         # noqa: BLE001
        warnings.warn(f"可缩放的图没有存下来（{os.path.basename(png_path)}）："
                      f"{type(exc).__name__}: {exc}", RuntimeWarning)
        return None


def recall(png_path):
    """(figure, info) that is exactly the PNG at ``png_path``, or None."""
    import matplotlib
    try:
        sha = file_sha256(png_path)
    except OSError:
        return None
    places = [beside(png_path)]
    cache = os.environ.get(CACHE_ENV)
    if cache:
        places.append(cached(png_path, cache))
    for place in places:
        try:
            info = read_info(place)
            if (info.get("png_sha256") == sha
                    and info.get("matplotlib") == matplotlib.__version__):
                return read_pyzw(place)
        except (OSError, ValueError, KeyError, zipfile.BadZipFile, pickle.UnpicklingError,
                EOFError, AttributeError, ImportError, TypeError):
            continue
    return None


def _trim(cache):
    """Drop the oldest cached figures once the cache passes its cap."""
    try:
        entries = [(os.stat(p).st_mtime, os.stat(p).st_size, p)
                   for p in (os.path.join(cache, n) for n in os.listdir(cache))
                   if p.endswith(SUFFIX)]
    except OSError:
        return
    total = sum(size for _t, size, _p in entries)
    for _t, size, path in sorted(entries):
        if total <= CACHE_CAP_BYTES * 0.8:
            break
        try:
            os.unlink(path)
            total -= size
        except OSError:
            pass


_cache_lock = threading.Lock()
_owned_cache = []


def session_cache() -> str:
    """This process's temporary figure cache, made on first use.

    Set in os.environ too, so the steps a panel run starts inherit it and
    :func:`recall` finds it; removed when the process exits.
    """
    with _cache_lock:
        path = os.environ.get(CACHE_ENV)
        if path and os.path.isdir(path):
            return path
        path = tempfile.mkdtemp(prefix="safi_figures_")
        os.environ[CACHE_ENV] = path
        if not _owned_cache:
            atexit.register(lambda: [shutil.rmtree(p, ignore_errors=True)
                                     for p in _owned_cache])
        _owned_cache.append(path)
        return path
