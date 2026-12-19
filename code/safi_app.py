"""Windows/source entry point for the SAFI GUI and its step workers."""
from __future__ import annotations

import multiprocessing
import os
import runpy
import sys


def _restore_piped_output():
    """A windowed PyInstaller child still needs to stream logs to the GUI."""
    for name, fd in (("stdout", 1), ("stderr", 2)):
        if getattr(sys, name, None) is not None:
            continue
        try:
            stream = open(fd, "w", encoding="utf-8", errors="replace",
                          buffering=1, closefd=False)
        except OSError:
            stream = open(os.devnull, "w", encoding="utf-8")
        setattr(sys, name, stream)


def _step_names():
    from safi_qt import steps
    return set(steps.SCRIPTS) | steps.HELPER_SCRIPTS


def run_step(script):
    _restore_piped_output()
    if script not in _step_names():
        print(f"Unknown SAFI step: {script}", file=sys.stderr)
        return 2
    runpy.run_module(os.path.splitext(script)[0], run_name="__main__")
    return 0


def self_check():
    import h5py
    import matplotlib
    import numpy
    import openpyxl
    import scipy
    import safi_config as cfg
    from safi_version import RELEASE_VERSION

    print(f"SAFI {RELEASE_VERSION} Windows self-check")
    print(f"Python {sys.version.split()[0]}")
    print(f"NumPy {numpy.__version__}; SciPy {scipy.__version__}; "
          f"Matplotlib {matplotlib.__version__}")
    print(f"h5py {h5py.__version__}; openpyxl {openpyxl.__version__}")
    print(f"pixel_nm={cfg.get('pixel_nm')} nm/px; "
          f"memory={cfg.get('mem_budget_mb')} MiB")
    return 0


def run_panel():
    """Open the Qt panel. The retired tkinter panel is gone from this entry."""
    from safi_qt.app import main as qt_main
    return qt_main()


def main(argv=None):
    multiprocessing.freeze_support()
    args = list(sys.argv[1:] if argv is None else argv)
    if args == ["--self-check"]:
        _restore_piped_output()
        return self_check()
    if len(args) == 2 and args[0] == "--step":
        return run_step(args[1])
    if not args or args == ["--qt"]:
        return run_panel()
    _restore_piped_output()
    print("Usage: SAFI.exe [--self-check | --step stepN_name.py | --qt]",
          "  no argument / --qt : Qt panel (the only panel)", sep="\n",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
