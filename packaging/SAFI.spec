# -*- mode: python ; coding: utf-8 -*-
import sys
from pathlib import Path

from PyInstaller.building.datastruct import Tree
from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(SPECPATH).parent
CODE = ROOT / "code"

# collect_submodules imports the package to walk it, and it runs before
# ``pathex`` is in play, so the source tree has to be importable here too.
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

hiddenimports = [
    "step1_survey", "step2_threshold", "step3_events", "step3a_detect", "step3b_drift", "step3c_filter", "step4_kinetics",
    # the 2c preview window's worker, started with --step like a step
    "step3_preview",
    "step5_paired", "step6_montage", "step6_regional_recon", "safi_regional", "step7_autocorr",
    "step8_concentration", "step9_crosscorr",
    "matplotlib.backends.backend_svg",
    # The Qt panel. Its pages and dialogs are reached through safi_qt.app, which
    # PyInstaller does follow, but the panel is only imported when the Qt entry
    # point runs, so list the package roots explicitly.
    "safi_qt", "safi_qt.app", "safi_qt.model", "safi_qt.runner",
    "safi_qt.drift_flow", "safi_qt.particle_flow",
    "safi_qt.regional_flow",
    # Run Analysis Preview is reached through a function-level import in
    # safi_qt.app, and it is the only user of the ThunderSTORM engine in the
    # GUI, so name it rather than relying on the dialogs package sweep.
    "safi_qt.dialogs.detection_preview",
    # the 2c preview window, likewise imported inside safi_qt.app
    "safi_qt.dialogs.filter_preview",
    # same for the MATLAB product importer: safi_qt.app imports it inside
    # import_matlab_product, so the dialogs sweep does not reach it and the
    # frozen build would fail on the 导入 MATLAB 产物 button
    "safi_qt.dialogs.matlab_import",
    # the preview's AVI export imports this inside the export function
    "safi_video",
    "safi_data_viewer",
    # zoomable figures (D-055): the viewer imports matplotlib's Qt canvas, and
    # steps write .pyzw archives that carry these three modules' source
    "safi_live_figure", "safi_live_viewer", "safi_matlab_ticks",
    "matplotlib.backends.backend_qtagg",
    # imported on first use by name (safi_lazy, D-071), which PyInstaller does
    # not follow; the steps import them too, this keeps them if that changes
    "safi_lazy", "safi_detect", "scipy.ndimage", "scipy.optimize", "scipy.io",
]
# the source each .pyzw carries, read from safi_live/ in the package
LIVE_SOURCES = [(str(CODE / name), "safi_live") for name in
                ("safi_live_figure.py", "safi_live_viewer.py", "safi_matlab_ticks.py")]

# The ThunderSTORM port. Every entry point into it (safi_run._worker_ts, the
# preview dialog) imports it inside a function, and the last real build's
# PYZ table of contents contained no safi_thunderstorm module at all -- the
# frozen app would raise ImportError the moment the TS engine was selected.
# collect_submodules rather than a hand list: imagej_runner, matlab_import,
# threshold, camera and convolution are not reached from pipeline/bridge, so
# naming only those two would still leave holes.
hiddenimports += collect_submodules("safi_thunderstorm")
# V4.0's screens (safi_qt.workbench) and windows opened inside functions
# (batch videos, the particle browser, QC, the comparison): every module of
# the panel, rather than another hand list that the next window outgrows
hiddenimports += collect_submodules("safi_qt")
hiddenimports += ["safi_particle_view", "langmuir_fit"]

analysis = Analysis(
    [str(CODE / "safi_app.py")],
    pathex=[str(CODE)],
    binaries=[],
    datas=[
        (str(ROOT / "README.md"), "docs"),
        (str(ROOT / "VERSION.md"), "docs"),
        (str(CODE / "VERSION_codex.md"), "docs"),
        *LIVE_SOURCES,
    ],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # Optional research/interactive stacks are not used by the SAFI pipeline.
    excludes=[
        "torch", "torchvision", "torchaudio", "pandas", "numba",
        "llvmlite", "pytest", "_pytest", "IPython", "jupyter",
        "notebook", "sklearn", "tensorflow",
        # Qt6 modules the panel never touches. QtWebEngine alone is ~130 MB.
        "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebEngineQuick", "PySide6.QtQuick", "PySide6.QtQuick3D",
        "PySide6.QtQml", "PySide6.Qt3DCore", "PySide6.Qt3DRender",
        "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets",
        "PySide6.QtCharts", "PySide6.QtDataVisualization",
        "PySide6.QtBluetooth", "PySide6.QtNfc", "PySide6.QtPositioning",
        "PySide6.QtSerialPort", "PySide6.QtSql", "PySide6.QtTest",
        "PySide6.QtDesigner", "PySide6.QtHelp", "PySide6.QtPdf",
        "PySide6.QtPdfWidgets", "PySide6.QtSensors", "PySide6.QtSpatialAudio",
        "shiboken6_generator",
    ],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(analysis.pure)

exe = EXE(
    pyz,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="SAFI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
)

# source/ is the committed code (git ls-files), tests and ml aside. A Tree of
# code/ also shipped whatever else sat there -- tool caches, settings backups,
# diagnostics, and the GPL ThunderSTORM FormulaParser.java .gitignore keeps
# out (V3.2 build: 27 such files). Without git (a build from the source zip)
# the Tree remains, with those kinds excluded too.
_LOCAL = ["__pycache__", "tests", "ml", "*.pyc", "_safi_run_config.json",
          "safi_gui_settings.json", "safi_recent_projects.json",
          "safi_timing_history.json", "safi_step_status.json",
          ".pytest_cache", ".ruff_cache", ".zcode", ".claude", ".repo_memory",
          "FormulaParser.java", "pttio2.json"]
try:
    import subprocess
    _tracked = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "-z", "--", "code"],
        capture_output=True, check=True).stdout.decode("utf-8").split("\0")
    source = [(str(Path("source") / Path(p).relative_to("code")), str(ROOT / p), "DATA")
              for p in _tracked
              if p and not p.startswith(("code/tests/", "code/ml/"))
              and not p.endswith(".pyc") and (ROOT / p).is_file()
              # GUI settings and their backups stay local even when committed
              and not Path(p).name.startswith("safi_gui_settings")]
except (OSError, subprocess.CalledProcessError):
    source = Tree(str(CODE), prefix="source", excludes=_LOCAL)

collection = COLLECT(
    exe,
    analysis.binaries,
    analysis.datas,
    source,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="SAFI",
)
