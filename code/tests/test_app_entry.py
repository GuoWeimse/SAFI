"""The same launcher must work from source and from a frozen Windows app."""
from __future__ import annotations

import os
import subprocess
import sys

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_version  # noqa: E402
from safi_qt import steps as qt_steps  # noqa: E402


checks = []


def check(name, condition):
    checks.append((name, bool(condition)))


builder = getattr(qt_steps, "step_command", None)
check("GUI exposes one step-command builder", callable(builder))
if callable(builder):
    check("source mode invokes the Python step script",
          builder("step1_survey.py") ==
          [sys.executable, "-u", "step1_survey.py"])
    check("Step 9 is an accepted source command",
          builder("step9_crosscorr.py") ==
          [sys.executable, "-u", "step9_crosscorr.py"])
    check("Step 6B is an accepted source command",
          builder("step6_regional_recon.py") ==
          [sys.executable, "-u", "step6_regional_recon.py"])
    check("the 2c preview worker is an accepted source command",
          builder("step3_preview.py") ==
          [sys.executable, "-u", "step3_preview.py"])
    old_frozen = getattr(sys, "frozen", None)
    old_executable = sys.executable
    try:
        sys.frozen = True
        sys.executable = r"C:\Portable\SAFI.exe"
        check("frozen mode dispatches through the same executable",
              builder("step1_survey.py") ==
              [r"C:\Portable\SAFI.exe", "--step", "step1_survey.py"])
        check("frozen mode dispatches Step 9 through the same executable",
              builder("step9_crosscorr.py") ==
              [r"C:\Portable\SAFI.exe", "--step", "step9_crosscorr.py"])
        check("frozen mode dispatches the 2c preview worker",
              builder("step3_preview.py") ==
              [r"C:\Portable\SAFI.exe", "--step", "step3_preview.py"])
        rejected = False
        try:
            builder("not_a_step.py")
        except ValueError:
            rejected = True
        check("unknown step is rejected before process launch", rejected)
    finally:
        sys.executable = old_executable
        if old_frozen is None:
            delattr(sys, "frozen")
        else:
            sys.frozen = old_frozen

entry = os.path.join(CODE, "safi_app.py")
selfcheck = subprocess.run([sys.executable, entry, "--self-check"], cwd=CODE,
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace")
check("application self-check completes without opening the GUI",
      selfcheck.returncode == 0 and "SAFI" in selfcheck.stdout
      and safi_version.RELEASE_VERSION in selfcheck.stdout
      # it prints the default pixel: 160 since D-050 (the Ti2 at 1.0x zoom)
      and "pixel_nm=160.0" in selfcheck.stdout and "16384" in selfcheck.stdout)
qt_app_source = open(os.path.join(CODE, "safi_qt", "app.py"),
                     encoding="utf-8").read()
check("GUI display version comes from the shared release version",
      "from safi_version import DISPLAY_VERSION" in qt_app_source
      and qt_app_source.count("DISPLAY_VERSION") >= 2)

invalid = subprocess.run([sys.executable, entry, "--step", "unknown.py"],
                         cwd=CODE, capture_output=True, text=True,
                         encoding="utf-8", errors="replace")
check("application rejects an invalid step without a traceback",
      invalid.returncode == 2 and "Unknown SAFI step" in invalid.stdout + invalid.stderr
      and "Traceback" not in invalid.stdout + invalid.stderr)

spec = os.path.join(os.path.dirname(CODE), "packaging", "SAFI.spec")
with open(spec, encoding="utf-8") as fh:
    spec_text = fh.read()
release_script = os.path.join(os.path.dirname(CODE), "packaging", "create_release.ps1")
with open(release_script, encoding="utf-8") as fh:
    release_text = fh.read()
build_script = os.path.join(os.path.dirname(CODE), "packaging", "build_windows.ps1")
with open(build_script, encoding="utf-8") as fh:
    build_text = fh.read()
check("Windows package includes the required SVG export backend",
      '"matplotlib.backends.backend_svg"' in spec_text)
check("Windows package recipe includes Step 9 worker",
      '"step9_crosscorr"' in spec_text)
check("Windows package recipe includes Step 6B worker",
      '"step6_regional_recon"' in spec_text)
check("Windows package recipe includes the 2c preview worker and window",
      '"step3_preview"' in spec_text
      and '"safi_qt.dialogs.filter_preview"' in spec_text)
import safi_app  # noqa: E402
check("the frozen --step entry accepts the 2c preview worker",
      "step3_preview.py" in safi_app._step_names())
check("Windows package includes the full version history",
      'ROOT / "VERSION.md"' in spec_text)
check("Windows package includes the complete parameter guide",
      '-LiteralPath $project -File -Filter "SAFI*.md"' in release_text
      and "Expected exactly one SAFI parameter guide" in release_text
      and "-Destination $stage" in release_text)
check("release packaging reads the shared version source",
      'code\\safi_version.py' in release_text
      and 'RELEASE_VERSION' in release_text
      and 'param([string]$Version = "")' in release_text)
check("release packaging accepts patch versions",
      '(?:\\.[0-9]+)?' in release_text)
# the build folder follows RELEASE_VERSION in both scripts; it was a fixed
# verification\v3_0 path, which would have packed V3.0's build into later releases
check("release packaging uses the audit and this version's build folder",
      'verification\\$auditName' in release_text
      and '$Version.ToLower().Replace(".", "_")' in release_text
      and '\\windows_build\\dist\\SAFI' in release_text
      and 'v3_0' not in release_text
      and 'code\\safi_version.py' in build_text
      and '\\windows_build' in build_text and 'v3_1' not in build_text)
check("Windows package ships the short user guide next to SAFI.exe",
      "[char]0x4F7F, [char]0x7528, [char]0x8BF4, [char]0x660E" in build_text)
check("complete usage report enters source and Windows packages",
      "[char]0x8F6F" in release_text and "[char]0x544A" in release_text
      and "[char]0x8F6F" in build_text and "[char]0x544A" in build_text
      and 'Join-Path $dist "SAFI"' in build_text)

for name, ok in checks:
    print("  " + ("ok  " if ok else "FAIL") + " " + name)
bad = [name for name, ok in checks if not ok]
print(f"\n{len(checks)-len(bad)}/{len(checks)} Windows-entry checks passed")
raise SystemExit(1 if bad else 0)
