"""Make stdout survive this project's own output on a Chinese Windows console.

The default console code page here is 936 (GBK), which cannot encode nine of the
characters this codebase prints -- ``⚠`` in the saturation and sample-size
warnings, ``µ`` in every pixcal length, ``✗`` in the fingerprint mismatch report,
``−`` in the drift figures, ``²`` in an R² label. Printing any of them raises
UnicodeEncodeError and kills the run *at the last line*, after all the work is
done. ``run_tests.py`` was reliably unusable from a plain 中文 terminal for this
reason; every invocation in the project's own history carried
``PYTHONIOENCODING=utf-8`` as a workaround.

Deleting the characters would be the other way out, and it is worse: ``⚠`` and
``✗`` are load-bearing -- they are how a warning is told apart from a result at a
glance. So the console is adjusted to the output rather than the output to the
console.

Two layers, because the first one can legitimately fail:

1. Switch the console's code page to UTF-8. This is what actually makes the
   glyphs *render*. It only applies to a real console; when stdout is a pipe or
   a file there is no code page to set and the call fails harmlessly.
2. Reconfigure the streams to UTF-8 with ``errors="replace"``. This is the
   backstop: if step 1 did not take, an unencodable character becomes ``?``
   instead of an exception. Losing one glyph is an acceptable outcome; losing
   the run's output is not.

Call ``setup()`` once, early, from anything with a ``__main__``. It is
idempotent and never raises.
"""

from __future__ import annotations

import sys

_done = False


def setup() -> bool:
    """Best-effort UTF-8 console. Returns True if the streams are UTF-8 now."""
    global _done
    if _done:
        return _utf8_now()
    _done = True

    if sys.platform == "win32":
        try:
            import ctypes

            k32 = ctypes.windll.kernel32
            # 65001 = CP_UTF8. Both directions: output for what we print, input
            # so a piped-in path with non-ASCII characters survives too.
            k32.SetConsoleOutputCP(65001)
            k32.SetConsoleCP(65001)
        except Exception:                                   # noqa: BLE001
            # no console (pipe, service, IDE capture), or a locked-down host --
            # layer 2 still applies
            pass

    for stream in ("stdout", "stderr"):
        s = getattr(sys, stream, None)
        # a replaced stream (pytest capture, a StringIO) may have no reconfigure
        if s is None or not hasattr(s, "reconfigure"):
            continue
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                                   # noqa: BLE001
            pass
    return _utf8_now()


def _utf8_now() -> bool:
    enc = getattr(sys.stdout, "encoding", "") or ""
    return enc.lower().replace("-", "") in ("utf8", "utf8mb4")


# --------------------------------------------------------------------- 自检

# the characters this codebase prints that GBK cannot encode. A BOM does not
# belong here even though it is also un-encodable: putting one in this literal
# is how the "no BOM in source" check below first failed -- on this file.
GLYPHS = "⚠ µ ✗ ✓ − ▶ ◀ ²"
BOM_CH = chr(0xFEFF)     # never write this one as a literal

# Every module with a ``__main__`` that prints. Importing any of these must be
# enough to make the glyphs printable -- either it calls setup() itself, or it
# imports safi_config, which does.
ENTRIES = ("safi_config", "run_tests", "pixcal", "langmuir_fit")


def _scan(here):
    """{file: set(chars)} for source characters GBK cannot encode."""
    import os

    out = {}
    for root, dirs, files in os.walk(here):
        dirs[:] = [d for d in dirs if d not in (".claude", "__pycache__")]
        for f in files:
            if not f.endswith(".py"):
                continue
            p = os.path.join(root, f)
            bad = set()
            with open(p, encoding="utf-8") as fh:
                for line in fh:
                    for ch in line:
                        try:
                            ch.encode("gbk")
                        except Exception:               # noqa: BLE001
                            bad.add(ch)
            if bad:
                out[p] = bad
    return out


def selftest():
    """Prove the bootstrap holds, in a subprocess that really is GBK.

    Asserting on this process would prove nothing: it is already UTF-8 by the
    time any test runs. Each entry point is therefore imported in a child with
    PYTHONIOENCODING=gbk, which is what a plain 中文 terminal looks like.
    """
    import os
    import subprocess

    here = os.path.dirname(os.path.abspath(__file__))
    env = dict(os.environ, PYTHONIOENCODING="gbk")
    env.pop("SAFI_CONFIG", None)
    rows = []
    for mod in ENTRIES:
        code = (f"import sys; sys.path.insert(0, r'{here}'); import {mod}; "
                f"print({GLYPHS!r})")
        r = subprocess.run([sys.executable, "-c", code], cwd=here, env=env,
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace")
        rows.append((f"import {mod} 后可在 GBK 下打印", r.returncode == 0,
                     (r.stderr or "").strip().splitlines()[-1][:60]
                     if r.returncode else ""))

    # a new module that prints these characters but bootstraps nothing would
    # reintroduce the crash silently; require every such file to be covered
    uncovered = []
    for path, chars in _scan(here).items():
        src = open(path, encoding="utf-8").read()
        covered = ("safi_console" in src or "import safi_config" in src
                   or os.path.basename(path).startswith("test_")
                   or os.sep + "tests" + os.sep in path
                   # the Qt package bootstraps in its __init__, so every
                   # module under it is covered the moment it is importable
                   or os.sep + "safi_qt" + os.sep in path)
        if not covered:
            uncovered.append(f"{os.path.basename(path)} {''.join(sorted(chars))}")
    rows.append(("所有含非 GBK 字符的模块都引导了控制台", not uncovered,
                 ", ".join(uncovered)))
    # a BOM in this file and made this very check fail on itself
    # BOM_CH through chr(), never as a literal: writing the
    # character here put a BOM in this file and made this very
    # check fail on itself
    boms = [os.path.basename(p) for p, c in _scan(here).items()
            if BOM_CH in c]
    rows.append(("源码里没有 BOM", not boms, ", ".join(boms)))
    return rows


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        bad = 0
        for row in selftest():
            name, ok = row[0], row[1]
            note = row[2] if len(row) > 2 else ""
            bad += not ok
            print(f"  {'ok  ' if ok else 'FAIL'} {name}"
                  + (f"   {note}" if note else ""))
        print(f"  {'GBK 控制台可用' if not bad else f'{bad} 项未通过'}")
        sys.exit(1 if bad else 0)
    ok = setup()
    print(f"streams: {sys.stdout.encoding}   utf-8: {ok}")
    print(f"  {GLYPHS}  ← 这一行在 GBK 控制台上原本会抛异常")
