"""Static checks that catch what the fast suite structurally cannot.

    python check_static.py

The gap this closes, concretely. Refactoring steps 1/5/6 onto the source
interface left ``len(paths)`` behind in step 1 after ``paths`` had stopped
existing. That is a NameError on a line that only runs with a real movie
present, so:

  * ``python -m py_compile`` is clean -- it is valid syntax
  * the fast suite is clean -- it skips everything needing real data
  * it took ~8 minutes of the full suite to surface, at the very end

ruff finds it in under a second. Undefined names, redefinitions and unused
imports are exactly the class of mistake a refactor leaves behind, and none of
them need the movie to be there.

Only rules that indicate a real defect are enabled. Style is deliberately not
policed here: a test that fails on line length trains you to ignore it.
"""

from __future__ import annotations

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import safi_console                                          # noqa: E402

safi_console.setup()

# F821 undefined name          -- the one that cost 8 minutes
# F811 redefinition            -- a second def silently replacing the first
# F822 undefined name in __all__
# F823 local used before assignment
# F401 unused import           -- what a removed call site leaves behind
# F841 unused local            -- ditto for a removed use
# (no E999: current ruff removed it, and a syntax error fails the run anyway)
RULES = ["F821", "F811", "F822", "F823", "F401", "F841"]


def main():
    try:
        import ruff                                          # noqa: F401
    except ImportError:
        print("  跳过：本环境没有 ruff（pip install ruff 后这条才生效）")
        return 0
    r = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--isolated",
         "--select", ",".join(RULES), "--exclude", ".claude", "."],
        cwd=HERE, capture_output=True, text=True, encoding="utf-8",
        errors="replace")
    # ruff reports its own usage errors on stderr; swallowing them would turn a
    # broken invocation into a silent pass
    out = ((r.stdout or "") + (r.stderr or "")).strip()
    if r.returncode == 0:
        print(f"  静态检查通过（{len(RULES)} 条规则：未定义名、重复定义、"
              f"未使用的导入与局部变量）")
        return 0
    print(out[-3000:])
    return 1


if __name__ == "__main__":
    sys.exit(main())
