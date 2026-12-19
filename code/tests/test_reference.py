"""step5 对 reference_dataset 的校验。

三条分支都要在**读任何一帧之前**给出结论。这一点不用计时来断言——
VERSION.md v1.4 已经吃过一次亏：计时会在别的机器上变成偶发失败，
计数不会。所以这里断言的是「输出里没有读帧的痕迹」。

不需要真实影片：拒绝发生在任何 I/O 之前，这本身就是被测的性质。
"""
import os
import subprocess
import sys
from contextlib import redirect_stdout
from io import StringIO

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
r = []


def run(ref):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    if ref is None:
        env.pop("SAFI_REFERENCE_DATASET", None)
    else:
        env["SAFI_REFERENCE_DATASET"] = ref
    p = subprocess.run([sys.executable, "-u", "step5_paired.py"], cwd=CODE,
                       env=env, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    return p.returncode, p.stdout + p.stderr


# --- 空值 -----------------------------------------------------------------
code, out = run("")
r.append(("空值时退出码非 0", code != 0, f"exit {code}"))
r.append(("空值时说明是哪个键", "reference_dataset" in out))
r.append(("空值时列出可选数据集", "100nmRZ" in out and "PBS_Buffer" in out))
r.append(("空值时明说不替你猜", "不默认替你挑" in out))
# 这条是这次改动的要点：此前要读满两部影片（约 120 秒）才失败
r.append(("空值时没有读任何帧",
          "measuring" not in out and "frame " not in out,
          "输出里出现了读帧痕迹" if "measuring" in out else ""))
r.append(("空值时没有写出产物", "wrote" not in out))

# --- 不在 datasets 里 ------------------------------------------------------
code, out = run("no_such_dataset")
r.append(("未知数据集时退出码非 0", code != 0, f"exit {code}"))
r.append(("未知数据集时回显它的名字", "no_such_dataset" in out))
r.append(("未知数据集时也不读帧",
          "measuring" not in out and "frame " not in out))

# --- 与 signal 不同：现在是合法的多浓度参考 -------------------------------
# Call the validation function directly. Running main() here would now be a
# valid request and could read an entire real movie if matching products happen
# to be present -- a configuration unit test must remain zero-I/O.
import step5_paired as s5  # noqa: E402

old_ref = s5.REFERENCE
try:
    s5.REFERENCE = s5.CONTROL
    buf = StringIO()
    with redirect_stdout(buf):
        err = s5.check_reference()
    out = buf.getvalue()
finally:
    s5.REFERENCE = old_ref
r.append(("参考就是对照组时发出陷阱 2 的警告", "陷阱 2" in out))
r.append(("参考 != signal 已是合法的多浓度参考", err is None))

ok = sum(1 for x in r if x[1])
for x in r:
    name, cond = x[0], x[1]
    detail = x[2] if len(x) > 2 else ""
    print(f"  {'ok  ' if cond else 'FAIL'} {name}" + (f"   {detail}" if detail else ""))
print(f"{ok}/{len(r)} passed")
sys.exit(0 if ok == len(r) else 1)
