"""2a projects what it will save early on, and stops then if it cannot (D-038).

2026-10-29: 10-28's pd-rz50 ran 3 h 50 min before 2a found its 2.36 GB
events_fitted too big for MAT v5 and stopped with nothing saved. Arrays that
big are stored in parts now; what can still not be held -- a full disk, or an
end-of-run assembly larger than the machine -- is caught after the first 2 %
of chunks. Checked with the disk and memory readings replaced:

* the projection is made once, after max(3, 2 %) fitted chunks, from their
  fit counts; chunks recovered from checkpoints carry none and do not count;
* a disk without room, or a peak over 90 % of the installed memory, stops the
  run with a reason; less memory free than the peak only warns.
"""
from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
from collections import namedtuple

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
import safi_run  # noqa: E402
import step3_events as s3  # noqa: E402

count = 0


def check(label, condition, detail=""):
    global count
    count += 1
    if not condition:
        raise AssertionError(label + (f": {detail}" if detail else ""))
    print("  ok  " + label)


def per_chunk(frames, fitted_per_frame):
    """A chunk's per-frame rows: frame, candidates, fitted, passed, threshold."""
    rows = np.zeros((frames, 7))
    rows[:, 2] = fitted_per_frame
    return rows


def main():
    calls = []
    original = s3.check_projection
    s3.check_projection = lambda *args: calls.append(args)
    try:
        plan = {"thresholds": 1, "product_dir": "out", "movie_dir": "movie"}
        progress = s3.make_progress(False, "pd_rz50", plan=plan)
        quiet = io.StringIO()
        with contextlib.redirect_stdout(quiet):
            progress(5, 320, (0, 500), np.empty((0, 7)), 0.0, 0.0)   # recovered: no counts
            for i in range(6, 13):
                progress(i, 320, (0, 100), per_chunk(100, 280), 1.0, 1.0)
        check("前 2%（至少 3 块）算完时估算一次，恢复的块不计",
              len(calls) == 1 and abs(calls[0][0] - 28000 * 320) < 1, str(calls))
        check("估算带上阈值个数与两处文件夹", calls[0][1:] == (1, "out", "movie"))
        calls.clear()
        with contextlib.redirect_stdout(quiet):
            no_plan = s3.make_progress(False, "pd_rz50")
            for i in range(1, 20):
                no_plan(i, 20, (0, 100), per_chunk(100, 280), 1.0, 1.0)
        check("没有 plan 时不估算（预览等其他调用）", not calls)
    finally:
        s3.check_projection = original

    Usage = namedtuple("Usage", "total used free")
    real = (safi_run.physical_memory_mb, safi_run.available_memory_mb)
    import shutil
    disk_usage = shutil.disk_usage
    with tempfile.TemporaryDirectory() as tmp:
        try:
            shutil.disk_usage = lambda path: Usage(10e12, 0, 1e9)            # 1 GB free
            safi_run.physical_memory_mb = lambda: 34000.0
            safi_run.available_memory_mb = lambda: 30000.0
            try:
                s3.check_projection(14_053_131, 1, os.path.join(tmp, "new"), tmp)
            except ValueError as exc:
                check("磁盘放不下 2a 结果与 MATLAB 表：开头就停，说明原因",
                      "磁盘空间不够" in str(exc) and "GB" in str(exc), str(exc))
            else:
                check("磁盘放不下 2a 结果与 MATLAB 表：开头就停，说明原因", False)

            shutil.disk_usage = lambda path: Usage(10e12, 0, 5e12)
            safi_run.physical_memory_mb = lambda: 8000.0                     # 8 GB machine
            try:
                s3.check_projection(14_053_131, 1, tmp, tmp)
            except ValueError as exc:
                check("最后汇总超过本机内存的 90%：开头就停", "内存不够" in str(exc), str(exc))
            else:
                check("最后汇总超过本机内存的 90%：开头就停", False)

            safi_run.physical_memory_mb = lambda: 34000.0
            safi_run.available_memory_mb = lambda: 2000.0
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                s3.check_projection(14_053_131, 1, tmp, tmp)
            text = out.getvalue()
            check("10-28 的规模：打印预计大小、提示分块与 v7.3，可用内存不足只警告",
                  "1,405 万条" in text and "2.4 GB" in text and "v7.3" in text
                  and "注意" in text, text)
        finally:
            shutil.disk_usage = disk_usage
            safi_run.physical_memory_mb, safi_run.available_memory_mb = real
    print(f"\n2a 大小预估: {count} 项全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
